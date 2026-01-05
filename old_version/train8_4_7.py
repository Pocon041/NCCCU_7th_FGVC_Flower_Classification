'''
MaxVIT V8.4.7 (DINOv3-Base) + LoRA - CLS+Patch Token 全面增强版
使用 LoRA 微调 + 注意力机制 + 交叉注意力融合

架构流程：
DINOv3-Base (with LoRA) → CLS+Patch → 注意力聚合 → 交叉注意力融合 → 深度分类器

核心特性：
1. LoRA 参数高效微调
   - 注入到 Attention 的 QKV 投影层
   - 注入到 MLP 的前馈层
   - rank=8, alpha=16
2. 提取 CLS token (全局特征) + Patch tokens (局部特征)
3. 拼接后通过简单线性层分类
4. 冻结所有预训练权重，只训练 LoRA + 分类器

优势：
- 架构简单高效
- 同时利用全局和局部特征
- 参数少、显存低
'''

# 安装依赖:
# pip install lion-pytorch  # Lion 优化器（推荐）
# 
# 运行的时候：HF_ENDPOINT=https://hf-mirror.com python train8_4_2.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import copy
# from torchvision.models import maxvit_t, MaxVit_T_Weights
import timm  # 使用 timm 库，支持更多模型
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LinearLR, SequentialLR

# 尝试导入 Lion 优化器（需要: pip install lion-pytorch）
try:
    from lion_pytorch import Lion
    LION_AVAILABLE = True
except ImportError:
    LION_AVAILABLE = False
    print("⚠ Lion 优化器未安装，使用 AdamW。安装方法: pip install lion-pytorch")
from torch.nn import CrossEntropyLoss
from tqdm.auto import tqdm
from timeit import default_timer as timer
from typing import Callable, Dict, List
from torch.utils.data import DataLoader

# 使用 224x224 输入的数据加载器
from data_torch_process import train_loader, val_loader, full_dataset

CHECKPOINT_PATH = "checkpoint8_4_7_dinov3_cls_patch.pth"
BEST_MODEL_PATH = "flower_model_v8_4_7_dinov3_cls_patch.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"


# ==================== LoRA 实现 ====================

class LoRALayer(nn.Module):
    """
    LoRA (Low-Rank Adaptation) 层
    
    对于权重矩阵 W ∈ R^(d×k)，LoRA 添加低秩更新：
    h = Wx + ΔWx = Wx + BAx
    其中 B ∈ R^(d×r), A ∈ R^(r×k), r << min(d,k)
    
    Args:
        in_features: 输入维度
        out_features: 输出维度
        rank: LoRA 秩 (r)，越小参数越少
        alpha: 缩放因子，控制 LoRA 的影响强度
        dropout: LoRA dropout 概率
    """
    def __init__(
        self, 
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16,
        dropout: float = 0.1
    ):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank  # 缩放因子
        
        # LoRA 低秩矩阵：A 和 B
        # A 使用 Kaiming 初始化，B 初始化为 0（开始时 ΔW = BA = 0）
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        
        # 初始化
        nn.init.kaiming_uniform_(self.lora_A, a=np.sqrt(5))
        # lora_B 保持为 0，确保开始时 ΔW = 0
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算 LoRA 增量：ΔWx = BAx
        
        Args:
            x: 输入 [batch_size, ..., in_features]
        Returns:
            delta: LoRA 输出 [batch_size, ..., out_features]
        """
        # x @ A^T: [..., in_features] @ [in_features, rank] = [..., rank]
        # result @ B^T: [..., rank] @ [rank, out_features] = [..., out_features]
        result = self.dropout(x) @ self.lora_A.T @ self.lora_B.T
        return result * self.scaling


class LinearWithLoRA(nn.Module):
    """
    带 LoRA 的线性层
    
    y = Wx + b + ΔWx = (W + ΔW)x + b
    其中 ΔW = BA
    """
    def __init__(
        self,
        linear: nn.Linear,
        rank: int = 8,
        alpha: float = 16,
        dropout: float = 0.1
    ):
        super().__init__()
        # 冻结原始权重
        self.linear = linear
        for param in self.linear.parameters():
            param.requires_grad = False
        
        # 添加 LoRA
        self.lora = LoRALayer(
            linear.in_features,
            linear.out_features,
            rank=rank,
            alpha=alpha,
            dropout=dropout
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 原始线性变换 + LoRA 增量
        return self.linear(x) + self.lora(x)


def inject_lora_to_model(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16,
    dropout: float = 0.1,
    target_modules: List[str] = None
) -> int:
    """
    为模型注入 LoRA 层
    
    Args:
        model: 要注入的模型
        rank: LoRA 秩
        alpha: 缩放因子
        dropout: Dropout 概率
        target_modules: 要注入的模块名称列表
    
    Returns:
        lora_param_count: 注入的 LoRA 参数数量
    """
    if target_modules is None:
        # 默认注入 attention 的 qkv 和 MLP 的 fc
        target_modules = ['qkv', 'mlp.fc1', 'mlp.fc2']
    
    lora_param_count = 0
    
    def inject_recursive(module, prefix=''):
        nonlocal lora_param_count
        
        for name, child in module.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            
            # 检查是否是目标线性层
            if isinstance(child, nn.Linear):
                # 检查名称是否匹配目标模块
                should_inject = any(target in full_name for target in target_modules)
                
                if should_inject:
                    # 用 LinearWithLoRA 替换
                    lora_linear = LinearWithLoRA(child, rank=rank, alpha=alpha, dropout=dropout)
                    setattr(module, name, lora_linear)
                    
                    # 统计参数
                    lora_param_count += sum(p.numel() for p in lora_linear.lora.parameters())
                    print(f"  ✓ 注入 LoRA: {full_name} (r={rank})")
            else:
                # 递归处理子模块
                inject_recursive(child, full_name)
    
    inject_recursive(model)
    return lora_param_count


class CrossAttentionFusion(nn.Module):
    """CLS和Patch之间的交叉注意力融合"""
    def __init__(self, hidden_dim=768, num_heads=8):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(0.1)
        )
        
    def forward(self, cls_token, patch_tokens):
        """
        Args:
            cls_token: [B, hidden_dim]
            patch_tokens: [B, num_patches, hidden_dim]
        Returns:
            enhanced_cls: [B, hidden_dim]
        """
        # CLS作为query，Patch作为key/value
        cls_input = cls_token.unsqueeze(1)  # [B, 1, hidden_dim]
        
        # 交叉注意力
        attn_output, _ = self.cross_attn(cls_input, patch_tokens, patch_tokens)
        cls_enhanced = self.norm1(cls_input + attn_output)
        
        # FFN
        ffn_output = self.ffn(cls_enhanced)
        cls_enhanced = self.norm2(cls_enhanced + ffn_output)
        
        return cls_enhanced.squeeze(1)  # [B, hidden_dim]


class DINOv3WithCLSPatchClassifier(nn.Module):
    """
    DINOv3 + 增强版 CLS+Patch 分类器
    
    优化点：
    1. 注意力加权的Patch tokens聚合
    2. CLS和Patch的交叉注意力融合
    3. 更深的分类器网络
    """
    def __init__(self, backbone, num_classes, hidden_dim=768):
        super().__init__()
        self.backbone = backbone
        self.hidden_dim = hidden_dim
        
        # Patch tokens 注意力聚合网络
        self.patch_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.Tanh(),
            nn.Linear(hidden_dim // 4, 1)
        )
        
        # CLS和Patch的交叉注意力融合
        self.cross_attention = CrossAttentionFusion(hidden_dim=hidden_dim, num_heads=8)
        
        # 更深的分类器（3层）- 降低Dropout以提升训练准确率
        self.classifier = nn.Sequential(
            # 第1层
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),  # 0.3 -> 0.2
            
            # 第2层
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.15),  # 0.2 -> 0.15
            
            # 第3层
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(0.1),
            
            # 输出层
            nn.Linear(hidden_dim // 4, num_classes)
        )
    
    def forward(self, x):
        """
        Args:
            x: 输入图像 [B, 3, 224, 224]
        Returns:
            logits: 分类logits [B, num_classes]
        """
        # 获取 ViT 的输出特征
        features = self.backbone.forward_features(x)  # [B, num_patches+1, hidden_dim]
        
        cls_token = features[:, 0, :]  # [B, hidden_dim]
        patch_tokens = features[:, 1:, :]  # [B, num_patches, hidden_dim]
        
        # 1. 注意力加权聚合Patch tokens
        attention_scores = self.patch_attention(patch_tokens)  # [B, num_patches, 1]
        attention_weights = F.softmax(attention_scores, dim=1)  # [B, num_patches, 1]
        patch_weighted = (patch_tokens * attention_weights).sum(dim=1)  # [B, hidden_dim]
        
        # 2. CLS和Patch交叉注意力融合
        cls_enhanced = self.cross_attention(cls_token, patch_tokens)  # [B, hidden_dim]
        
        # 3. 拼接增强的CLS和加权的Patch
        combined = torch.cat([cls_enhanced, patch_weighted], dim=1)  # [B, hidden_dim*2]
        
        # 4. 通过深度分类器
        logits = self.classifier(combined)  # [B, num_classes]
        
        return logits


class EMA:
    """
    指数移动平均 (Exponential Moving Average)
    对模型参数进行平滑，提升模型泛化能力
    """
    def __init__(self, model, decay=0.9995):
        """
        Args:
            model: 要跟踪的模型
            decay: EMA 衰减系数，越接近 1 更新越慢
        """
        self.decay = decay
        self.shadow = {}
        self.original = {}
        
        # 深拷贝模型参数作为 shadow
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self, model):
        """
        更新 EMA 参数
        shadow = decay * shadow + (1 - decay) * current
        """
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = self.decay * self.shadow[name] + (1.0 - self.decay) * param.data
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self, model):
        """将 EMA 参数应用到模型（用于验证）"""
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.original[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self, model):
        """恢复原始模型参数（验证后恢复）"""
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.original
                param.data = self.original[name]
        self.original = {}


def accuracy_fn(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    if y_pred.size(0) != y_true.size(0):
        raise ValueError("[ERROR] Prediction and truth tensors must have the same length")
    correct = torch.eq(y_pred, y_true).sum().item()
    acc = (correct / len(y_true)) * 100
    return acc


def train_step(
    model: nn.Module,
    train_dataloader: DataLoader,
    criterion: nn.Module,
    acc_fn: Callable[[torch.Tensor, torch.Tensor], float],
    optimiser: torch.optim.Optimizer,
    scheduler,
    ema: EMA = None,
    mixup_prob: float = 0.1,
    mixup_alpha: float = 0.2,
    device: str = device
) -> tuple[float, float]:
    """
    训练步骤（带温和数据增强）
    
    Args:
        mixup_prob: Mixup概率（默认10%）
        mixup_alpha: Mixup的Beta分布参数（0.2，非常温和）
    """
    train_loss, train_acc = 0, 0
    model.train()
    
    for X, y in tqdm(train_dataloader, desc="训练中"):
        X, y = X.to(device), y.to(device)
        
        # 10%概率使用温和的Mixup
        if np.random.rand() < mixup_prob and mixup_alpha > 0:
            lam = np.random.beta(mixup_alpha, mixup_alpha)
            rand_index = torch.randperm(X.size()[0]).to(device)
            target_a, target_b = y, y[rand_index]
            
            # 混合图像
            X = lam * X + (1 - lam) * X[rand_index]
            
            y_pred_logits = model(X)
            loss = lam * criterion(y_pred_logits, target_a) + (1 - lam) * criterion(y_pred_logits, target_b)
        else:
            # 90%概率正常训练
            y_pred_logits = model(X)
            loss = criterion(y_pred_logits, y)
        
        y_preds = torch.argmax(torch.softmax(y_pred_logits, dim=1), dim=1)
        train_loss += loss.item()
        train_acc += acc_fn(y_preds, y)
        
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()
        
        # OneCycleLR需要在每个batch后调用
        scheduler.step()
        
        # 更新 EMA
        if ema is not None:
            ema.update(model)
    
    return train_loss / len(train_dataloader), train_acc / len(train_dataloader)


def val_step(
    model: nn.Module,
    val_dataloader: DataLoader,
    criterion: nn.Module,
    acc_fn: Callable[[torch.Tensor, torch.Tensor], float],
    ema: EMA = None,
    device: str = device
) -> tuple[float, float]:
    """验证步骤（支持EMA）"""
    val_loss, val_acc = 0, 0
    model.eval()
    
    # 如果使用 EMA，应用 shadow 参数
    if ema is not None:
        ema.apply_shadow(model)
    
    with torch.inference_mode():
        for X, y in tqdm(val_dataloader, desc="验证中"):
            X, y = X.to(device), y.to(device)
            
            y_pred_logits = model(X)
            
            loss = criterion(y_pred_logits, y)
            val_loss += loss.item()
            val_acc += acc_fn(torch.argmax(torch.softmax(y_pred_logits, dim=1), dim=1), y)
    
    # 如果使用了 EMA，恢复原始参数
    if ema is not None:
        ema.restore(model)
    
    return val_loss / len(val_dataloader), val_acc / len(val_dataloader)


def save_checkpoint(epoch, model, optimizer, scheduler, best_val_acc, results, ema=None):
    print("--- 保存检查点 ---")
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_acc': best_val_acc,
        'results': results
    }
    
    # 保存 EMA 状态
    if ema is not None:
        checkpoint['ema_shadow'] = ema.shadow
    
    torch.save(checkpoint, CHECKPOINT_PATH)


def train_model(
    model: nn.Module,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    criterion: nn.Module,
    acc_fn: Callable[[torch.Tensor, torch.Tensor], float],
    optimiser: torch.optim.Optimizer,
    scheduler,
    num_epochs: int,
    start_epoch: int,
    best_val_acc: float,
    results: Dict[str, List[float]],
    ema: EMA = None,
    mixup_prob: float = 0.1,
    mixup_alpha: float = 0.2
) -> Dict[str, List[float]]:
    """主训练循环（支持EMA和Mixup）"""
    for epoch in range(start_epoch, num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        train_loss, train_acc = train_step(
            model, train_dataloader, criterion, acc_fn, optimiser, 
            scheduler, ema, mixup_prob, mixup_alpha, device
        )
        
        val_loss, val_acc = val_step(
            model, val_dataloader, criterion, acc_fn, ema, device
        )

        print(f'训练 - 损失: {train_loss:.4f}, 准确率: {train_acc/100:.4f}')
        marker = " (EMA)" if ema is not None else ""
        print(f'验证{marker} - 损失: {val_loss:.4f}, 准确率: {val_acc/100:.4f}')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
            # 如果使用 EMA，保存 EMA 参数作为最佳模型
            if ema is not None:
                ema.apply_shadow(model)
                torch.save(model.state_dict(), BEST_MODEL_PATH)
                ema.restore(model)
                print(f"✓ 保存新的最佳模型 (EMA)，验证准确率: {val_acc/100:.4f}")
            else:
                torch.save(model.state_dict(), BEST_MODEL_PATH)
                print(f"✓ 保存新的最佳模型，验证准确率: {val_acc/100:.4f}")

        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["val_loss"].append(val_loss)
        results["val_acc"].append(val_acc)

        # OneCycleLR已经在train_step中每个batch后调用了，这里只打印学习率
        lr_string = ", ".join([f"{g['lr']:.6f}" for g in optimiser.param_groups])
        print(f"当前学习率: [{lr_string}]")
        
        save_checkpoint(epoch + 1, model, optimiser, scheduler, best_val_acc, results, ema)

    return results


if __name__ == '__main__':
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # 1. 模型定义 - 尝试 DINOv3，失败则用 ConvNeXt V2
    model_loaded = False
    model_name = "Unknown"
    
    # 加载 DINOv3-Base
    print("正在下载 DINOv3-Base 预训练模型 (Meta 2024)...")
    base_model = timm.create_model(
        'timm/vit_base_patch16_dinov3.lvd1689m', 
        pretrained=True,
        num_classes=0,  # 不使用预训练头
        img_size=224
    )
    print("✓ DINOv3-Base 模型加载成功 (224×224 输入)")
    model_name = "DINOv3-Base"
    hidden_dim = 768  # DINOv3-Base 的隐藏维度
    
    num_classes = len(full_dataset.classes)
    
    # 创建 CLS+Patch 分类模型
    model = DINOv3WithCLSPatchClassifier(base_model, num_classes, hidden_dim=hidden_dim)
    
    # ========== 使用 LoRA 策略：冻结所有backbone，注入 LoRA ==========
    print(f"\n使用 LoRA 微调策略...")
    
    # 1. 冻结所有 backbone 参数
    frozen_count = 0
    for param in model.backbone.parameters():
        param.requires_grad = False
        frozen_count += param.numel()
    print(f"  - 冻结所有 Backbone 参数: {frozen_count:,}")
    
    # 2. 注入 LoRA 到 backbone
    print(f"\n  正在注入 LoRA 到 Backbone...")
    lora_rank = 8  # LoRA 秩
    lora_alpha = 16  # 缩放因子
    lora_dropout = 0.1
    
    lora_param_count = inject_lora_to_model(
        model.backbone,
        rank=lora_rank,
        alpha=lora_alpha,
        dropout=lora_dropout,
        target_modules=['qkv', 'mlp.fc1', 'mlp.fc2']  # 注入到 attention 和 MLP
    )
    print(f"  - LoRA 参数: {lora_param_count:,} (rank={lora_rank}, alpha={lora_alpha})")
    
    # 3. 解冻所有新增组件的参数
    # 注意力聚合网络
    attention_params = sum(p.numel() for p in model.patch_attention.parameters())
    # 交叉注意力
    cross_attn_params = sum(p.numel() for p in model.cross_attention.parameters())
    # 分类器
    classifier_params = sum(p.numel() for p in model.classifier.parameters())
    
    print(f"  - Patch注意力聚合参数: {attention_params:,}")
    print(f"  - 交叉注意力参数: {cross_attn_params:,}")
    print(f"  - 分类器参数: {classifier_params:,}")
    
    total_trainable = lora_param_count + attention_params + cross_attn_params + classifier_params
    print(f"  - 总可训练参数: {total_trainable:,}")
    print(f"  - 参数效率: {total_trainable / (frozen_count + total_trainable) * 100:.2f}%")
    
    model = model.to(device)
    
    print(f"\n{'='*60}")
    print(f"模型: {model_name} + LoRA + CLS+Patch")
    print(f"输入尺寸: 224x224")
    print(f"可训练参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"总参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*60}")
    print(f"\n模型架构（增强版）:")
    print(f"  - Backbone: DINOv3-Base (with LoRA)")
    print(f"  - 特征提取:")
    print(f"    → Patch注意力聚合: 可学习权重聚合")
    print(f"    → 交叉注意力融合: CLS↔Patch (8 heads)")
    print(f"  - 拼接维度: {hidden_dim * 2}")
    print(f"  - 分类器: {hidden_dim * 2} -> {hidden_dim} -> {hidden_dim//2} -> {hidden_dim//4} -> {num_classes}")
    print(f"\nLoRA 配置:")
    print(f"  - Rank: {lora_rank}")
    print(f"  - Alpha: {lora_alpha}")
    print(f"  - 注入位置: Attention QKV + MLP fc1/fc2")
    print(f"\n学习率调度器配置:")
    print(f"  - 类型: OneCycleLR (带Warmup)")
    print(f"  - Warmup: 10% epochs")
    print(f"  - 策略: 余弦退火")
    print(f"  - 总训练轮数: 100 epochs")

    # 2. 损失函数、优化器、学习率调度器
    criterion = CrossEntropyLoss(label_smoothing=0.05)  # 0.1 -> 0.05，降低正则化强度
    
    # LoRA 微调策略：两组参数（LoRA + 所有新增组件）
    # 收集 LoRA 参数
    lora_params = []
    for name, param in model.named_parameters():
        if 'lora' in name and param.requires_grad:
            lora_params.append(param)
    
    # 收集所有新增组件的参数（注意力聚合 + 交叉注意力 + 分类器）
    new_components_params = (
        list(model.patch_attention.parameters()) +
        list(model.cross_attention.parameters()) +
        list(model.classifier.parameters())
    )
    
    # 创建参数组
    use_lion = LION_AVAILABLE  # 如果 Lion 可用则使用
    
    if use_lion:
        # Lion 优化器：学习率更小，weight_decay 更大
        # LoRA 建议较低学习率 - 进一步降低以提高稳定性
        param_groups = [
            {'params': lora_params, 'lr': 2e-4, 'name': 'lora'},
            {'params': new_components_params, 'lr': 5e-4, 'name': 'new_components'}
        ]
        optimiser = Lion(param_groups, weight_decay=1e-1, betas=(0.9, 0.99))
        optimizer_name = "Lion"
    else:
        # AdamW 优化器（备用）
        param_groups = [
            {'params': lora_params, 'lr': 5e-4, 'name': 'lora'},
            {'params': new_components_params, 'lr': 1e-3, 'name': 'new_components'}
        ]
        optimiser = AdamW(param_groups, weight_decay=5e-2)
        optimizer_name = "AdamW"
    
    print(f"\n✓ 优化器: {optimizer_name}")
    print(f"✓ LoRA 微调模式")
    if use_lion:
        print(f"  - LoRA 学习率: 2e-4")
        print(f"  - 新增组件学习率: 5e-4 (注意力+交叉注意力+分类器)")
    else:
        print(f"  - LoRA 学习率: 5e-4")
        print(f"  - 新增组件学习率: 1e-3")
    print(f"  - 参数组数: {len(param_groups)}")
    
    # 详细信息（可选，用于调试）
    print(f"\n参数组详情:")
    total_params = 0
    for i, group in enumerate(param_groups):
        num_params = sum(p.numel() for p in group['params'])
        total_params += num_params
        print(f"  [{i+1}] {group['name']:15s} | LR: {group['lr']:.2e} | 参数数: {num_params:,}")
    print(f"  总可训练参数: {total_params:,}")
    
    # 3. 加载检查点
    start_epoch = 0
    best_val_acc = 0.0
    results = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    
    if os.path.exists(CHECKPOINT_PATH):
        print("--- 加载检查点 ---")
        checkpoint = torch.load(CHECKPOINT_PATH)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimiser.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_val_acc = checkpoint['best_val_acc']
        results = checkpoint['results']
        print(f"从 epoch {start_epoch + 1} 继续训练")
    
    # 创建 EMA
    ema = EMA(model, decay=0.9995)
    print(f"\n✓ EMA 已创建 (decay=0.9995)")
    
    # 如果有保存的EMA状态，恢复它
    if os.path.exists(CHECKPOINT_PATH) and 'ema_shadow' in checkpoint:
        ema.shadow = checkpoint['ema_shadow']
        print("✓ EMA 状态已恢复")
    
    # 使用 OneCycleLR 调度器（带Warmup的余弦退火）
    from torch.optim.lr_scheduler import OneCycleLR
    
    num_epochs = 100
    scheduler = OneCycleLR(
        optimiser,
        max_lr=[2e-4, 5e-4] if use_lion else [5e-4, 1e-3],  # 对应LoRA和Classifier
        epochs=num_epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,  # 10% warmup
        anneal_strategy='cos',
        div_factor=25.0,  # 初始lr = max_lr / div_factor
        final_div_factor=10000.0  # 最终lr = max_lr / final_div_factor
    )
    
    # 如果是从检查点恢复，加载调度器状态
    if os.path.exists(CHECKPOINT_PATH):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    # 4. 开始训练
    print("\n" + "="*60)
    print(f"开始训练 MaxVIT V8.4.7 全面增强版 ({model_name} + LoRA)")
    print("="*60)
    print("\n核心优化点:")
    print(f"  1. {model_name} - 先进预训练模型 (Meta 2024)")
    print(f"  2. LoRA 参数高效微调 - 只训练 {total_trainable:,} 参数")
    print(f"     • LoRA rank={lora_rank}, alpha={lora_alpha}")
    print(f"     • 注入到 Attention QKV + MLP")
    print(f"     • 参数效率: {total_trainable / (frozen_count + total_trainable) * 100:.2f}%")
    print(f"  3. 增强的特征提取")
    print(f"     • 注意力加权的Patch tokens聚合")
    print(f"     • CLS和Patch的交叉注意力融合（8 heads）")
    print(f"     • 更深的4层分类器网络")
    print(f"  4. {optimizer_name} 优化器 - {'内存高效，收敛快' if use_lion else '稳定可靠'}")
    if use_lion:
        print("     • LoRA lr=2e-4, 新增组件 lr=5e-4")
    else:
        print("     • LoRA lr=5e-4, 新增组件 lr=1e-3")
    print(f"  5. 温和数据增强")
    print(f"     • Mixup (10%概率, alpha=0.2)")
    print(f"  6. EMA 指数移动平均 (decay=0.9995)")
    print(f"  7. OneCycleLR 调度器 (10% Warmup)")
    print(f"\n训练轮数: {num_epochs} epochs")
    print("预期验证准确率: 94-97% (相比基础版提升3-5%)")
    print("\n✓ 显存需求: 4-6GB")
    print("✓ 全面优化：注意力+交叉注意力+EMA+Mixup+OneCycleLR")
    print("="*60 + "\n")
    
    start_time = timer()
    train_model(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        criterion=criterion,
        acc_fn=accuracy_fn,
        optimiser=optimiser,
        scheduler=scheduler,
        num_epochs=num_epochs,
        start_epoch=start_epoch,
        best_val_acc=best_val_acc,
        results=results,
        ema=ema,
        mixup_prob=0.0,  # 取消Mixup，模型已经足够泛化
        mixup_alpha=0.0
    )
    end_time = timer()
    print(f"\n总训练时间: {end_time - start_time:.3f} 秒")
    print(f"最佳验证准确率: {best_val_acc/100:.4f}")
