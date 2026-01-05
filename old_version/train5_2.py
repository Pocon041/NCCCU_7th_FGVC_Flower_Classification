'''
Swin Transformer V5.2 - EMA + SWA + 早停完整优化版
1. Swin V2 Small (50M) → Swin V2 Base (88M)
2. 解冻所有层进行训练）
3. EMA（指数移动平均）
4. SWA（随机权重平均）
5. Mixup + CutMix 组合（各占一半概率）
6. 添加 DropPath
7. 添加 SE通道注意力
8. 分类头添加残差连接
9. 更深的分类头 + LayerNorm + 渐进式Dropout
10. 分层学习率策略（底层较小，顶层较大）
11. Warmup + CosineAnnealing 学习率调度
12. TTA
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from torchvision.models import swin_v2_b, Swin_V2_B_Weights
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.nn import CrossEntropyLoss
from tqdm.auto import tqdm
from timeit import default_timer as timer
from typing import Callable, Dict, List
from torch.utils.data import DataLoader

from data_torch_process import train_loader, val_loader, full_dataset

CHECKPOINT_PATH = "checkpoint5_2.pth"
BEST_MODEL_PATH = "flower_model_v5_2.pth"
SWA_MODEL_PATH = "flower_model_v5_2_swa.pth"
EMA_MODEL_PATH = "flower_model_v5_2_ema.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"


class EMA:
    """
    指数移动平均
    维护模型参数的移动平均，使训练更稳定，泛化性能更好
    """
    def __init__(self, model, decay=0.9999):
        """
        Args:
            model: 要追踪的模型
            decay: 衰减率，越接近1越平滑（0.999-0.9999）
        """
        self.decay = decay
        self.shadow = {}
        self.original = {}
        
        # 初始化 shadow（影子参数）
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self, model):
        """更新 EMA 参数"""
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self, model):
        """将 EMA 参数应用到模型（验证时使用）"""
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.original[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self, model):
        """恢复原始参数（训练时使用）"""
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.original
                param.data = self.original[name]
        self.original = {}


class EarlyStopping:
    """
    早停机制
    当验证准确率不再提升时，自动停止训练
    """
    def __init__(self, patience=10, min_delta=0.0):
        """
        Args:
            patience: 容忍多少个 epoch 不提升
            min_delta: 最小提升幅度（小于此值视为没有提升）
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
    
    def __call__(self, val_acc, epoch):
        """
        检查是否应该早停
        
        Args:
            val_acc: 当前验证准确率
            epoch: 当前 epoch
            
        Returns:
            should_stop: 是否应该停止训练
        """
        score = val_acc
        
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            print(f'早停计数: {self.counter}/{self.patience} (最佳: {self.best_score:.2f}% @ epoch {self.best_epoch})')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        
        return self.early_stop


class TestTimeAugmentation:
    """
    测试时增强（TTA）类
    对同一张图像应用多种变换，对预测结果求平均以提升准确率
    """
    def __init__(self, use_hflip=True, use_vflip=True, use_rotate=False):
        """
        Args:
            use_hflip: 是否使用水平翻转
            use_vflip: 是否使用垂直翻转
            use_rotate: 是否使用旋转（慢）
        """
        self.use_hflip = use_hflip
        self.use_vflip = use_vflip
        self.use_rotate = use_rotate
        
        # 统计使用的增强数量
        self.num_augments = 1  # 原始图像
        if use_hflip:
            self.num_augments += 1
        if use_vflip:
            self.num_augments += 1
        if use_rotate:
            self.num_augments += 3  # 90/180/270度
    
    def __call__(self, model, images):
        """
        对一批图像应用 TTA
        
        Args:
            model: 模型
            images: 输入图像 [B, C, H, W]
            
        Returns:
            avg_logits: 平均后的预测 logits [B, num_classes]
        """
        batch_logits = []
        
        # 1. 原始图像
        logits = model(images)
        batch_logits.append(logits)
        
        # 2. 水平翻转
        if self.use_hflip:
            flipped = torch.flip(images, dims=[3])  # 水平翻转
            logits = model(flipped)
            batch_logits.append(logits)
        
        # 3. 垂直翻转
        if self.use_vflip:
            flipped = torch.flip(images, dims=[2])  # 垂直翻转
            logits = model(flipped)
            batch_logits.append(logits)
        
        # 4. 旋转（可选，会显著增加计算时间）
        if self.use_rotate:
            # 90度旋转
            rotated = torch.rot90(images, k=1, dims=[2, 3])
            logits = model(rotated)
            batch_logits.append(logits)
            
            # 180度旋转
            rotated = torch.rot90(images, k=2, dims=[2, 3])
            logits = model(rotated)
            batch_logits.append(logits)
            
            # 270度旋转
            rotated = torch.rot90(images, k=3, dims=[2, 3])
            logits = model(rotated)
            batch_logits.append(logits)
        
        # 对所有增强的预测求平均
        avg_logits = torch.stack(batch_logits).mean(dim=0)
        
        return avg_logits


class DropPath(nn.Module):
    """随机丢弃路径（Stochastic Depth），比普通 Dropout 更适合 Transformer"""
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        
        keep_prob = 1 - self.drop_prob
        # 为每个样本生成随机 mask
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  # 二值化
        
        # 除以 keep_prob 保持期望不变
        output = x.div(keep_prob) * random_tensor
        return output


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力模块"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # x: [B, C]
        # 学习每个通道的重要性权重
        scale = self.fc(x)
        return x * scale


class ResidualBlockWithSE(nn.Module):
    """带 SE 注意力和 DropPath 的残差块"""
    def __init__(self, in_features, out_features, dropout=0.2, drop_path=0.1, use_se=True):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.ln = nn.LayerNorm(out_features)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path)
        
        # SE 注意力模块
        self.use_se = use_se
        if use_se:
            self.se = SEBlock(out_features, reduction=16)
        
        # 残差连接的投影层（如果维度不同）
        if in_features != out_features:
            self.residual_proj = nn.Linear(in_features, out_features)
        else:
            self.residual_proj = nn.Identity()
    
    def forward(self, x):
        identity = self.residual_proj(x)
        
        out = self.fc(x)
        out = self.ln(out)
        out = out + identity  # 残差连接
        out = self.act(out)
        
        # 应用 SE 注意力
        if self.use_se:
            out = self.se(out)
        
        out = self.dropout(out)
        out = self.drop_path(out)  # DropPath
        
        return out


class ResidualClassifierWithSE(nn.Module):
    """带 SE 注意力和 DropPath 的分类器"""
    def __init__(self, in_features, num_classes):
        super().__init__()
        
        # 第一个残差块：保持维度，使用 SE 和 DropPath
        self.block1 = ResidualBlockWithSE(
            in_features, 
            in_features, 
            dropout=0.3, 
            drop_path=0.1,
            use_se=True
        )
        
        # 第二个残差块：降维，使用 SE 和 DropPath
        self.block2 = ResidualBlockWithSE(
            in_features, 
            in_features // 2, 
            dropout=0.2, 
            drop_path=0.05,
            use_se=True
        )
        
        # 输出层
        self.fc_out = nn.Linear(in_features // 2, num_classes)
    
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.fc_out(x)
        return x


def rand_bbox(size, lam):
    """CutMix 的边界框生成"""
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2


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
    augment_prob: float,
    mixup_alpha: float,
    cutmix_alpha: float,
    ema: EMA = None,
    device: str = device
) -> tuple[float, float]:
    """
    训练步骤，支持 Mixup + CutMix 组合
    
    Args:
        augment_prob: 总的数据增强概率（0.3 表示 30% 的样本会被增强）
        mixup_alpha: Mixup 的 Beta 分布参数（0.4 表示温和混合）
        cutmix_alpha: CutMix 的 Beta 分布参数（0.4 表示温和混合）
        ema: EMA 实例（如果不为 None，每步都更新 EMA）
    """
    train_loss, train_acc = 0, 0
    model.train()
    
    for X, y in tqdm(train_dataloader, desc="训练中"):
        X, y = X.to(device), y.to(device)
        r = np.random.rand(1)
        
        # 30% 概率应用数据增强
        if r < augment_prob:
            # 50% 概率 CutMix，50% 概率 Mixup
            use_cutmix = np.random.rand(1) < 0.5
            
            if use_cutmix and cutmix_alpha > 0:
                # CutMix：裁剪并粘贴图像区域
                lam = np.random.beta(cutmix_alpha, cutmix_alpha)
                rand_index = torch.randperm(X.size()[0]).to(device)
                target_a, target_b = y, y[rand_index]
                
                bbx1, bby1, bbx2, bby2 = rand_bbox(X.size(), lam)
                X[:, :, bbx1:bbx2, bby1:bby2] = X[rand_index, :, bbx1:bbx2, bby1:bby2]
                
                # 根据实际裁剪面积调整 lambda
                lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (X.size()[-1] * X.size()[-2]))
                
                y_pred_logits = model(X)
                loss = criterion(y_pred_logits, target_a) * lam + \
                       criterion(y_pred_logits, target_b) * (1. - lam)
            
            elif mixup_alpha > 0:
                # Mixup：像素级混合
                lam = np.random.beta(mixup_alpha, mixup_alpha)
                rand_index = torch.randperm(X.size()[0]).to(device)
                target_a, target_b = y, y[rand_index]
                
                # 混合图像
                X = lam * X + (1 - lam) * X[rand_index]
                
                y_pred_logits = model(X)
                loss = criterion(y_pred_logits, target_a) * lam + \
                       criterion(y_pred_logits, target_b) * (1. - lam)
            else:
                # 如果 alpha 为 0，正常训练
                y_pred_logits = model(X)
                loss = criterion(y_pred_logits, y)
        else:
            # 70% 概率正常训练
            y_pred_logits = model(X)
            loss = criterion(y_pred_logits, y)
        
        y_preds = torch.argmax(torch.softmax(y_pred_logits, dim=1), dim=1)
        train_loss += loss.item()
        train_acc += acc_fn(y_preds, y)
        
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()
        
        # 更新 EMA
        if ema is not None:
            ema.update(model)
    
    return train_loss / len(train_dataloader), train_acc / len(train_dataloader)


def val_step(
    model: nn.Module,
    val_dataloader: DataLoader,
    criterion: nn.Module,
    acc_fn: Callable[[torch.Tensor, torch.Tensor], float],
    device: str = device,
    use_tta: bool = False,
    tta_augmenter: TestTimeAugmentation = None
) -> tuple[float, float]:
    """
    验证步骤
    
    Args:
        model: 模型
        val_dataloader: 验证数据加载器
        criterion: 损失函数
        acc_fn: 准确率函数
        device: 设备
        use_tta: 是否使用TTA
        tta_augmenter: TTA增强器实例
    """
    val_loss, val_acc = 0, 0
    model.eval()
    
    with torch.inference_mode():
        for X, y in tqdm(val_dataloader, desc="验证中"):
            X, y = X.to(device), y.to(device)
            
            # 使用 TTA 或正常推理
            if use_tta and tta_augmenter is not None:
                y_pred_logits = tta_augmenter(model, X)
            else:
                y_pred_logits = model(X)
            
            loss = criterion(y_pred_logits, y)
            val_loss += loss.item()
            val_acc += acc_fn(torch.argmax(torch.softmax(y_pred_logits, dim=1), dim=1), y)
    
    return val_loss / len(val_dataloader), val_acc / len(val_dataloader)


def save_checkpoint(epoch, model, optimizer, scheduler, best_val_acc, results):
    print("--- 保存检查点 ---")
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_acc': best_val_acc,
        'results': results
    }, CHECKPOINT_PATH)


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
    augment_prob: float = 0.3,
    mixup_alpha: float = 0.4,
    cutmix_alpha: float = 0.4,
    use_tta: bool = True,
    tta_augmenter: TestTimeAugmentation = None,
    use_ema: bool = True,
    use_swa: bool = True,
    swa_start_epoch: int = 40,
    early_stopping_patience: int = 15
) -> Dict[str, List[float]]:
    """主训练循环 - 包含 EMA、SWA 和早停"""
    
    # 初始化 EMA
    ema = EMA(model, decay=0.9999) if use_ema else None
    if ema:
        print("✓ EMA 已启用 (decay=0.9999)")
    # 初始化 SWA
    swa_model = None
    swa_scheduler = None
    if use_swa:
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimiser, swa_lr=0.0001)
        print(f"✓ SWA 将从 epoch {swa_start_epoch+1} 开始")
    # 初始化早停
    early_stopping = EarlyStopping(patience=early_stopping_patience, min_delta=0.001)
    print(f"✓ 早停已启用 (patience={early_stopping_patience})")
    
    best_ema_acc = 0.0
    
    for epoch in range(start_epoch, num_epochs):
        print(f'\nEpoch {epoch+1}/{num_epochs}')
        
        # 训练步骤
        train_loss, train_acc = train_step(
            model, train_dataloader, criterion, acc_fn, optimiser, 
            augment_prob, mixup_alpha, cutmix_alpha, ema, device
        )
        
        # 验证步骤（使用原始模型）
        val_loss, val_acc = val_step(
            model, val_dataloader, criterion, acc_fn, device, 
            use_tta=use_tta, tta_augmenter=tta_augmenter
        )

        print(f'训练 - 损失: {train_loss:.4f}, 准确率: {train_acc/100:.4f}')
        tta_marker = " (TTA)" if use_tta else ""
        print(f'验证{tta_marker} - 损失: {val_loss:.4f}, 准确率: {val_acc/100:.4f}')
        
        # 验证 EMA 模型
        if ema is not None:
            ema.apply_shadow(model)
            ema_val_loss, ema_val_acc = val_step(
                model, val_dataloader, criterion, acc_fn, device, 
                use_tta=use_tta, tta_augmenter=tta_augmenter
            )
            ema.restore(model)
            print(f'验证 (EMA+TTA) - 损失: {ema_val_loss:.4f}, 准确率: {ema_val_acc/100:.4f}')
            
            # 保存最佳 EMA 模型
            if ema_val_acc > best_ema_acc:
                best_ema_acc = ema_val_acc
                ema.apply_shadow(model)
                torch.save(model.state_dict(), EMA_MODEL_PATH)
                ema.restore(model)
                print(f"✓ 保存最佳 EMA 模型，验证准确率: {ema_val_acc/100:.4f}")

        # 保存最佳原始模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"✓ 保存最佳模型，验证准确率: {val_acc/100:.4f}")

        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["val_loss"].append(val_loss)
        results["val_acc"].append(val_acc)

        # SWA 更新（从指定 epoch 开始）
        if use_swa and epoch >= swa_start_epoch:
            swa_model.update_parameters(model)
            swa_scheduler.step()
            print(f"SWA 权重已更新")
        else:
            scheduler.step()
        
        lr_string = ", ".join([f"{g['lr']:.6f}" for g in optimiser.param_groups])
        print(f"当前学习率: [{lr_string}]")
        
        save_checkpoint(epoch + 1, model, optimiser, scheduler, best_val_acc, results)
        
        # 早停检查（使用 EMA 准确率如果可用，否则使用原始准确率）
        check_acc = ema_val_acc if ema is not None else val_acc
        if early_stopping(check_acc, epoch + 1):
            print(f"\n早停触发！验证准确率已经 {early_stopping.patience} 个 epoch 没有提升。")
            print(f"最佳准确率: {early_stopping.best_score:.2f}% (epoch {early_stopping.best_epoch})")
            break
    
    # 训练结束后，更新 SWA 的 BN 统计量并评估
    if use_swa and swa_model is not None:
        print("\n" + "="*60)
        print("更新 SWA 模型的 BatchNorm 统计量...")
        print("="*60)
        torch.optim.swa_utils.update_bn(train_dataloader, swa_model, device=device)
        
        print("\n评估 SWA 模型...")
        swa_val_loss, swa_val_acc = val_step(
            swa_model, val_dataloader, criterion, acc_fn, device,
            use_tta=use_tta, tta_augmenter=tta_augmenter
        )
        print(f'SWA 模型验证 (TTA) - 损失: {swa_val_loss:.4f}, 准确率: {swa_val_acc/100:.4f}')
        
        # 保存 SWA 模型
        torch.save(swa_model.state_dict(), SWA_MODEL_PATH)
        print(f"✓ SWA 模型已保存: {SWA_MODEL_PATH}")
        
        print(f"\n最终结果对比:")
        print(f"  - 原始最佳模型: {best_val_acc/100:.4f}")
        if ema is not None:
            print(f"  - EMA 最佳模型:  {best_ema_acc/100:.4f}")
        print(f"  - SWA 模型:      {swa_val_acc/100:.4f}")

    return results


if __name__ == '__main__':
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # 1. 模型定义
    print("="*60)
    print("加载 Swin Transformer V2 Base (88M 参数)")
    print("="*60)
    model = swin_v2_b(weights=Swin_V2_B_Weights.DEFAULT)
    
    # 全层微调：解冻所有层
    print("\n🔓 解冻所有层进行全模型微调...")
    for param in model.parameters():
        param.requires_grad = True
    
    num_classes = len(full_dataset.classes)
    in_features = model.head.in_features
    
    # 使用带 SE 注意力和 DropPath 的分类器
    model.head = ResidualClassifierWithSE(in_features, num_classes)
    
    model = model.to(device)
    
    # 创建 TTA 增强器（仅使用水平和垂直翻转，速度较快）
    tta_augmenter = TestTimeAugmentation(
        use_hflip=True,   # 水平翻转
        use_vflip=True,   # 垂直翻转
        use_rotate=False  # 不使用旋转（太慢）
    )
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n模型信息:")
    print(f"  - 模型: Swin Transformer V2 Base")
    print(f"  - 总参数量: {total_params:,}")
    print(f"  - 可训练参数: {trainable_params:,} (100%)")
    print(f"  - 分类头输入维度: {in_features}")
    print(f"\n分类头结构: ResidualClassifierWithSE")
    print(f"  - Block1: {in_features} -> {in_features} (残差 + SE + DropPath 0.1)")
    print(f"  - Block2: {in_features} -> {in_features // 2} (残差 + SE + DropPath 0.05)")
    print(f"  - Output: {in_features // 2} -> {num_classes}")
    print(f"  - SE reduction: 16")
    print(f"\n数据增强配置:")
    print(f"  - 增强概率: 30%")
    print(f"  - Mixup alpha: 0.4 (温和)")
    print(f"  - CutMix alpha: 0.4 (温和)")
    print(f"\nTTA 配置:")
    print(f"  - 水平翻转: 1")
    print(f"  - 垂直翻转: 1")
    print(f"  - 旋转增强: 0 (关闭以加快速度)")
    print(f"  - 总增强数: {tta_augmenter.num_augments}x")
    
    print(f"\n新增优化:")
    print(f"  - EMA: 1 (decay=0.9999)")
    print(f"  - SWA: 1 (从 epoch 41 开始)")
    print(f"  - 早停: 1 (patience=15)")

    # 2. 损失函数、优化器、学习率调度器
    criterion = CrossEntropyLoss(label_smoothing=0.1)
    
    # 层学习率策略：底层较小，顶层较大
    # Swin V2 Base 的 features 有 8 个 stage，我们为不同层设置不同的学习率
    print(f"\n学习率策略:")
    print(f"  - 策略: 分层学习率 (底层小，顶层大)")
    
    if hasattr(model, 'features') and isinstance(model.features, nn.Sequential):
        num_stages = len(model.features)
        print(f"  - 特征提取器层数: {num_stages}")
        
        # 为不同的 stage 设置不同的学习率
        param_groups = []
        
        # 前面的层使用较小的学习率
        for i in range(num_stages // 2):
            param_groups.append({
                'params': model.features[i].parameters(), 
                'lr': 1e-5  # 底层使用很小的学习率
            })
            print(f"  - Stage {i}: lr=1e-5")
        
        # 中间的层
        for i in range(num_stages // 2, num_stages - 2):
            param_groups.append({
                'params': model.features[i].parameters(), 
                'lr': 5e-5
            })
            print(f"  - Stage {i}: lr=5e-5")
        
        # 最后两层使用较大的学习率
        for i in range(num_stages - 2, num_stages):
            param_groups.append({
                'params': model.features[i].parameters(), 
                'lr': 1e-4
            })
            print(f"  - Stage {i}: lr=1e-4")
        
        # 分类头使用最大的学习率
        param_groups.append({
            'params': model.head.parameters(), 
            'lr': 2e-3
        })
        print(f"  - 分类头: lr=2e-3")
        
        optimiser = AdamW(param_groups, weight_decay=1e-2)
    else:
        # 如果无法访问 features，使用简单的两层学习率
        optimiser = AdamW([
            {'params': model.features.parameters(), 'lr': 5e-5},
            {'params': model.head.parameters(), 'lr': 2e-3}
        ], weight_decay=1e-2)
        print(f"  - 特征提取器: lr=5e-5")
        print(f"  - 分类头: lr=2e-3")
    
    # 3. 加载检查点
    start_epoch = 0
    best_val_acc = 0.0
    results = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    
    if os.path.exists(CHECKPOINT_PATH):
        print("\n--- 加载检查点 ---")
        checkpoint = torch.load(CHECKPOINT_PATH)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimiser.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_val_acc = checkpoint['best_val_acc']
        results = checkpoint['results']
        print(f"从 epoch {start_epoch + 1} 继续训练")
    
    # Warmup (5 epochs) + Cosine Annealing (45 epochs)
    warmup_scheduler = LinearLR(optimiser, start_factor=0.1, total_iters=5)
    cosine_scheduler = CosineAnnealingLR(optimiser, T_max=45, eta_min=1e-6)
    scheduler = SequentialLR(optimiser, [warmup_scheduler, cosine_scheduler], milestones=[5])
    
    # 如果是从检查点恢复，加载调度器状态
    if os.path.exists(CHECKPOINT_PATH):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    # 4. 开始训练
    print("\n" + "="*60)
    print("开始训练 Swin Transformer V5.2 (EMA + SWA + 早停)")
    print("改进: Base 模型 + 全层微调 + EMA + SWA + 早停 + TTA")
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
        num_epochs=50,
        start_epoch=start_epoch,
        best_val_acc=best_val_acc,
        results=results,
        augment_prob=0.3,      # 30% 概率应用增强（温和）
        mixup_alpha=0.4,       # Mixup alpha=0.4（温和）
        cutmix_alpha=0.4,      # CutMix alpha=0.4（温和）
        use_tta=True,          # 启用 TTA
        tta_augmenter=tta_augmenter,
        use_ema=True,          # 启用 EMA
        use_swa=True,          # 启用 SWA
        swa_start_epoch=40,    # SWA 从 epoch 40 开始
        early_stopping_patience=15  # 早停 patience=15
    )
    end_time = timer()
    print(f"\n总训练时间: {end_time - start_time:.3f} 秒")
    print(f"最佳验证准确率: {best_val_acc/100:.4f}")
