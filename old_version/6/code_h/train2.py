'''
DINOv3-AFM V3 自适应融合模型 - 反偷懒鲁棒性增强版
(Adaptive Fusion Model V3 - Anti-Laziness Enhanced)

架构组件：
- DINOv3-Base: Meta 2024 自监督特征提取（只微调最后3层）
- FPN-Head: 多尺度特征金字塔聚合
- CBAM(ELA): 极值局部通道注意力 + 空间注意力
  * ELA: 局部极值捕获 (LMP) + 全局聚合 (GAP)
  * 返回空间注意力图用于区域裁剪
- AttentionCropper: 注意力引导的区域裁剪模块（带抖动）
  * 根据空间注意力图定位最具判别性区域
  * 训练时添加±5像素随机偏移，防止过拟合
- 三分支自适应融合:
  * 全局分支: 处理原始图像，提供上下文语义
  * 局部分支1: 0.6 裁剪尺度，捕获较大范围上下文
  * 局部分支2: 0.4 裁剪尺度，捕获精细局部细节
  * 温度控制 Softmax (τ=1.5): 防止权重过早塌缩
- CBP: 紧凑双线性池化（每个分支独立的二阶特征交互）
- 自适应 Logits 融合: 三个分类头 + 温度调节权重融合

V3 反偷懒优化策略：
- Lion 优化器 + LLRD（层级学习率衰减）
- Cosine Annealing Warm Restarts
- 多任务损失（反偷懒权重调整）
  * lambda_g=0.3 (全局权重降低)
  * lambda_l1=0.8, lambda_l2=0.8 (局部权重增强)
- 特征一致性损失 (FCL): lambda_fcl=0.1
  * 强制两个局部特征保持相似，提升鲁棒性
- 权重塌缩惩罚 (CP): lambda_cp=0.001
  * 显式惩罚全局权重接近1.0
- 温度参数τ控制:
  * Epoch 1-80: 冻结τ=1.5，强制权重分布均匀
  * Epoch 81+: 解冻τ，学习最佳温度
- Mixup + CutMix 数据增强
- DropPath 正则化
- EMA（指数移动平均）
- TTA（测试时增强）
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import copy
import timm
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LinearLR, SequentialLR
from lion_pytorch import Lion
from torch.nn import CrossEntropyLoss
from tqdm.auto import tqdm
from timeit import default_timer as timer
from typing import Callable, Dict, List
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset, random_split

# 导入自定义模块
from model import MaxViTWithFPN, EMA, TestTimeAugmentation
from utils import train_step, val_step, save_checkpoint, accuracy_fn, rand_bbox

# 数据加载代码
data_path = "../../dataset"

# $env:HF_ENDPOINT = "https://hf-mirror.com"
# HF_ENDPOINT=https://hf-mirror.com python train.py

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(448, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_test_transform = transforms.Compose([
    transforms.Resize(512),
    transforms.CenterCrop(448),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 加载完整数据集
full_dataset = ImageFolder(root=data_path)

# 划分数据集
torch.manual_seed(42)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_subset, val_subset = random_split(full_dataset, [train_size, val_size])

class SubsetWrapper(Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.subset)

# 应用不同的数据变换
train_dataset = SubsetWrapper(train_subset, transform=train_transform)
val_dataset = SubsetWrapper(val_subset, transform=val_test_transform)

BATCH_SIZE = 16
NUM_WORKERS = 4

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS
)

val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

CHECKPOINT_PATH = "../model/checkpoint8_4_2_dinov3_base.pth"
BEST_MODEL_PATH = "../model/best_model.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"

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
    ema: EMA = None,
    first_restart_epoch: int = 30,
    reduced_classifier_lr: float = 1e-4
) -> Dict[str, List[float]]:
    """主训练循环"""
    lr_reduced = False  # 标记是否已降低学习率
    
    for epoch in range(start_epoch, num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        
        # === 温度参数τ的训练控制 ===
        # Epoch 1-80: 冻结τ，强制 Softmax 柔化，防止权重过早塌缩
        # Epoch 81+: 解冻τ，让模型学习最佳温度
        if epoch == 80:
            if hasattr(model, 'mval_classifier') and hasattr(model.mval_classifier, 'tau'):
                model.mval_classifier.tau.requires_grad = True
                print("\n" + "="*60)
                print("🌡️  解冻温度参数 τ (Epoch 81)")
                print("   模型现在可以学习最佳温度值")
                print("="*60 + "\n")
        
        # 检测第一次热重启，降低分类头学习率
        if epoch == first_restart_epoch and not lr_reduced:
            print("\n" + "="*60)
            print("🔥 检测到第一次热重启 (Warm Restart)")
            print(f"📉 降低分类头学习率: 1.8e-4 → {reduced_classifier_lr:.1e}")
            print("="*60 + "\n")
            
            # 找到分类器参数组并降低学习率
            # 需要同时修改 optimizer 和 scheduler 的 base_lrs
            for i, param_group in enumerate(optimiser.param_groups):
                if 'mval_classifier' in param_group['name'] or \
                   'attention_cropper' in param_group['name'] or \
                   'fpn_classifier' in param_group['name']:
                    # 修改 optimizer 的当前学习率
                    param_group['lr'] = reduced_classifier_lr
                    # ⭐ 关键：修改 scheduler 的 base_lrs，否则会被覆盖
                    scheduler.base_lrs[i] = reduced_classifier_lr
            
            lr_reduced = True
        
        train_loss, train_acc = train_step(
            model, train_dataloader, criterion, acc_fn, optimiser, 
            augment_prob, mixup_alpha, cutmix_alpha, ema, device,
            lambda_sa=0.05,  # 增大空间注意力选择性损失权重（从0.01提升到0.05）
            lambda_info_nce=0.05
        )
        
        # 使用 TTA 和 EMA 进行验证
        val_loss, val_acc = val_step(
            model, val_dataloader, criterion, acc_fn, device, 
            use_tta=use_tta, tta_augmenter=tta_augmenter,
            use_ema=use_ema, ema=ema
        )

        print(f'训练 - 损失: {train_loss:.4f}, 准确率: {train_acc/100:.4f}')
        markers = []
        if use_tta:
            markers.append("TTA")
        if use_ema:
            markers.append("EMA")
        marker_str = f" ({' + '.join(markers)})" if markers else ""
        print(f'验证{marker_str} - 损失: {val_loss:.4f}, 准确率: {val_acc/100:.4f}')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
            # 如果使用 EMA，保存 EMA 参数作为最佳模型
            if use_ema and ema is not None:
                # 临时应用 EMA 参数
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

        scheduler.step()
        lr_string = ", ".join([f"{g['lr']:.6f}" for g in optimiser.param_groups])
        print(f"当前学习率: [{lr_string}]")
        
        # 打印自适应权重分布
        if hasattr(model, 'mval_classifier') and hasattr(model.mval_classifier, 'adaptive_weights'):
            with torch.no_grad():
                weights = F.softmax(model.mval_classifier.adaptive_weights, dim=0)
                print(f"自适应权重: 全局={weights[0].item():.3f}, "
                      f"局部1={weights[1].item():.3f}, 局部2={weights[2].item():.3f}")
        
        # 打印空间注意力统计信息（用于监控）
        if hasattr(model, 'mval_classifier') and epoch % 5 == 0:  # 每5个epoch打印一次
            model.eval()
            with torch.no_grad():
                try:
                    # 使用验证集的一个样本进行测试
                    test_X, _ = next(iter(val_dataloader))
                    test_X = test_X[:1].to(device)
                    test_features = model._forward_backbone(test_X)
                    _, test_att, test_logits = model.mval_classifier.forward(
                        test_features, return_attention=True, return_raw_logits=True
                    )
                    att_std = test_att.std().item()
                    att_mean = test_att.mean().item()
                    logits_max = test_logits.abs().max().item()
                    logits_mean = test_logits.abs().mean().item()
                    print(f"空间注意力统计: att_mean={att_mean:.4f}, att_std={att_std:.6f}, "
                          f"logits_max={logits_max:.2f}, logits_mean={logits_mean:.2f}")
                except:
                    pass
            model.train()
        
        save_checkpoint(epoch + 1, model, optimiser, scheduler, best_val_acc, results, ema, CHECKPOINT_PATH)

    return results

def get_dinov3_layer_wise_params(model, base_lr=3e-5, lr_decay=0.85, classifier_lr=1e-3):
    """
    为 DINOv3 (ViT) 的不同层分配不同的学习率
    """
    param_groups = []
    num_blocks = 12  # ViT-Base 有 12 个 Transformer blocks
    
    # 使用集合跟踪已添加的参数，避免重复
    added_params = set()
    
    # 为每个 block 分配学习率（从 block 6 到 block 11）
    for block_id in range(6, num_blocks):  # 只训练后 6 个 blocks
        block_params = []
        for name, param in model.backbone.named_parameters():
            # 精确匹配 block，避免匹配到其他包含数字的参数
            if f'blocks.{block_id}.' in name and param.requires_grad and id(param) not in added_params:
                block_params.append(param)
                added_params.add(id(param))
        
        if block_params:
            # 计算该 block 的学习率（越深越大）
            layer_lr = base_lr * (lr_decay ** (num_blocks - 1 - block_id))
            param_groups.append({
                'params': block_params,
                'lr': layer_lr,
                'name': f'block_{block_id}'
            })
    
    # 处理其他 backbone 参数（不在 blocks 中的，如顶层 norm）
    other_params = []
    for name, param in model.backbone.named_parameters():
        if param.requires_grad and id(param) not in added_params:
            other_params.append(param)
            added_params.add(id(param))
    
    if other_params:
        param_groups.append({
            'params': other_params,
            'lr': base_lr,
            'name': 'backbone_other'
        })
    
    # MVAL 分类器用最大学习率
    if hasattr(model, 'mval_classifier'):
        # DINOv3-MVAL 模式
        param_groups.append({
            'params': list(model.mval_classifier.parameters()),
            'lr': classifier_lr,
            'name': 'mval_classifier'
        })
        param_groups.append({
            'params': list(model.attention_cropper.parameters()),
            'lr': classifier_lr,
            'name': 'attention_cropper'
        })
    elif hasattr(model, 'fpn_classifier'):
        # 单分支模式（兼容）
        param_groups.append({
            'params': list(model.fpn_classifier.parameters()),
            'lr': classifier_lr,
            'name': 'fpn_classifier'
        })
    
    return param_groups

if __name__ == '__main__':
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # 1. 模型定义 - 尝试使用DINOV3
    model_loaded = False
    model_name = "Unknown"
    
    # 方案1: 尝试 DINOv3-Base (Meta 2024)
    try:
        print("[INFO]正在下载 DINOv3-Base 预训练模型 (Meta 2024)...")
        base_model = timm.create_model(
            'timm/vit_base_patch16_dinov3.lvd1689m', 
            pretrained=True, 
            features_only=True,
            img_size=448
        )
        print("[INFO] DINOv3-Base 模型加载成功 (448×448 输入)")
        model_name = "DINOv3-Base"
        model_loaded = True
    except Exception as e:
        print(f"DINOv3 加载失败: {e}")
    
    num_classes = len(full_dataset.classes)
    
    # 根据模型类型设置特征维度
    if 'DINOv3' in model_name:
        # DINOv3-Base (ViT) 所有层统一维度 768
        stage_dims = [768, 768, 768]
        print(f"特征维度: {stage_dims} (ViT 统一维度)")
    
    # 创建 DINOv3-MVAL 模型（多视图注意力学习）
    model = MaxViTWithFPN(
        base_model, 
        num_classes, 
        fusion_dim=768, 
        use_timm=True, 
        stage_dims=stage_dims,
        num_parts=2,  # 局部分支数量
        img_size=448,
        use_mval=True  # 启用多视图注意力学习
    )
    
    # 根据模型类型调整参数冻结策略
    if 'DINOv3' in model_name:
        # DINOv3 是 ViT 架构，只解冻最后 3 层（blocks 9-11）
        print(f"\n使用 ViT 解冻策略 (DINOv3) - 只解冻最后 3 层...")
        frozen_count = 0
        trainable_count = 0
        for name, param in model.backbone.named_parameters():
            # 只解冻最后 3 个 blocks（blocks 9-11）和顶层 norm
            if any(x in name for x in ['blocks.9.', 'blocks.10.', 'blocks.11.', 'norm']):
                param.requires_grad = True
                trainable_count += param.numel()
            else:
                param.requires_grad = False
                frozen_count += param.numel()
        print(f"  - 冻结: patch_embed + blocks 0-8")
        print(f"  - 解冻: blocks 9-11 + norm (最后 3 层)")
        print(f"  - 冻结参数: {frozen_count:,}")
        print(f"  - 训练参数: {trainable_count:,}")
    else:
        # ConvNeXt 架构，只解冻最后一个 stage
        print(f"\n使用 ConvNeXt 解冻策略 - 只解冻最后 stage...")
        frozen_count = 0
        trainable_count = 0
        for name, param in model.backbone.named_parameters():
            # 只解冻最后一个 stage (stage 3)
            if 'stages.3' in name or 'norm' in name:
                param.requires_grad = True
                trainable_count += param.numel()
            else:
                param.requires_grad = False
                frozen_count += param.numel()
        print(f"  - 冻结: stem + stages 0-2")
        print(f"  - 解冻: stage 3 + norm (最后阶段)")
        print(f"  - 冻结参数: {frozen_count:,}")
        print(f"  - 训练参数: {trainable_count:,}")
    
    # 解冻 MVAL 分类器的所有参数
    if hasattr(model, 'mval_classifier'):
        for param in model.mval_classifier.parameters():
            param.requires_grad = True
        for param in model.attention_cropper.parameters():
            param.requires_grad = True
        
        # === 温度参数τ的初始化控制 ===
        # 在 Epoch 1-80 期间冻结，防止权重过早塌缩
        if hasattr(model.mval_classifier, 'tau'):
            model.mval_classifier.tau.requires_grad = False
            print(f"\n🌡️  温度参数 τ 初始化为 {model.mval_classifier.tau.item():.2f}")
            print("   Epoch 1-80: 冻结 (防止权重塌缩)")
            print("   Epoch 81+:  可训练 (学习最佳温度)")
    elif hasattr(model, 'fpn_classifier'):
        for param in model.fpn_classifier.parameters():
            param.requires_grad = True
    
    model = model.to(device)
    
    # 创建 TTA 增强器（仅使用水平和垂直翻转，速度较快）
    tta_augmenter = TestTimeAugmentation(
        use_hflip=True,   # 水平翻转
        use_vflip=True,   # 垂直翻转
        use_rotate=False  # 不使用旋转（太慢）
    )
    
    # 创建 EMA
    ema = EMA(model, decay=0.9995)
    
    print(f"\n{'='*60}")
    print(f"模型: DINOv3-MVAL (多视图注意力学习)")
    print(f"输入尺寸: 224x224")
    print(f"架构特性:")
    print(f"  - Backbone: {model_name} + FPN")
    print(f"  - CBAM(ELA): 极值局部通道注意力 + 空间注意力")
    print(f"  - AttentionCropper: 注意力引导的区域裁剪")
    print(f"  - 双分支学习: 全局分支 + {model.num_parts} 个局部分支")
    print(f"  - CBP: 全局+局部特征的二阶交互 (1024维)")
    print(f"  - 融合维度: {1024 * (1 + model.num_parts)}维")
    print(f"可训练参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"总参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*60}")

    # 2. 损失函数、优化器、学习率调度器
    class_to_idx = full_dataset.class_to_idx
    num_classes = len(full_dataset.classes)
    class_weights = torch.ones(num_classes, dtype=torch.float32)

    hard_original_ids = [
        164, 226,
        1747, 1805,
        1777, 230,
        214, 223,
        189, 215,
        190,
        232, 243,
        1743, 1789, 1796,
        213, 231,
        236, 242,
        229, 194, 195, 201, 209, 228
    ]

    strong_hard_ids = [
        1777, 230,
        214, 223,
        1747, 1805,
        189, 215,
        190,
        232, 243
    ]

    for oid in hard_original_ids:
        key = str(oid)
        if key in class_to_idx:
            idx = class_to_idx[key]
            class_weights[idx] = 1.3

    for oid in strong_hard_ids:
        key = str(oid)
        if key in class_to_idx:
            idx = class_to_idx[key]
            if class_weights[idx] < 1.6:
                class_weights[idx] = 1.6

    class_weights = class_weights.to(device)
    criterion = CrossEntropyLoss(label_smoothing=0.1, weight=class_weights)
    
    # 创建参数组
    # Lion 优化器建议学习率比 AdamW 小 3-10 倍
    LION_AVAILABLE = True
    use_lion = LION_AVAILABLE  # 如果 Lion 可用则使用
    
    if use_lion:
        # Lion 优化器：学习率更小，weight_decay 更大
        param_groups = get_dinov3_layer_wise_params(
            model, 
            base_lr=1e-5,       # Lion 学习率：AdamW 的 1/3
            lr_decay=0.85,
            classifier_lr=1.8e-4  # 分类器学习率：降低以稳定 CBAM + CBP 训练
        )
        optimiser = Lion(param_groups, weight_decay=0.05
                         , betas=(0.9, 0.99))
        optimizer_name = "Lion"
    
    print(f"\n优化器: {optimizer_name}")
    if use_lion:
        print(f"  - Block 6 学习率: ~{1e-5 * (0.85 ** 5):.2e}")
        print(f"  - Block 11 学习率: {1e-5:.2e}")
        print(f"  - 分类器学习率: {1.8e-4:.2e} (降低以稳定训练)")
    
    print(f"  - 学习率梯度: 浅→深 递增 (0.85^n)")
    print(f"  - 参数组数: {len(param_groups)}")
    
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
        
        # 恢复 EMA 状态
        if 'ema_shadow' in checkpoint:
            ema.shadow = checkpoint['ema_shadow']
            print("✓ EMA 状态已恢复")
        
        print(f"从 epoch {start_epoch + 1} 继续训练")
    
    # 使用带热重启的余弦退火调度器
    T_0 = 30  # 初始周期为30个epoch（第一次重启在Epoch 31）
    scheduler = CosineAnnealingWarmRestarts(
        optimiser, 
        T_0=T_0,       # 初始周期为30个epoch
        T_mult=2,      # 每次重启周期翻倍
        eta_min=1e-6   # 最小学习率
    )
    
    print(f"\n学习率调度策略:")
    print(f"  - 类型: Cosine Annealing Warm Restarts")
    print(f"  - T_0: {T_0} epochs")
    print(f"  - 第一次重启: Epoch {T_0 + 1}")
    print(f"  - 重启后分类头学习率: 1.8e-4 → 1.0e-4")
    print(f"  - T_mult: 2 (下次重启周期: {T_0 * 2} epochs)")
    
    # 如果是从检查点恢复，加载调度器状态
    if os.path.exists(CHECKPOINT_PATH):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # 如果从 Epoch > 30 恢复，学习率应该已经降低了
        if start_epoch >= T_0:
            print(f"\n从 Epoch {start_epoch + 1} 恢复训练（已过第一次热重启）")
            print(f"将分类头学习率设置为: 1.0e-4")
            for i, param_group in enumerate(optimiser.param_groups):
                if 'mval_classifier' in param_group['name'] or \
                   'attention_cropper' in param_group['name'] or \
                   'fpn_classifier' in param_group['name']:
                    param_group['lr'] = 1e-4
                    # 同时修改 scheduler 的 base_lrs
                    scheduler.base_lrs[i] = 1e-4

    # 4. 开始训练
    print("\n" + "="*60)
    print(f"开始训练 DINOv3-AFM ({model_name} + {optimizer_name})")
    print(f"架构: 自适应融合模型 (Adaptive Fusion Model)")
    print(f"核心创新: 可学习权重的三分支 Logits 自适应融合")
    print("="*60)
    
    # 打印初始自适应权重
    if hasattr(model, 'mval_classifier') and hasattr(model.mval_classifier, 'adaptive_weights'):
        with torch.no_grad():
            init_weights = F.softmax(model.mval_classifier.adaptive_weights, dim=0)
            print(f"初始自适应权重: 全局={init_weights[0].item():.3f}, "
                  f"局部1={init_weights[1].item():.3f}, 局部2={init_weights[2].item():.3f}")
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
        num_epochs=150,
        start_epoch=start_epoch,
        best_val_acc=best_val_acc,
        results=results,
        augment_prob=0.3,      # 30% 概率应用增强
        mixup_alpha=0.4,       # Mixup alpha=0.4
        cutmix_alpha=0.4,      # CutMix alpha=0.4
        use_tta=True,          # 启用 TTA
        tta_augmenter=tta_augmenter,
        use_ema=True,          # 启用 EMA
        ema=ema,
        first_restart_epoch=T_0,       # 第一次热重启在 Epoch 31 (索引30)
        reduced_classifier_lr=1e-4     # 重启后分类头学习率降到 1e-4
    )
    end_time = timer()
    print(f"\n总训练时间: {end_time - start_time:.3f} 秒")
    print(f"最佳验证准确率: {best_val_acc/100:.4f}")