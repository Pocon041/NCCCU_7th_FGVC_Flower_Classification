"""
TransFG 训练脚本
基于 DINOv2 backbone 的细粒度分类
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import timm
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from lion_pytorch import Lion
from tqdm.auto import tqdm
from timeit import default_timer as timer
from typing import Callable, Dict, List
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset, random_split

from model import TransFG, EMA, TestTimeAugmentation
from utils import (
    TransFGLoss, transfg_train_step, transfg_val_step, 
    accuracy_fn, save_checkpoint
)
from dataset_loader import CSVImageDataset

# ==================== 配置 ====================
train_csv_path = "../../dataset2/train_labels.csv"
train_img_dir = "../../dataset2/train"

# TransFG 超参数
NUM_CLASSES = 152
EMBED_DIM = 768        # DINOv2-Base 的维度
NUM_PARTS = 4          # Part tokens 数量
TOPK_PATCHES = 16      # 每个 part 选择的 top-k patches
NUM_FUSION_LAYERS = 3  # 多层融合的层数
USE_CONTRASTIVE = True # 是否使用对比学习
IMG_SIZE = 448

# 训练超参数
BATCH_SIZE = 12        # TransFG 448 显存占用较大
NUM_EPOCHS = 150
NUM_WORKERS = 4
BASE_LR = 2e-5          # 提高基础学习率
CLASSIFIER_LR = 5e-4    # 提高分类头学习率
WEIGHT_DECAY = 0.05

# $env:HF_ENDPOINT = "https://hf-mirror.com"
# HF_ENDPOINT=https://hf-mirror.com python train.py

# ==================== 数据增强 ====================
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(20),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)),
])

val_test_transform = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.15)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==================== 数据集 ====================
full_dataset = CSVImageDataset(csv_file=train_csv_path, img_dir=train_img_dir, transform=None)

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

train_dataset = SubsetWrapper(train_subset, transform=train_transform)
val_dataset = SubsetWrapper(val_subset, transform=val_test_transform)

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

# ==================== 路径配置 ====================
CHECKPOINT_PATH = "../model/checkpoint_transfg.pth"
BEST_MODEL_PATH = "../model/best_transfg.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"


def get_transfg_param_groups(model, base_lr=1e-5, lr_decay=0.85, classifier_lr=2e-4):
    """
    为 TransFG 模型配置层级学习率
    
    - Backbone 使用较小的学习率
    - 分类头和 PSM 使用较大的学习率
    """
    param_groups = []
    added_params = set()
    num_blocks = 12  # DINOv2-Base 有 12 个 blocks
    
    # 1. Backbone 各层 (layer-wise lr decay)
    for block_id in range(6, num_blocks):  # 只训练后 6 层
        block_params = []
        for name, param in model.backbone.named_parameters():
            if f'blocks.{block_id}.' in name and param.requires_grad:
                if id(param) not in added_params:
                    block_params.append(param)
                    added_params.add(id(param))
        
        if block_params:
            layer_lr = base_lr * (lr_decay ** (num_blocks - 1 - block_id))
            param_groups.append({
                'params': block_params,
                'lr': layer_lr,
                'name': f'backbone_block_{block_id}'
            })
    
    # 2. Backbone 其他参数 (norm 等)
    backbone_other = []
    for name, param in model.backbone.named_parameters():
        if param.requires_grad and id(param) not in added_params:
            backbone_other.append(param)
            added_params.add(id(param))
    
    if backbone_other:
        param_groups.append({
            'params': backbone_other,
            'lr': base_lr,
            'name': 'backbone_other'
        })
    
    # 3. Part Selection Module
    psm_params = list(model.psm.parameters())
    if psm_params:
        param_groups.append({
            'params': psm_params,
            'lr': classifier_lr,
            'name': 'psm'
        })
    
    # 4. Feature Fusion
    fusion_params = list(model.feature_fusion.parameters())
    if fusion_params:
        param_groups.append({
            'params': fusion_params,
            'lr': classifier_lr,
            'name': 'feature_fusion'
        })
    
    # 5. Classifier
    classifier_params = list(model.classifier.parameters())
    if classifier_params:
        param_groups.append({
            'params': classifier_params,
            'lr': classifier_lr,
            'name': 'classifier'
        })
    
    # 6. CLS Enhance
    cls_enhance_params = list(model.cls_enhance.parameters())
    if cls_enhance_params:
        param_groups.append({
            'params': cls_enhance_params,
            'lr': classifier_lr,
            'name': 'cls_enhance'
        })
    
    # 7. Contrastive Head (如果存在)
    if hasattr(model, 'contrastive_head'):
        contrast_params = list(model.contrastive_head.parameters())
        if contrast_params:
            param_groups.append({
                'params': contrast_params,
                'lr': classifier_lr,
                'name': 'contrastive_head'
            })
    
    return param_groups


def train_transfg(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: TransFGLoss,
    optimiser: torch.optim.Optimizer,
    scheduler,
    num_epochs: int,
    start_epoch: int = 0,
    best_val_acc: float = 0.0,
    use_tta: bool = True,
    tta_augmenter=None,
    use_ema: bool = True,
    ema=None,
    mixup_alpha: float = 0.4,
    cutmix_alpha: float = 0.4,
    augment_prob: float = 0.3
):
    """TransFG 主训练循环"""
    
    results = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    
    for epoch in range(start_epoch, num_epochs):
        print(f'\nEpoch {epoch + 1}/{num_epochs}')
        print('-' * 50)
        
        # 训练
        train_loss, train_acc, loss_dict = transfg_train_step(
            model=model,
            train_dataloader=train_loader,
            criterion=criterion,
            acc_fn=accuracy_fn,
            optimiser=optimiser,
            ema=ema,
            device=device,
            mixup_alpha=mixup_alpha,
            cutmix_alpha=cutmix_alpha,
            augment_prob=augment_prob
        )
        
        # 验证
        val_loss, val_acc = transfg_val_step(
            model=model,
            val_dataloader=val_loader,
            criterion=criterion,
            acc_fn=accuracy_fn,
            device=device,
            use_tta=use_tta,
            tta_augmenter=tta_augmenter,
            use_ema=use_ema,
            ema=ema
        )
        
        # 打印结果
        print(f'训练 - 损失: {train_loss:.4f}, 准确率: {train_acc:.2f}%')
        print(f'  分项损失: final={loss_dict["final"]:.4f}, parts={loss_dict["parts"]:.4f}, '
              f'contrast={loss_dict["contrastive"]:.4f}, diversity={loss_dict["diversity"]:.4f}')
        
        tta_ema_str = ""
        if use_tta:
            tta_ema_str += " + TTA"
        if use_ema:
            tta_ema_str += " + EMA"
        print(f'验证{tta_ema_str} - 损失: {val_loss:.4f}, 准确率: {val_acc:.2f}%')
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            if use_ema and ema is not None:
                ema.apply_shadow(model)
                torch.save(model.state_dict(), BEST_MODEL_PATH)
                ema.restore(model)
                print(f'* 保存最佳模型 (EMA)，准确率: {val_acc:.2f}%')
            else:
                torch.save(model.state_dict(), BEST_MODEL_PATH)
                print(f'* 保存最佳模型，准确率: {val_acc:.2f}%')
        
        # 更新学习率
        scheduler.step()
        current_lrs = [f"{g['lr']:.2e}" for g in optimiser.param_groups]
        print(f'学习率: {", ".join(current_lrs[:3])}...')
        
        # 记录结果
        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["val_loss"].append(val_loss)
        results["val_acc"].append(val_acc)
        
        # 保存检查点
        save_checkpoint(
            epoch + 1, model, optimiser, scheduler, 
            best_val_acc, results, ema, CHECKPOINT_PATH
        )
    
    return results, best_val_acc


if __name__ == '__main__':
    print("=" * 60)
    print("TransFG: Transformer for Fine-Grained Classification")
    print("=" * 60)
    
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    
    # ==================== 加载 Backbone ====================
    print("\n[1/5] 加载 DINOv3-Base backbone...")
    try:
        backbone = timm.create_model(
            'vit_base_patch16_dinov2.lvd142m',
            pretrained=True,
            features_only=True,
            img_size=IMG_SIZE  # 指定输入大小
        )
        print(f"* DINOv2-Base 加载成功 ({IMG_SIZE}x{IMG_SIZE})")
    except Exception as e:
        print(f"DINOv2 加载失败: {e}, 尝试 DINOv3...")
        try:
            backbone = timm.create_model(
                'vit_base_patch16_dinov3.lvd1689m',
                pretrained=True,
                features_only=True,
                img_size=IMG_SIZE
            )
            print(f"* DINOv3-Base 加载成功 ({IMG_SIZE}x{IMG_SIZE})")
        except Exception as e2:
            print(f"DINOv3 也加载失败: {e2}")
            backbone = timm.create_model(
                'vit_base_patch16_clip_224.openai',
                pretrained=True,
                features_only=True
            )
            print("* CLIP ViT-Base 加载成功")
    
    # ==================== 创建 TransFG 模型 ====================
    print("\n[2/5] 创建 TransFG 模型...")
    num_classes = len(full_dataset.classes)
    print(f"* 类别数: {num_classes}")
    
    model = TransFG(
        backbone=backbone,
        num_classes=num_classes,
        embed_dim=EMBED_DIM,
        num_parts=NUM_PARTS,
        topk_patches=TOPK_PATCHES,
        num_fusion_layers=NUM_FUSION_LAYERS,
        use_contrastive=USE_CONTRASTIVE,
        contrastive_dim=256,
        dropout=0.2
    )
    
    # ==================== 冻结 Backbone 前几层 ====================
    print("\n[3/5] 配置参数冻结策略...")
    frozen_count = 0
    trainable_count = 0
    
    for name, param in model.backbone.named_parameters():
        # 只解冻最后 6 层 (blocks 6-11)
        if any(x in name for x in ['blocks.6.', 'blocks.7.', 'blocks.8.',
                                    'blocks.9.', 'blocks.10.', 'blocks.11.', 'norm']):
            param.requires_grad = True
            trainable_count += param.numel()
        else:
            param.requires_grad = False
            frozen_count += param.numel()
    
    print(f"* Backbone 冻结参数: {frozen_count:,}")
    print(f"* Backbone 可训练参数: {trainable_count:,}")
    
    # TransFG 组件全部可训练
    transfg_params = sum(p.numel() for p in model.psm.parameters())
    transfg_params += sum(p.numel() for p in model.classifier.parameters())
    transfg_params += sum(p.numel() for p in model.feature_fusion.parameters())
    transfg_params += sum(p.numel() for p in model.cls_enhance.parameters())
    if hasattr(model, 'contrastive_head'):
        transfg_params += sum(p.numel() for p in model.contrastive_head.parameters())
    print(f"* TransFG 组件参数: {transfg_params:,}")
    
    model = model.to(device)
    print(f"* 设备: {device}")
    
    # ==================== 优化器和调度器 ====================
    print("\n[4/5] 配置优化器和调度器...")
    
    param_groups = get_transfg_param_groups(
        model,
        base_lr=BASE_LR,
        lr_decay=0.85,
        classifier_lr=CLASSIFIER_LR
    )
    
    optimiser = Lion(param_groups, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.99))
    print(f"* 优化器: Lion (weight_decay={WEIGHT_DECAY})")
    
    scheduler = CosineAnnealingWarmRestarts(
        optimiser,
        T_0=30,
        T_mult=2,
        eta_min=1e-7
    )
    print("* 调度器: CosineAnnealingWarmRestarts (T_0=30, T_mult=2)")
    
    # 损失函数 - 稳定的对比学习配置 (temperature=0.5)
    criterion = TransFGLoss(
        num_classes=num_classes,
        label_smoothing=0.1,
        lambda_cls=1.0,
        lambda_parts=0.3,          # Part 分支权重
        lambda_contrastive=0.05,   # 对比学习权重 (稳定后的设置)
        lambda_diversity=0.05      # 多样性损失
    )
    print("* 损失函数: TransFGLoss (CE + SupCon, temp=0.5)")
    
    # EMA
    ema = EMA(model, decay=0.9995)
    print("* EMA: decay=0.9995")
    
    # TTA
    tta_augmenter = TestTimeAugmentation(
        use_hflip=True,
        use_vflip=True,
        use_rotate=False
    )
    print("* TTA: HFlip + VFlip")
    
    # ==================== 加载检查点 ====================
    start_epoch = 0
    best_val_acc = 0.0
    
    if os.path.exists(CHECKPOINT_PATH):
        print(f"\n加载检查点: {CHECKPOINT_PATH}")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimiser.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch']
        best_val_acc = checkpoint['best_val_acc']
        if 'ema_shadow' in checkpoint:
            ema.shadow = checkpoint['ema_shadow']
        print(f"* 从 Epoch {start_epoch + 1} 继续训练")
        print(f"* 当前最佳准确率: {best_val_acc:.2f}%")
    
    # ==================== 开始训练 ====================
    print("\n[5/5] 开始训练...")
    print("=" * 60)
    print(f"配置: {NUM_PARTS} Parts, Top-{TOPK_PATCHES} Patches, {NUM_FUSION_LAYERS} Fusion Layers")
    print(f"Batch Size: {BATCH_SIZE}, Epochs: {NUM_EPOCHS}")
    print("=" * 60)
    
    start_time = timer()
    
    results, best_val_acc = train_transfg(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimiser=optimiser,
        scheduler=scheduler,
        num_epochs=NUM_EPOCHS,
        start_epoch=start_epoch,
        best_val_acc=best_val_acc,
        use_tta=True,
        tta_augmenter=tta_augmenter,
        use_ema=True,
        ema=ema,
        mixup_alpha=0.4,
        cutmix_alpha=0.4,
        augment_prob=0.3
    )
    
    end_time = timer()
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"总时间: {(end_time - start_time) / 3600:.2f} 小时")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")
    print("=" * 60)