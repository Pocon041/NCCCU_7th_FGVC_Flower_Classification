'''
Swin Transformer Base V6.5 - 384分辨率单模型极限版
目标：冲击97%+ 单模型极限性能
核心改进：
1. Swin-Base (88M参数，比Swin-Small大75%)
2. 384×384输入分辨率（提升细节识别能力）
3. 所有V6.4优化（GeM + 4-Stage FPN + CBAM）
4. 针对大模型的训练策略优化
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from torchvision.models import swin_v2_b, Swin_V2_B_Weights
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Dataset, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.nn import CrossEntropyLoss
from tqdm.auto import tqdm
from timeit import default_timer as timer
from typing import Callable, Dict, List
from torch.utils.tensorboard import SummaryWriter

# 从train6_4导入所有必要的组件
from train6_4 import (
    TestTimeAugmentation, EMA, DropPath, GeM, 
    ChannelAttention, SpatialAttention, CBAM, SEBlock,
    ResidualBlockWithSE, FeaturePyramidClassifier, SwinWithFPN,
    rand_bbox, accuracy_fn, train_step, val_step, 
    save_checkpoint, train_model
)

CHECKPOINT_PATH = "checkpoint6_5_swin_base_384.pth"
BEST_MODEL_PATH = "flower_model_v6_5_swin_base_384.pth"
TENSORBOARD_LOG_DIR = "runs/swin_v6_5_base_384"

device = "cuda" if torch.cuda.is_available() else "cpu"


# ==================== 384分辨率数据处理 ====================
def create_dataloaders_384(data_path="./dataset", batch_size=16):
    """
    创建384×384分辨率的数据加载器
    batch_size降低到16（显存限制）
    """
    # 训练集增强（384分辨率）
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(384, scale=(0.8, 1.0)),  # 384×384
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.TrivialAugmentWide(num_magnitude_bins=6),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3)),
    ])
    
    # 验证/测试集（384分辨率）
    val_test_transform = transforms.Compose([
        transforms.Resize(432),  # 稍大于384
        transforms.CenterCrop(384),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 加载数据集
    full_dataset = ImageFolder(root=data_path)
    
    # 划分训练/验证集（固定种子保持一致）
    torch.manual_seed(42)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_subset, val_subset = random_split(full_dataset, [train_size, val_size])
    
    # 应用transforms
    class SubsetWrapper(Dataset):
        def __init__(self, subset, transform=None):
            self.subset = subset
            self.transform = transform
        
        def __getitem__(self, idx):
            img, label = self.subset[idx]
            if self.transform:
                img = self.transform(img)
            return img, label
        
        def __len__(self):
            return len(self.subset)
    
    train_dataset = SubsetWrapper(train_subset, train_transform)
    val_dataset = SubsetWrapper(val_subset, val_test_transform)
    
    # 创建DataLoader（batch_size降低）
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"\n✓ 384×384数据加载器创建完成")
    print(f"  训练集: {len(train_dataset)} 样本")
    print(f"  验证集: {len(val_dataset)} 样本")
    print(f"  Batch Size: {batch_size}")
    
    return train_loader, val_loader, full_dataset


if __name__ == '__main__':
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    print(f"\n{'='*60}")
    print(f"🚀 单模型极限挑战：Swin-Base + 384分辨率")
    print(f"{'='*60}\n")

    # 1. 创建384×384数据加载器
    # ⚠️ batch_size根据显存调整：12GB→16, 16GB→24, 24GB→32
    train_loader, val_loader, full_dataset = create_dataloaders_384(
        data_path="./dataset",
        batch_size=16  # 384分辨率显存占用大，降低batch_size
    )

    # 2. 使用Swin-Base（更大更强的模型）
    print("加载Swin-Base预训练权重...")
    base_model = swin_v2_b(weights=Swin_V2_B_Weights.DEFAULT)
    num_classes = len(full_dataset.classes)
    
    # FPN融合维度提升到768（匹配Swin-Base的最高维度）
    print("创建增强FPN模型...")
    model = SwinWithFPN(base_model, num_classes, fusion_dim=768, use_cbam=True)
    
    # 全模型微调
    for param in model.parameters():
        param.requires_grad = True
    
    model = model.to(device)
    
    # 3. TTA增强器
    tta_augmenter = TestTimeAugmentation(
        use_hflip=True,
        use_vflip=True,
        use_rotate=True  # 全开
    )
    
    # 4. EMA（大模型用稍高的decay）
    ema = EMA(model, decay=0.9997)
    
    # 打印模型信息
    print(f"\n{'='*60}")
    print(f"模型配置")
    print(f"{'='*60}")
    print(f"架构: Swin Transformer V2 Base + 增强FPN (V6.5)")
    print(f"输入分辨率: 384×384 (标准224的3倍像素)")
    print(f"可训练参数: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"FPN融合维度: 768")
    print(f"总特征维度: 768 × 4 = 3072")
    print(f"CBAM注意力: ✓ (4个stage)")
    print(f"GeM池化: ✓ (可学习p参数)")
    print(f"\n🎯 预期性能提升:")
    print(f"  Swin-Small→Base: +0.4~0.6%")
    print(f"  224→384分辨率: +0.3~0.5%")
    print(f"  总预期: 96.5~97.3%")
    
    # 5. TensorBoard
    writer = SummaryWriter(log_dir=TENSORBOARD_LOG_DIR)
    print(f"\n📊 TensorBoard日志: {TENSORBOARD_LOG_DIR}")

    # 6. 损失函数、优化器
    criterion = CrossEntropyLoss(label_smoothing=0.1)
    
    # Swin-Base分层学习率（比Swin-Small更保守）
    print(f"\n{'='*60}")
    print(f"优化器配置")
    print(f"{'='*60}")
    optimiser = AdamW([
        {'params': model.features[0].parameters(), 'lr': 3e-6},   # 极小学习率
        {'params': model.features[1].parameters(), 'lr': 5e-6},
        {'params': model.features[2].parameters(), 'lr': 1e-5},
        {'params': model.features[3].parameters(), 'lr': 3e-5},
        {'params': model.features[4].parameters(), 'lr': 5e-5},
        {'params': model.features[5].parameters(), 'lr': 8e-5},
        {'params': model.features[6].parameters(), 'lr': 1e-4},
        {'params': model.features[7].parameters(), 'lr': 1.5e-4},
        {'params': model.fpn_classifier.parameters(), 'lr': 8e-4}
    ], weight_decay=1.5e-2)  # 更强的L2正则化
    
    print(f"学习率范围: 3e-6 ~ 8e-4 (10层分层)")
    print(f"权重衰减: 1.5e-2 (防止大模型过拟合)")
    
    # 7. 加载检查点
    start_epoch = 0
    best_val_acc = 0.0
    results = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    
    if os.path.exists(CHECKPOINT_PATH):
        print(f"\n加载检查点: {CHECKPOINT_PATH}")
        checkpoint = torch.load(CHECKPOINT_PATH)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimiser.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_val_acc = checkpoint['best_val_acc']
        results = checkpoint['results']
        if 'ema_shadow' in checkpoint:
            ema.shadow = checkpoint['ema_shadow']
        print(f"✓ 从epoch {start_epoch + 1}继续训练，最佳准确率: {best_val_acc/100:.4f}")
    
    # 8. 学习率调度
    warmup_scheduler = LinearLR(optimiser, start_factor=0.1, total_iters=5)
    cosine_scheduler = CosineAnnealingLR(optimiser, T_max=95, eta_min=5e-7)
    scheduler = SequentialLR(optimiser, [warmup_scheduler, cosine_scheduler], milestones=[5])
    
    if os.path.exists(CHECKPOINT_PATH):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    # 9. 记录超参数
    hparams = {
        'model': 'Swin-Base',
        'resolution': 384,
        'num_epochs': 100,
        'augment_prob': 0.35,  # 大模型降低增强避免过拟合
        'mixup_alpha': 0.45,
        'cutmix_alpha': 0.45,
        'fusion_dim': 768,
        'label_smoothing': 0.1,
        'weight_decay': 1.5e-2,
        'ema_decay': 0.9997,
        'use_tta': True,
        'use_ema': True,
        'use_cbam': True,
        'batch_size': train_loader.batch_size,
        'two_stage': True,
        'stage2_epoch': 70,
    }
    writer.add_text('Hyperparameters', 
                    '\n'.join([f'{k}: {v}' for k, v in hparams.items()]), 0)
    
    # 10. 开始训练
    print("\n" + "="*60)
    print("开始训练 Swin-Base 384×384")
    print("🎯 目标：单模型极限 97%+")
    print("⏱️  预计训练时间：约50-60小时（100 epochs）")
    print("="*60 + "\n")
    
    start_time = timer()
    try:
        results = train_model(
            model=model,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            criterion=criterion,
            acc_fn=accuracy_fn,
            optimiser=optimiser,
            scheduler=scheduler,
            num_epochs=100,
            start_epoch=start_epoch,
            best_val_acc=best_val_acc,
            results=results,
            augment_prob=0.35,     # 略降低避免大模型过拟合
            mixup_alpha=0.45,
            cutmix_alpha=0.45,
            use_tta=True,
            tta_augmenter=tta_augmenter,
            use_ema=True,
            ema=ema,
            writer=writer,
            two_stage=True,
            stage2_epoch=70  # 后30轮精细调优
        )
    finally:
        writer.close()
        print("\n✓ TensorBoard writer已关闭")
    
    end_time = timer()
    hours = (end_time - start_time) / 3600
    print(f"\n{'='*60}")
    print(f"训练完成！")
    print(f"{'='*60}")
    print(f"总训练时间: {hours:.1f} 小时")
    print(f"最佳验证准确率: {best_val_acc/100:.4f}")
    print(f"最佳模型保存: {BEST_MODEL_PATH}")
    print(f"\n📊 查看训练曲线:")
    print(f"   tensorboard --logdir={TENSORBOARD_LOG_DIR}")
    print(f"\n🎉 提交这个模型文件到比赛: {BEST_MODEL_PATH}")
