# -*- coding: utf-8 -*-
"""
继续训练脚本 - 从 checkpoint 恢复并延长训练

分析: 验证损失在 epoch 48 仍有下降趋势 (2.4754)，模型未完全收敛
策略: 保持原有配置，新开一个余弦周期继续训练
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import timm
from lion_pytorch import Lion
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm.auto import tqdm
from timeit import default_timer as timer
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset, random_split

from model import MaxViTWithFPN, EMA, TestTimeAugmentation
from utils import train_step, val_step, save_checkpoint, accuracy_fn
from dataset_loader import CSVImageDataset

# =============================================================================
# 配置
# =============================================================================

train_csv_path = "../../train_labels.csv"
train_img_dir = "../../train"
IMG_SIZE = 336
BATCH_SIZE = 24
NUM_WORKERS = 4

# 继续训练配置 - 直接使用当前学习率继续
CONTINUE_EPOCHS = 30        # 额外训练轮数
# 学习率从 checkpoint 恢复，保持当前水平

CHECKPOINT_PATH = "../model/checkpoint_336.pth"  # 原 checkpoint
NEW_BEST_PATH = "../model/F1.0.1_continued_best.pth"
NEW_CHECKPOINT_PATH = "../model/checkpoint_continued.pth"

# 与原训练相同的数据增强
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.15)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# =============================================================================
# 数据加载
# =============================================================================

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


def create_dataloaders():
    full_dataset = CSVImageDataset(csv_file=train_csv_path, img_dir=train_img_dir, transform=None)
    
    torch.manual_seed(42)  # 保持与原训练相同的划分
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_subset, val_subset = random_split(full_dataset, [train_size, val_size])
    
    train_dataset = SubsetWrapper(train_subset, transform=train_transform)
    val_dataset = SubsetWrapper(val_subset, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    return train_loader, val_loader, full_dataset.num_classes


def create_model(num_classes):
    """创建模型"""
    base_model = timm.create_model(
        'timm/vit_base_patch16_dinov3.lvd1689m',
        pretrained=False,
        features_only=True,
        img_size=IMG_SIZE
    )
    
    model = MaxViTWithFPN(
        base_model,
        num_classes=num_classes,
        fusion_dim=768,
        use_timm=True,
        stage_dims=[768, 768, 768],
        use_mval=True,
        num_parts=2,
        img_size=IMG_SIZE
    )
    return model


def get_layer_lr_groups(model, base_lr, lr_decay, classifier_lr):
    """分层学习率 - 与原训练相同"""
    param_groups = []
    
    # Backbone 分层衰减
    if hasattr(model, 'backbone'):
        backbone = model.backbone
        if hasattr(backbone, 'model'):
            backbone = backbone.model
        
        # 按深度分组
        depth_groups = {}
        for name, param in backbone.named_parameters():
            if 'patch_embed' in name:
                depth = 0
            elif 'blocks.' in name:
                block_num = int(name.split('blocks.')[1].split('.')[0])
                depth = block_num // 2 + 1
            else:
                depth = 7
            
            if depth not in depth_groups:
                depth_groups[depth] = []
            depth_groups[depth].append(param)
        
        for depth in sorted(depth_groups.keys()):
            lr = base_lr * (lr_decay ** (6 - min(depth, 6)))
            param_groups.append({'params': depth_groups[depth], 'lr': lr})
    
    # 分类头
    classifier_params = []
    for name, param in model.named_parameters():
        if 'backbone' not in name:
            classifier_params.append(param)
    
    if classifier_params:
        param_groups.append({'params': classifier_params, 'lr': classifier_lr})
    
    return param_groups


def finetune():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 设备: {device}")
    
    # 加载数据
    print("\n[1] 加载数据...")
    train_loader, val_loader, num_classes = create_dataloaders()
    print(f"    类别数: {num_classes}")
    
    # 创建模型
    print("\n[2] 加载 checkpoint...")
    model = create_model(num_classes)
    
    # 加载原 checkpoint
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"    [ERROR] 找不到: {CHECKPOINT_PATH}")
        return
    
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    prev_epoch = ckpt['epoch']
    best_val_acc = ckpt['best_val_acc']
    print(f"    已加载 epoch {prev_epoch} 的权重 (best_acc={best_val_acc*100:.2f}%)")
    
    model = model.to(device)
    
    # EMA - 恢复状态
    ema = EMA(model, decay=0.9995)
    if 'ema_shadow' in ckpt:
        ema.shadow = ckpt['ema_shadow']
        print("    EMA 状态已恢复")
    
    # TTA
    tta = TestTimeAugmentation(
        use_hflip=True,
        use_vflip=False,
        use_rotate=False
    )
    
    # 优化器 - 使用 Lion（与原训练一致）
    param_groups = get_layer_lr_groups(model, base_lr=1e-5, lr_decay=0.85, classifier_lr=1.8e-4)
    optimizer = Lion(param_groups, weight_decay=0.05, betas=(0.9, 0.99))
    
    # 不恢复优化器状态（参数分组可能不同）
    # 使用新的低学习率继续训练
    print("    使用新优化器（低学习率）")
    
    # 使用恒定学习率，不再衰减（已经很低了）
    scheduler = None  # 不使用调度器
    
    # 损失函数
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    # 训练状态
    start_epoch = 0
    
    # 检查是否有继续训练的 checkpoint
    if os.path.exists(NEW_CHECKPOINT_PATH):
        new_ckpt = torch.load(NEW_CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(new_ckpt['model'])
        optimizer.load_state_dict(new_ckpt['optimizer'])
        start_epoch = new_ckpt['epoch']
        best_val_acc = new_ckpt['best_val_acc']
        if 'ema_shadow' in new_ckpt:
            ema.shadow = new_ckpt['ema_shadow']
        print(f"    从继续训练 epoch {start_epoch + 1} 恢复")
    
    # 打印当前学习率
    current_lrs = [pg['lr'] for pg in optimizer.param_groups]
    print("\n" + "=" * 60)
    print(f" 继续训练 (从 best_acc={best_val_acc*100:.2f}% 开始)")
    print(f" 额外训练: {CONTINUE_EPOCHS} epochs")
    print(f" 当前学习率: {current_lrs[-1]:.2e} (classifier)")
    print(f" 策略: 保持当前学习率不变")
    print("=" * 60 + "\n")
    
    start_time = timer()
    
    for epoch in range(start_epoch, CONTINUE_EPOCHS):
        # 训练
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONTINUE_EPOCHS}")
        for X, y in pbar:
            X, y = X.to(device), y.to(device)
            
            optimizer.zero_grad()
            outputs = model(X)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            
            loss = criterion(logits, y)
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            ema.update(model)
            
            train_loss += loss.item() * X.size(0)
            train_correct += (logits.argmax(dim=1) == y).sum().item()
            train_total += X.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 
                             'acc': f'{train_correct/train_total:.4f}'})
        
        train_loss /= train_total
        train_acc = train_correct / train_total
        
        # 验证 (使用 EMA)
        ema.apply_shadow(model)
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        
        with torch.no_grad():
            for X, y in tqdm(val_loader, desc="验证中"):
                X, y = X.to(device), y.to(device)
                
                # TTA
                logits = tta(model, X)
                
                loss = criterion(logits, y)
                val_loss += loss.item() * X.size(0)
                val_correct += (logits.argmax(dim=1) == y).sum().item()
                val_total += X.size(0)
        
        val_loss /= val_total
        val_acc = val_correct / val_total
        
        ema.restore(model)
        
        # 不更新学习率，保持恒定
        
        print(f"\nEpoch {epoch+1}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}")
        print(f"           val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ema.apply_shadow(model)
            torch.save(model.state_dict(), NEW_BEST_PATH)
            ema.restore(model)
            print(f"    [NEW BEST] {val_acc*100:.2f}% -> {NEW_BEST_PATH}")
        
        # 保存 checkpoint
        torch.save({
            'epoch': epoch + 1,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'best_val_acc': best_val_acc,
            'ema_shadow': ema.shadow
        }, NEW_CHECKPOINT_PATH)
    
    end_time = timer()
    print("\n" + "=" * 60)
    print(f" 继续训练完成!")
    print(f" 最佳验证准确率: {best_val_acc*100:.2f}%")
    print(f" 用时: {(end_time-start_time)/60:.1f} 分钟")
    print("=" * 60)


if __name__ == '__main__':
    finetune()
