import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import copy
import timm
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts, LinearLR, SequentialLR
from lion_pytorch import Lion
from torch.nn import CrossEntropyLoss

class FocalLoss(nn.Module):
    """Focal Loss - 聚焦难分类样本"""
    def __init__(self, gamma=2.0, alpha=None, label_smoothing=0.1):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.label_smoothing = label_smoothing
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', 
                                   label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce_loss)  # 预测正确的概率
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()

class CombinedLoss(nn.Module):
    """组合损失: CrossEntropy + Focal Loss"""
    def __init__(self, gamma=2.0, label_smoothing=0.1, focal_weight=0.5):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.focal_weight = focal_weight  # Focal Loss 权重
        self.ce_weight = 1.0 - focal_weight  # CE Loss 权重
        
    def forward(self, inputs, targets):
        # CrossEntropy Loss
        ce_loss = F.cross_entropy(inputs, targets, reduction='mean', 
                                   label_smoothing=self.label_smoothing)
        
        # Focal Loss
        ce_per_sample = F.cross_entropy(inputs, targets, reduction='none', 
                                         label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce_per_sample)
        focal_loss = ((1 - pt) ** self.gamma) * ce_per_sample
        focal_loss = focal_loss.mean()
        
        # 组合
        return self.ce_weight * ce_loss + self.focal_weight * focal_loss

from tqdm.auto import tqdm
from timeit import default_timer as timer
from typing import Callable, Dict, List
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset, random_split

from model import MaxViTWithFPN, EMA, TestTimeAugmentation
from utils import train_step, val_step, save_checkpoint, accuracy_fn, rand_bbox
from dataset_loader import CSVImageDataset

train_csv_path = "../../train_labels.csv"
train_img_dir = "../../train"

# $env:HF_ENDPOINT = "https://hf-mirror.com"
# HF_ENDPOINT=https://hf-mirror.com python train.py

# 336x336 折中尺寸 (介于224和448之间，兼顾速度和精度)
IMG_SIZE = 336

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_test_transform = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.15)),  # 386
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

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

BATCH_SIZE = 24  # 336 尺寸可用更大 batch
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

CHECKPOINT_PATH = "../model/checkpoint_336.pth"
BEST_MODEL_PATH = "../model/best_336.pth"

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
        
        if epoch == 80:
            if hasattr(model, 'mval_classifier') and hasattr(model.mval_classifier, 'tau'):
                model.mval_classifier.tau.requires_grad = True
        
        if epoch == first_restart_epoch and not lr_reduced:
            
            for i, param_group in enumerate(optimiser.param_groups):
                if 'mval_classifier' in param_group['name'] or \
                   'attention_cropper' in param_group['name'] or \
                   'fpn_classifier' in param_group['name']:

                    param_group['lr'] = reduced_classifier_lr

                    scheduler.base_lrs[i] = reduced_classifier_lr
            
            lr_reduced = True
        
        train_loss, train_acc = train_step(
            model, train_dataloader, criterion, acc_fn, optimiser, 
            augment_prob, mixup_alpha, cutmix_alpha, ema, device,
            lambda_sa=0.05,
            lambda_info_nce=0.05
        )
        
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
        

        if hasattr(model, 'mval_classifier') and hasattr(model.mval_classifier, 'adaptive_weights'):
            with torch.no_grad():
                weights = F.softmax(model.mval_classifier.adaptive_weights, dim=0)
                print(f"自适应权重: 全局={weights[0].item():.3f}, "
                      f"局部1={weights[1].item():.3f}, 局部2={weights[2].item():.3f}")
        

        if hasattr(model, 'mval_classifier') and epoch % 5 == 0:  # 每5个epoch打印一次
            model.eval()
            with torch.no_grad():
                try:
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
    num_blocks = 12 

    added_params = set()

    for block_id in range(6, num_blocks): 
        block_params = []
        for name, param in model.backbone.named_parameters():
            if f'blocks.{block_id}.' in name and param.requires_grad and id(param) not in added_params:
                block_params.append(param)
                added_params.add(id(param))
        
        if block_params:
            layer_lr = base_lr * (lr_decay ** (num_blocks - 1 - block_id))
            param_groups.append({
                'params': block_params,
                'lr': layer_lr,
                'name': f'block_{block_id}'
            })
    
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
    
    if hasattr(model, 'mval_classifier'):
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
        param_groups.append({
            'params': list(model.fpn_classifier.parameters()),
            'lr': classifier_lr,
            'name': 'fpn_classifier'
        })
    
    return param_groups

if __name__ == '__main__':
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    model_loaded = False
    model_name = "Unknown"

    try:
        print(f"[INFO] 正在下载 DINOv3-Base 预训练模型 ({IMG_SIZE}x{IMG_SIZE})...")
        base_model = timm.create_model(
            'timm/vit_base_patch16_dinov3.lvd1689m', 
            pretrained=True, 
            features_only=True,
            img_size=IMG_SIZE  # 336x336
        )
        print(f"[INFO] DINOv3-Base 模型加载成功 ({IMG_SIZE}x{IMG_SIZE} 输入)")
        model_name = "DINOv3-Base"
        model_loaded = True
    except Exception as e:
        print(f"DINOv3 加载失败: {e}")
    
    num_classes = len(full_dataset.classes)
    
    if 'DINOv3' in model_name:
        stage_dims = [768, 768, 768]
        print(f"特征维度: {stage_dims} (ViT 统一维度)")

    model = MaxViTWithFPN(
        base_model, 
        num_classes, 
        fusion_dim=768, 
        use_timm=True, 
        stage_dims=stage_dims,
        num_parts=2,  # 局部分支数量
        img_size=IMG_SIZE,  # 336x336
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
            print(f"\n温度参数 τ 初始化为 {model.mval_classifier.tau.item():.2f}")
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
    
    ema = EMA(model, decay=0.9995)

    # 组合损失: 50% CE + 50% Focal Loss
    criterion = CombinedLoss(gamma=2.0, label_smoothing=0.1, focal_weight=0.5)
    # criterion = FocalLoss(gamma=2.0, label_smoothing=0.1)  # 纯 Focal
    # criterion = CrossEntropyLoss(label_smoothing=0.1)  # 纯 CE
    
    LION_AVAILABLE = True
    use_lion = LION_AVAILABLE 
    
    if use_lion:
        param_groups = get_dinov3_layer_wise_params(
            model, 
            base_lr=1e-5, 
            lr_decay=0.85,
            classifier_lr=1.8e-4 
        )
        optimiser = Lion(param_groups, weight_decay=0.05
                         , betas=(0.9, 0.99))
        optimizer_name = "Lion"
    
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
    
    # 使用纯余弦退火调度器（无热重启，避免破坏已收敛状态）
    NUM_EPOCHS = 100  # 只训练50个epoch
    scheduler = CosineAnnealingLR(
        optimiser, 
        T_max=NUM_EPOCHS,  # 整个训练周期
        eta_min=1e-5       # 最小学习率（提高，保持学习能力）
    )

    
    if os.path.exists(CHECKPOINT_PATH):
        # 注意：由于切换了调度器类型，不加载旧的scheduler状态
        print(f"\n从 Epoch {start_epoch + 1} 恢复训练（使用新的纯余弦调度器）")

    # 4. 开始训练
    print("\n" + "="*60)
    print(f"开始训练 DINOv3-AFM ({model_name} + {optimizer_name})")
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
        num_epochs=NUM_EPOCHS,  # 100 epochs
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
        first_restart_epoch=999,      # 禁用热重启逻辑
        reduced_classifier_lr=1e-4     # 不再使用
    )
    end_time = timer()
    print(f"\n总训练时间: {end_time - start_time:.3f} 秒")
    print(f"最佳验证准确率: {best_val_acc/100:.4f}")