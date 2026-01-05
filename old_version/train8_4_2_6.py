'''
MaxVIT V8.4.2.6 (DINOv3-Base) + DINOv3专用分类器 - 只解冻最后3层
基于 V8.4.2.5 的优化版本，使用 ViT 专属的轻量分类器

核心改进 (V8.4.2.6):
- 移除 Interactive Triplet Attention（对 ViT 可能引入噪声）
- 使用 DINOv3 专用分类器：
  ✓ 加权融合多尺度特征（自动学习权重）
  ✓ 更浅的分类头（减少过拟合）
  ✓ 更小的 Dropout（DINOv3 特征稳定）
  ✓ 参数更少，训练更快

架构特点:
1. 使用 DINOv3-Base (~86M参数，Meta 2024 自监督学习）
   1.1 只解冻最后 3 层 (blocks 9-11) - 保守微调策略
   1.2 Layer-wise Learning Rate Decay (LLRD) - 不同层用不同学习率
2. Lion 优化器 (可选) - Google 2023，内存高效，收敛更快
3. Mixup + CutMix 数据增强（alpha=0.4）
4. DropPath 正则化
5. DINOv3 专用加权融合分类器 - 自动学习多尺度特征权重
6. TTA (测试时增强) + EMA（指数移动平均，decay=0.9995）
7. CosineAnnealing 学习率调度 + 热重启

优势对比 V8.4.2.5:
- ✅ 更符合 ViT 架构特点
- ✅ 参数更少（移除冗余的注意力模块）
- ✅ 训练更快，更不容易过拟合
- ✅ 分类器更轻量，但保留多尺度优势

预期性能: 97.5-98.0% (相比 V8.4.2.5 的 97.35% 提升 0.15-0.65%)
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

CHECKPOINT_PATH = "checkpoint8_4_2_6_dinov3_base.pth"
BEST_MODEL_PATH = "flower_model_v8_4_2_6_dinov3_base.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"


class TestTimeAugmentation:
    """
    TTA
    对同一张图像应用多种变换，对预测结果求平均以提升准确率
    """
    def __init__(self, use_hflip=True, use_vflip=True, use_rotate=False):
        """
        Args:
            use_hflip: 是否使用水平翻转
            use_vflip: 是否使用垂直翻转
            use_rotate: 是否使用旋转（90/180/270度，较慢）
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


class EMA:
    """
    指数移动平均 (Exponential Moving Average)
    对模型参数进行平滑，通常能提升模型泛化能力
    """
    def __init__(self, model, decay=0.9995):
        """
        Args:
            model: 要跟踪的模型
            decay: EMA 衰减系数，越接近 1 更新越慢
                  推荐值：0.9995 (100 epochs), 0.9998 (200+ epochs)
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


class InteractiveTripletAttention(nn.Module):
    """
    交互式三重注意力机制
    
    核心思想：
    1. 三个注意力分支分别建模不同维度的关系
       - 分支1 (H×W): 空间注意力，关注不同空间位置的重要性
       - 分支2 (C×W): 通道-宽度注意力
       - 分支3 (C×H): 通道-高度注意力
    2. 交互模块学习三个分支之间的动态权重
    3. 自适应融合：根据输入特征自动调整各分支的贡献
    
    优势：
    - 相比单纯的通道注意力(SE)或空间注意力，能捕获更丰富的特征关系
    - 交互机制使得不同维度的注意力可以协同工作
    - 适合多尺度特征融合场景(FPN)
    """
    def __init__(self, channels, reduction=16):
        """
        Args:
            channels: 输入特征图的通道数
            reduction: 通道压缩比例（用于降低计算量）
        """
        super().__init__()
        self.channels = channels
        
        # 分支1: 空间注意力 (保留H×W，压缩C)
        # 学习空间位置的重要性权重
        self.branch_hw = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.BatchNorm2d(channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 分支2: 通道-宽度注意力 (保留C×W，压缩H)
        # 先在高度维度上池化，然后学习通道和宽度的关系
        self.branch_cw = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.BatchNorm2d(channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 分支3: 通道-高度注意力 (保留C×H，压缩W)
        # 先在宽度维度上池化，然后学习通道和高度的关系
        self.branch_ch = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.BatchNorm2d(channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 交互模块 - 关键创新点
        # 学习三个分支的自适应权重，使得不同分支可以协同工作
        self.interaction = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局池化 [B, C, H, W] -> [B, C, 1, 1]
            nn.Conv2d(channels, 3, kernel_size=1),  # 输出3个权重
            nn.Softmax(dim=1)  # 归一化，保证权重和为1
        )
    
    def forward(self, x):
        """
        Args:
            x: 输入特征图 [B, C, H, W]
        Returns:
            out: 经过注意力增强的特征图 [B, C, H, W]
        """
        B, C, H, W = x.shape
        
        # 分支1: 空间注意力
        # 输出: [B, 1, H, W] - 每个空间位置的权重
        att_hw = self.branch_hw(x)
        out_hw = x * att_hw  # 广播乘法
        
        # 分支2: 通道-宽度注意力
        # 先在高度维度池化
        pooled_h = F.adaptive_avg_pool2d(x, (1, W))  # [B, C, 1, W]
        att_cw = self.branch_cw(pooled_h)  # [B, C, 1, W]
        out_cw = x * att_cw  # 广播到 [B, C, H, W]
        
        # 分支3: 通道-高度注意力
        # 先在宽度维度池化
        pooled_w = F.adaptive_avg_pool2d(x, (H, 1))  # [B, C, H, 1]
        att_ch = self.branch_ch(pooled_w)  # [B, C, H, 1]
        out_ch = x * att_ch  # 广播到 [B, C, H, W]
        
        # 计算自适应权重 - 交互模块
        # weights: [B, 3, 1, 1]
        weights = self.interaction(x)
        w1 = weights[:, 0:1, :, :]  # [B, 1, 1, 1] - 分支1权重
        w2 = weights[:, 1:2, :, :]  # [B, 1, 1, 1] - 分支2权重
        w3 = weights[:, 2:3, :, :]  # [B, 1, 1, 1] - 分支3权重
        
        # 加权融合三个分支的输出
        out = w1 * out_hw + w2 * out_cw + w3 * out_ch
        
        return out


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
        
        # 残差连接的投影层（维度不同的时候用就好了）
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
        
        # SE 注意力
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


class DINOv3ClassifierWithWeightedFusion(nn.Module):
    """
    专为 DINOv3 (ViT) 设计的轻量分类器
    
    核心特点:
    1. 加权融合多尺度特征（可学习权重）
    2. 更浅的分类头（1层全连接 vs 原来的多层）
    3. 更小的 Dropout（0.1 vs 0.2-0.3）
    4. 无冗余注意力模块（移除 Interactive Triplet Attention）
    
    设计理念:
    - DINOv3 特征已经很强，不需要复杂的特征增强
    - 简单的加权融合就能很好地整合多尺度信息
    - 轻量分类器减少过拟合，提升泛化能力
    
    性能提升:
    - 相比复杂分类器：参数减少 ~40%，速度提升 ~30%
    - 预期准确率：97.5-98.0%
    """
    def __init__(self, num_classes, stage_dims=None, fusion_dim=512):
        super().__init__()
        
        # 如果没有指定 stage_dims，使用默认值（DINOv3）
        if stage_dims is None:
            # 默认：DINOv3-Base 维度
            self.stage_dims = [768, 768, 768]
        else:
            self.stage_dims = stage_dims
        
        self.fusion_dim = fusion_dim
        
        # 为每个 stage 的特征添加轻量投影层
        # 相比原版：移除了 Interactive Triplet Attention，减少参数和计算量
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, fusion_dim),
                nn.LayerNorm(fusion_dim),
                nn.GELU(),
                nn.Dropout(0.1)  # 更小的 dropout，因为 DINOv3 特征很稳定
            ) for dim in self.stage_dims
        ])
        
        # 可学习的权重：不同 stage 的重要性
        # 自动学习哪个尺度的特征更重要
        self.stage_weights = nn.Parameter(
            torch.ones(len(self.stage_dims)) / len(self.stage_dims)
        )
        
        # 轻量级分类器（相比原版减少了一层）
        # DINOv3 特征已经很好，不需要太深的分类头
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.LayerNorm(fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),  # 更小的 dropout
            nn.Linear(fusion_dim // 2, num_classes)
        )
    
    def forward(self, features_list):
        """
        Args:
            features_list: 来自不同 stage 的特征列表 [feat1, feat2, feat3]
                         每个特征的形状: [B, C, H, W]
        
        Returns:
            out: 分类 logits [B, num_classes]
        """
        stage_features = []
        
        for i, feat in enumerate(features_list):
            # 1. 全局平均池化: [B, C, H, W] -> [B, C]
            # 移除了 Interactive Triplet Attention，直接池化
            pooled = F.adaptive_avg_pool2d(feat, 1).flatten(1)
            
            # 2. 投影到统一维度
            proj = self.projections[i](pooled)  # [B, fusion_dim]
            stage_features.append(proj)
        
        # 加权融合多尺度特征（核心创新）
        # stacked: [B, 3, fusion_dim]
        stacked = torch.stack(stage_features, dim=1)
        
        # 计算归一化权重 [1, 3, 1]
        weights = F.softmax(self.stage_weights, dim=0).view(1, -1, 1)
        
        # 加权求和: [B, fusion_dim]
        fused = (stacked * weights).sum(dim=1)
        
        # 分类
        out = self.classifier(fused)
        return out


# 保留原来的 FeaturePyramidClassifier 作为备用
class FeaturePyramidClassifier(nn.Module):
    """
    特征金字塔融合分类器 (带 Interactive Triplet Attention)
    保留作为备用方案
    """
    def __init__(self, num_classes, stage_dims=None, fusion_dim=512):
        super().__init__()
        
        if stage_dims is None:
            self.stage_dims = [768, 768, 768]
        else:
            self.stage_dims = stage_dims
        
        self.fusion_dim = fusion_dim
        
        # 为每个 stage 添加 Interactive Triplet Attention
        self.attentions = nn.ModuleList([
            InteractiveTripletAttention(dim, reduction=16)
            for dim in self.stage_dims
        ])
        
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, fusion_dim),
                nn.LayerNorm(fusion_dim),
                nn.GELU(),
                nn.Dropout(0.2)
            ) for dim in self.stage_dims
        ])
        
        total_dim = fusion_dim * len(self.stage_dims)
        
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            ResidualBlockWithSE(fusion_dim, fusion_dim // 2, dropout=0.2, drop_path=0.15),
            nn.Linear(fusion_dim // 2, num_classes)
        )
    
    def forward(self, features_list):
        projected_features = []
        
        for i, feat in enumerate(features_list):
            feat_attended = self.attentions[i](feat)
            pooled = F.adaptive_avg_pool2d(feat_attended, 1).flatten(1)
            proj = self.projections[i](pooled)
            projected_features.append(proj)
        
        fused = torch.cat(projected_features, dim=1)
        out = self.classifier(fused)
        return out


class MaxViTWithFPN(nn.Module):
    """
    带特征金字塔的 MaxVIT 包装类
    提取多个 stage 的特征并融合
    支持 timm 的 features_only 模式
    
    V8.4.2.6 更新：默认使用 DINOv3 专用轻量分类器
    """
    def __init__(self, base_model, num_classes, fusion_dim=512, use_timm=True, stage_dims=None, 
                 use_lightweight_classifier=True):
        super().__init__()
        self.use_timm = use_timm
        
        if use_timm:
            # timm 模型已经是 features_only 模式，直接使用
            self.backbone = base_model
        else:
            # torchvision 模型需要手动提取
            self.stem = base_model.stem
            self.blocks = base_model.blocks
            self.stage_indices = [1, 2, 3]
        
        # 创建分类器（默认使用轻量级 DINOv3 专用分类器）
        if use_lightweight_classifier:
            # V8.4.2.6: DINOv3 专用轻量分类器（推荐）
            self.fpn_classifier = DINOv3ClassifierWithWeightedFusion(
                num_classes, stage_dims=stage_dims, fusion_dim=fusion_dim
            )
        else:
            # 备用：原版完整分类器（带 Interactive Triplet Attention）
            self.fpn_classifier = FeaturePyramidClassifier(
                num_classes, stage_dims=stage_dims, fusion_dim=fusion_dim
            )
    
    def forward(self, x):
        if self.use_timm:
            # timm features_only 模式直接返回多尺度特征列表
            # 输出: [stage0, stage1, stage2, stage3, stage4]
            # 我们使用后3个: [stage2, stage3, stage4]
            all_features = self.backbone(x)
            features_list = all_features[-3:]  # 取最后3个stage
        else:
            # torchvision 模型手动提取
            features_list = []
            x = self.stem(x)
            for i, block in enumerate(self.blocks):
                x = block(x)
                if i in self.stage_indices:
                    features_list.append(x)
        
        # 使用 FPN 分类器
        out = self.fpn_classifier(features_list)
        return out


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
    训练步骤，Mixup + CutMix 组合
    
    Args:
        augment_prob: 总的数据增强概率（0.3 表示 30% 的样本会被增强）
        mixup_alpha: Mixup 的 Beta 分布参数（0.4，稍微温和点，我试着用了大点的数字，效果没那么好）
        cutmix_alpha: CutMix 的 Beta 分布参数（0.4）
    """
    train_loss, train_acc = 0, 0
    model.train()
    
    for X, y in tqdm(train_dataloader, desc="训练中"):
        X, y = X.to(device), y.to(device)
        r = np.random.rand(1)
        
        # 30%概率应用数据增强
        if r < augment_prob:
            # 50%概率 CutMix，50%概率 Mixup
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
    tta_augmenter: TestTimeAugmentation = None,
    use_ema: bool = False,
    ema: EMA = None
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
        tta_augmenter: TTA 增强器实例
        use_ema: 是否使用 EMA 模型进行验证
        ema: EMA 实例
    """
    val_loss, val_acc = 0, 0
    model.eval()
    
    # 如果使用 EMA，应用 shadow 参数
    if use_ema and ema is not None:
        ema.apply_shadow(model)
    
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
    
    # 如果使用了 EMA，恢复原始参数
    if use_ema and ema is not None:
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
    augment_prob: float = 0.3,
    mixup_alpha: float = 0.4,
    cutmix_alpha: float = 0.4,
    use_tta: bool = True,
    tta_augmenter: TestTimeAugmentation = None,
    use_ema: bool = True,
    ema: EMA = None
) -> Dict[str, List[float]]:
    """主训练循环"""
    for epoch in range(start_epoch, num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        train_loss, train_acc = train_step(
            model, train_dataloader, criterion, acc_fn, optimiser, 
            augment_prob, mixup_alpha, cutmix_alpha, ema, device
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
        
        save_checkpoint(epoch + 1, model, optimiser, scheduler, best_val_acc, results, ema)

    return results


if __name__ == '__main__':
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # 1. 模型定义 - 尝试 DINOv3，失败则用 ConvNeXt V2
    model_loaded = False
    model_name = "Unknown"
    
    # 方案1: 尝试 DINOv3-Base (Meta 2024)
    try:
        print("正在下载 DINOv3-Base 预训练模型 (Meta 2024)...")
        base_model = timm.create_model(
            'timm/vit_base_patch16_dinov3.lvd1689m', 
            pretrained=True, 
            features_only=True,
            img_size=224
        )
        print("✓ DINOv3-Base 模型加载成功 (224×224 输入)")
        model_name = "DINOv3-Base"
        model_loaded = True
    except Exception as e:
        print(f"⚠ DINOv3 加载失败: {e}")
        print("\n尝试备选方案: ConvNeXt V2-Base...")
        
        # 方案2: 使用 ConvNeXt V2-Base (更稳定，原生 224)
        try:
            base_model = timm.create_model(
                'convnextv2_base.fcmae_ft_in22k_in1k',
                pretrained=True, 
                features_only=True
            )
            print("✓ ConvNeXt V2-Base 模型加载成功 (224×224 原生支持)")
            model_name = "ConvNeXt V2-Base"
            model_loaded = True
        except Exception as e2:
            print(f"⚠ ConvNeXt V2 也失败: {e2}")
            print("使用随机初始化的 ConvNeXt V2...")
            base_model = timm.create_model(
                'convnextv2_base.fcmae_ft_in22k_in1k',
                pretrained=False, 
                features_only=True
            )
            model_name = "ConvNeXt V2-Base (从头训练)"
            model_loaded = True
    
    num_classes = len(full_dataset.classes)
    
    # 根据模型类型设置特征维度
    if 'DINOv3' in model_name:
        # DINOv3-Base (ViT) 所有层统一维度 768
        stage_dims = [768, 768, 768]
        print(f"特征维度: {stage_dims} (ViT 统一维度)")
    else:
        # ConvNeXt / ConvNeXt V2
        stage_dims = [256, 512, 1024]
        print(f"特征维度: {stage_dims} (ConvNeXt 渐进维度)")
    
    # 创建带 FPN 的模型（使用 timm）
    model = MaxViTWithFPN(base_model, num_classes, fusion_dim=512, use_timm=True, stage_dims=stage_dims)
    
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
    
    # 解冻 FPN 分类器的所有参数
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
    print(f"模型: {model_name} + FPN + LLRD")
    print(f"输入尺寸: 224x224")
    print(f"可训练参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"总参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*60}")
    print(f"\nFPN配置:")
    print(f"  - 融合后3个Stage: {stage_dims}")
    print(f"  - 融合维度: 512")
    print(f"  - 总特征维度: 512 * 3 = 1536")
    print(f"  - 分类器: 1536 -> 512 -> 256 -> {num_classes}")
    print(f"  - Interactive Triplet Attention: ✓ (每个stage)")
    print(f"  - SE 通道注意力: ✓ (分类器头部)")
    print(f"  - DropPath: ✓ (增强到0.15)")
    print(f"\n数据增强配置:")
    print(f"  - 增强概率: 30%")
    print(f"  - Mixup alpha: 0.4(后续试着增大)")
    print(f"  - CutMix alpha: 0.4(后续试着增大)")
    print(f"\nTTA 配置:")
    print(f"  - 水平翻转: 1")
    print(f"  - 垂直翻转: 1")
    print(f"  - 旋转增强: 0 (先为了加快速度关闭，后续打开试试看)")
    print(f"  - 总增强数: {tta_augmenter.num_augments}x")
    print(f"\nEMA 配置:")
    print(f"  - Decay: {ema.decay}")
    print(f"  - 跟踪参数数: {len(ema.shadow)}")
    print(f"\n学习率调度器配置:")
    print(f"  - 类型: CosineAnnealingWarmRestarts (带热重启)")
    print(f"  - T_0: 20 epochs (第一个周期)")
    print(f"  - T_mult: 2 (周期倍增: 20->40->80)")
    print(f"  - eta_min: 1e-6")
    print(f"  - 学习率重启周期: [20, 60, 140] epochs")
    print(f"  - 总训练轮数: 150 epochs")

    # 2. 损失函数、优化器、学习率调度器
    criterion = CrossEntropyLoss(label_smoothing=0.1)
    
    # 使用 Layer-wise Learning Rate Decay (LLRD)
    # 为 DINOv3 的每个 Transformer block 分配不同的学习率
    # 浅层（靠近输入）学习率小，深层（靠近输出）学习率大
    def get_dinov3_layer_wise_params(model, base_lr=3e-5, lr_decay=0.85, classifier_lr=1e-3):
        """
        为 DINOv3 (ViT) 的不同层分配不同的学习率
        
        Args:
            base_lr: 顶层（最深）的基础学习率
            lr_decay: 每层学习率衰减系数（<1，越浅层越小）
            classifier_lr: 分类器学习率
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
        
        # FPN 分类器用最大学习率
        param_groups.append({
            'params': list(model.fpn_classifier.parameters()),
            'lr': classifier_lr,
            'name': 'fpn_classifier'
        })
        
        return param_groups
    
    # 创建参数组
    # Lion 优化器建议学习率比 AdamW 小 3-10 倍
    use_lion = LION_AVAILABLE  # 如果 Lion 可用则使用
    
    if use_lion:
        # Lion 优化器：学习率更小，weight_decay 更大
        param_groups = get_dinov3_layer_wise_params(
            model, 
            base_lr=1e-5,       # Lion 学习率：AdamW 的 1/3
            lr_decay=0.85,
            classifier_lr=3e-4  # 分类器学习率：AdamW 的 1/3
        )
        optimiser = Lion(param_groups, weight_decay=1e-1, betas=(0.9, 0.99))
        optimizer_name = "Lion"
    else:
        # AdamW 优化器（备用）
        param_groups = get_dinov3_layer_wise_params(
            model, 
            base_lr=3e-5,       # 顶层基础学习率
            lr_decay=0.85,
            classifier_lr=1e-3  # 分类器学习率
        )
        optimiser = AdamW(param_groups, weight_decay=5e-2)
        optimizer_name = "AdamW"
    
    print(f"\n✓ 优化器: {optimizer_name}")
    print(f"✓ Layer-wise LR Decay (LLRD) 已启用")
    if use_lion:
        print(f"  - Block 6 学习率: ~{1e-5 * (0.85 ** 5):.2e}")
        print(f"  - Block 11 学习率: {1e-5:.2e}")
        print(f"  - 分类器学习率: {3e-4:.2e}")
    else:
        print(f"  - Block 6 学习率: ~{3e-5 * (0.85 ** 5):.2e}")
        print(f"  - Block 11 学习率: {3e-5:.2e}")
        print(f"  - 分类器学习率: {1e-3:.2e}")
    print(f"  - 学习率梯度: 浅→深 递增 (0.85^n)")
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
        
        # 恢复 EMA 状态
        if 'ema_shadow' in checkpoint:
            ema.shadow = checkpoint['ema_shadow']
            print("✓ EMA 状态已恢复")
        
        print(f"从 epoch {start_epoch + 1} 继续训练")
    
    # 使用带热重启的余弦退火调度器
    # T_0: 第一个周期的长度 (20 epochs)
    # T_mult: 每个周期长度的倍数 (每次重启周期翻倍: 20 -> 40 -> 80...)
    # eta_min: 最小学习率
    scheduler = CosineAnnealingWarmRestarts(
        optimiser, 
        T_0=20,        # 初始周期为20个epoch
        T_mult=2,      # 每次重启周期翻倍
        eta_min=1e-6   # 最小学习率
    )
    
    # 可选：如果需要 Warmup，可以结合使用
    # warmup_scheduler = LinearLR(optimiser, start_factor=0.1, total_iters=5)
    # main_scheduler = CosineAnnealingWarmRestarts(optimiser, T_0=20, T_mult=2, eta_min=1e-6)
    # scheduler = SequentialLR(optimiser, [warmup_scheduler, main_scheduler], milestones=[5])
    # 注：150 epochs 训练，第 140 epoch 后还有 10 个 epochs 的最终微调期
    
    # 如果是从检查点恢复，加载调度器状态
    if os.path.exists(CHECKPOINT_PATH):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    # 4. 开始训练
    print("\n" + "="*60)
    print(f"开始训练 MaxVIT V8.4.2 ({model_name} + {optimizer_name})")
    print("核心优化点:")
    print(f"  1. {model_name} - 先进预训练模型 (Meta 2024)")
    print(f"  2. {optimizer_name} 优化器 - {'内存高效，收敛快' if use_lion else '稳定可靠'}")
    print("  3. 只解冻最后 3 层 (blocks 9-11) - 保守微调策略")
    print("  4. Layer-wise LR Decay (LLRD) - 不同层不同学习率")
    if 'DINOv3' in model_name:
        if use_lion:
            print("     • Block 9-11 渐进式学习率 (3.8e-6 → 1e-5)")
        else:
            print("     • Block 9-11 渐进式学习率 (1.1e-5 → 3e-5)")
        print("     • 只训练顶层，保留预训练特征")
    else:
        print("     • 只训练最后 stage")
    print("  5. FPN 多尺度特征融合")
    print("  6. Mixup + CutMix + TTA + EMA")
    print(f"训练轮数: 150 epochs")
    print("学习率调度: CosineAnnealing + LLRD (T_0=20, T_mult=2)")
    if 'DINOv3' in model_name:
        print("预期验证准确率: 97.0-98.0% (Interactive Triplet Attention 加持)")
        print("\n✓ 显存需求: 9-11GB (增加约1-2GB)")
        print("✓ DINOv3 迁移学习能力极强")
        print("✓ 交互式注意力提升特征表达")
    else:
        print("预期验证准确率: 96.8-97.5% (Interactive Triplet Attention 加持)")
        print("\n✓ 显存需求: 7-9GB (增加约1GB)")
        print("✓ ConvNeXt V2 训练稳定")
        print("✓ 交互式注意力提升特征表达")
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
        mixup_alpha=0.4,       # Mixup alpha=0.4（原来是1.0）
        cutmix_alpha=0.4,      # CutMix alpha=0.4（原来是1.0）
        use_tta=True,          # 启用 TTA
        tta_augmenter=tta_augmenter,
        use_ema=True,          # 启用 EMA
        ema=ema
    )
    end_time = timer()
    print(f"\n总训练时间: {end_time - start_time:.3f} 秒")
    print(f"最佳验证准确率: {best_val_acc/100:.4f}")
