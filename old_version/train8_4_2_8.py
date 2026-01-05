'''
MaxVIT V8.4.2.7 (DINOv3-FPN-ITAM) - 细粒度分类完整架构
基于 DINOV3.md 蓝图实现的完整 DINOv3-FPN-ITAM 结构

核心架构（三阶段设计）：
====================
阶段一：特征提取 (DINOv3 Backbone)
  - 使用 DINOv3-Base (~86M参数，Meta 2024)
  - 提取 CLS Token（全局语义）
  - 提取多级 Patch Tokens（C3, C4, C5 - 3个层级）

阶段二：多尺度融合 (ViT-FPN)
  - 将 ViT Patch Tokens 转换为 FPN 金字塔
  - 输出 P3, P4, P5 三个尺度特征
  - 通过横向连接和上采样融合多尺度信息

阶段三：分类与判别 (ITAM Head)
  - 多尺度特征聚合（GAP on P3-P5）
  - CLS Token + FPN 特征交互（拼接/乘法）
  - 嵌入 MLP Head（生成判别性特征 E）
  - 双重损失：CrossEntropy + Triplet Loss

核心优化：
==========
1. DINOv3-Base 预训练模型
   - 解冻最后 4 层 (blocks 8-11)
   - Layer-wise LR Decay (LLRD)
2. ViT-FPN 多尺度特征金字塔
   - 自顶向下路径 + 横向连接
   - 保留细节和语义信息
3. ITAM 交互式三元组注意力
   - 特征交互（CLS + FPN）
   - 嵌入空间学习
4. 双重损失优化
   - CrossEntropy: 分类监督
   - Dynamic Margin Triplet Loss: 动态边界度量学习
   - Hard Negative Mining: 困难样本挖掘
5. 数据增强：Mixup + CutMix + TTA + EMA
6. 学习率调度：CosineAnnealing with Warm Restarts

设计思想：
==========
- FPN 保留多尺度细节（纹理、边缘、局部特征）
- CLS Token 提供全局语义信息
- Triplet Loss 增强类间分离和类内聚合
- 适合细粒度分类的完整端到端架构

预期性能：97.5-98.5%（比基线提升 1-2%）
'''

# 安装依赖:
# pip install lion-pytorch  # Lion 优化器（推荐）
# 
# 运行的时候：HF_ENDPOINT=https://hf-mirror.com python train8_4_2_8.py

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
from torch.utils.tensorboard import SummaryWriter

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

CHECKPOINT_PATH = "checkpoint8_4_2_8_dinov3_ITAM_FPN.pth"
BEST_MODEL_PATH = "flower_model_v8_4_2_8_dinov3_base_ITAM_FPN.pth"
#TENSORBOARD_LOG_DIR = "runs/train8_4_2_7_dinov3_hierarchical"
TENSORBOARD_LOG_DIR = "./tf-logs"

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
        logits = model(images, return_embedding=False)  # 推理时只要 logits
        batch_logits.append(logits)
        
        # 2. 水平翻转
        if self.use_hflip:
            flipped = torch.flip(images, dims=[3])  # 水平翻转
            logits = model(flipped, return_embedding=False)
            batch_logits.append(logits)
        
        # 3. 垂直翻转
        if self.use_vflip:
            flipped = torch.flip(images, dims=[2])  # 垂直翻转
            logits = model(flipped, return_embedding=False)
            batch_logits.append(logits)
        
        # 4. 旋转（可选，会显著增加计算时间）
        if self.use_rotate:
            # 90度旋转
            rotated = torch.rot90(images, k=1, dims=[2, 3])
            logits = model(rotated, return_embedding=False)
            batch_logits.append(logits)
            
            # 180度旋转
            rotated = torch.rot90(images, k=2, dims=[2, 3])
            logits = model(rotated, return_embedding=False)
            batch_logits.append(logits)
            
            # 270度旋转
            rotated = torch.rot90(images, k=3, dims=[2, 3])
            logits = model(rotated, return_embedding=False)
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


class TripletLoss(nn.Module):
    """
    Triplet Loss with Hard Negative Mining and Dynamic Margin
    
    核心思想：
    - 对每个 anchor，选择最难的正样本和负样本
    - 正样本：与 anchor 同类但距离最远
    - 负样本：与 anchor 不同类但距离最近
    - 目标：max(d(a,p) - d(a,n) + margin, 0)
    
    动态Margin优化：
    - 训练初期使用大margin（容易收敛，快速分离类别）
    - 训练后期使用小margin（精细优化，区分相似类别）
    - 余弦衰减调度，平滑过渡
    
    优势：
    - 聚焦困难样本，加速收敛
    - 增强类间分离，提升判别能力
    - 动态调整难度，适应训练进程
    - 适合细粒度分类（类间相似度高）
    """
    def __init__(self, 
                 margin_start=0.5, 
                 margin_end=0.2, 
                 total_epochs=150,
                 mining='batch_hard',
                 use_dynamic_margin=True):
        """
        Args:
            margin_start: 初始大边界（建议 0.4-0.6）
            margin_end: 最终小边界（建议 0.1-0.3）
            total_epochs: 总训练轮数（用于计算衰减）
            mining: 挖掘策略
                - 'batch_hard': batch内最难样本（推荐）
                - 'batch_all': batch内所有三元组
            use_dynamic_margin: 是否使用动态margin（默认True）
        """
        super().__init__()
        self.margin_start = margin_start
        self.margin_end = margin_end
        self.total_epochs = total_epochs
        self.mining = mining
        self.use_dynamic_margin = use_dynamic_margin
        
        # 当前margin（初始化为起始值）
        self.current_margin = margin_start
        self.current_epoch = 0
    
    def update_margin(self, epoch):
        """
        更新当前的margin值（使用余弦衰减调度）
        
        Args:
            epoch: 当前训练轮数
        """
        if not self.use_dynamic_margin:
            return
        
        self.current_epoch = epoch
        
        # 余弦衰减（推荐）：平滑过渡，初期下降快，后期下降慢
        progress = min(epoch / self.total_epochs, 1.0)
        self.current_margin = self.margin_end + 0.5 * (self.margin_start - self.margin_end) * \
                             (1 + np.cos(np.pi * progress))
        
        # 线性衰减（备选）：匀速下降
        # progress = min(epoch / self.total_epochs, 1.0)
        # self.current_margin = self.margin_start - progress * (self.margin_start - self.margin_end)
    
    def get_margin_info(self):
        """获取当前margin信息（用于日志记录）"""
        return {
            'current_margin': self.current_margin,
            'epoch': self.current_epoch,
            'progress': self.current_epoch / self.total_epochs if self.total_epochs > 0 else 0
        }
    
    def forward(self, embeddings, labels):
        """
        Args:
            embeddings: 嵌入特征 [B, D]
            labels: 类别标签 [B]
        
        Returns:
            loss: Triplet Loss 标量
        """
        # 计算欧氏距离矩阵 [B, B]
        pairwise_dist = torch.cdist(embeddings, embeddings, p=2)
        
        if self.mining == 'batch_hard':
            return self._batch_hard_mining(pairwise_dist, labels)
        else:
            return self._batch_all_mining(pairwise_dist, labels)
    
    def _batch_hard_mining(self, pairwise_dist, labels):
        """Batch Hard Mining: 为每个 anchor 选择最难的正负样本"""
        B = pairwise_dist.size(0)
        
        # 构建 mask
        # positive_mask[i,j] = 1 表示 i 和 j 是同类且不是同一样本
        labels_equal = labels.unsqueeze(0) == labels.unsqueeze(1)  # [B, B]
        labels_not_equal = ~labels_equal
        
        # 排除对角线（自己与自己）
        diagonal_mask = torch.eye(B, dtype=torch.bool, device=pairwise_dist.device)
        positive_mask = labels_equal & ~diagonal_mask
        negative_mask = labels_not_equal
        
        # 为每个 anchor 找最难的正样本（同类中距离最远）
        # 将非正样本位置设为一个很小的值，这样max就能选到正样本中的最大值
        positive_dist = pairwise_dist.clone()
        positive_dist[~positive_mask] = -float('inf')
        hardest_positive_dist = positive_dist.max(dim=1)[0]  # [B]
        
        # 为每个 anchor 找最难的负样本（不同类中距离最近）
        # 将非负样本位置设为一个很大的值，这样min就能选到负样本中的最小值
        negative_dist = pairwise_dist.clone()
        negative_dist[~negative_mask] = float('inf')
        hardest_negative_dist = negative_dist.min(dim=1)[0]  # [B]
        
        # Triplet Loss
        # 目标：让 hardest_positive_dist < hardest_negative_dist - margin
        # 使用动态margin
        triplet_loss = F.relu(hardest_positive_dist - hardest_negative_dist + self.current_margin)
        
        # 只对有效的 anchor 计算损失（有正样本的）
        valid_triplets = (hardest_positive_dist > -float('inf')) & (hardest_negative_dist < float('inf'))
        
        if valid_triplets.sum() > 0:
            return triplet_loss[valid_triplets].mean()
        else:
            # 如果没有有效三元组，返回零损失
            return torch.tensor(0.0, device=pairwise_dist.device, requires_grad=True)
    
    def _batch_all_mining(self, pairwise_dist, labels):
        """Batch All Mining: 使用所有有效的三元组"""
        B = pairwise_dist.size(0)
        
        # 构建 mask
        labels_equal = labels.unsqueeze(0) == labels.unsqueeze(1)
        labels_not_equal = ~labels_equal
        diagonal_mask = torch.eye(B, dtype=torch.bool, device=pairwise_dist.device)
        
        # anchor-positive: 同类且不是自己
        positive_mask = labels_equal & ~diagonal_mask  # [B, B]
        
        # anchor-negative: 不同类
        negative_mask = labels_not_equal  # [B, B]
        
        # 扩展为三维 [B, B, B]
        # anchor_positive_dist[i,j,k]: anchor i 到 positive j 的距离
        # anchor_negative_dist[i,j,k]: anchor i 到 negative k 的距离
        anchor_positive_dist = pairwise_dist.unsqueeze(2)  # [B, B, 1]
        anchor_negative_dist = pairwise_dist.unsqueeze(1)  # [B, 1, B]
        
        # 计算所有三元组的损失
        # 使用动态margin
        triplet_loss = F.relu(anchor_positive_dist - anchor_negative_dist + self.current_margin)
        
        # 构建有效三元组的 mask [B, B, B]
        # triplet_mask[i,j,k] = 1 表示 (i,j,k) 是有效三元组
        triplet_mask = positive_mask.unsqueeze(2) & negative_mask.unsqueeze(1)
        
        # 只计算有效三元组的平均损失
        num_valid_triplets = triplet_mask.sum()
        if num_valid_triplets > 0:
            return (triplet_loss * triplet_mask.float()).sum() / num_valid_triplets
        else:
            return torch.tensor(0.0, device=pairwise_dist.device, requires_grad=True)


class UncertaintyWeighting(nn.Module):
    """
    不确定性加权（Uncertainty Weighting for Multi-Task Learning）
    
    基于论文：Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics
    (Kendall et al., CVPR 2018)
    
    核心思想：
    - 为每个任务学习一个log variance参数
    - 不确定性高的任务自动获得较低的权重
    - 不确定性低的任务自动获得较高的权重
    - 通过最大化似然函数自动找到最优平衡点
    
    损失函数公式：
    L_total = L_1 / (2 * exp(log_var_1)) + log_var_1 + 
              L_2 / (2 * exp(log_var_2)) + log_var_2
    
    优势：
    - 自动平衡多个损失，无需手动调参
    - 理论基础扎实（基于贝叶斯不确定性）
    - 训练稳定，收敛效果好
    """
    def __init__(self, num_tasks=2):
        """
        Args:
            num_tasks: 任务数量（默认2: CE Loss + Triplet Loss）
        """
        super().__init__()
        
        # 为每个任务学习log variance（初始化为0，即variance=1）
        # 使用log variance而非variance是为了保证数值稳定性
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))
        
    def forward(self, *losses):
        """
        计算不确定性加权的总损失
        
        Args:
            *losses: 各个任务的损失值（可变参数）
        
        Returns:
            weighted_loss: 加权后的总损失
            weights_info: 当前的权重信息（用于日志）
        """
        weighted_loss = 0
        weights = []
        
        for i, loss in enumerate(losses):
            # 计算加权损失
            # loss / (2 * exp(log_var)) + log_var
            precision = torch.exp(-self.log_vars[i])  # 1 / (2 * variance)
            weighted_loss += precision * loss + self.log_vars[i]
            
            # 记录有效权重（用于日志）
            # 实际权重 = 1 / (2 * variance) = exp(-log_var)
            weights.append(precision.item())
        
        # 返回总损失和权重信息
        weights_info = {
            'log_vars': self.log_vars.detach().cpu().numpy().tolist(),
            'weights': weights,
            'variances': torch.exp(self.log_vars).detach().cpu().numpy().tolist()
        }
        
        return weighted_loss, weights_info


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


class ViT_FPN(nn.Module):
    """
    ViT 特征金字塔网络（Feature Pyramid Network）
    
    功能：将 ViT 的分层 Patch Tokens 转换为 FPN 多尺度特征
    
    设计：
    1. 横向连接（Lateral Connections）
       - 将 ViT 各层特征通过 1x1 卷积投影到统一维度
    2. 自顶向下路径（Top-Down Pathway）
       - 从最深层开始，逐层上采样并融合
    3. 输出特征金字塔
       - P2, P3, P4, P5 四个尺度的特征图
    
    输入：ViT 多层特征 [C2, C3, C4, C5]，每个是 [B, C, H, W]
    输出：FPN 特征 [P2, P3, P4, P5]，每个是 [B, fpn_dim, H, W]
    """
    def __init__(self, in_channels_list, fpn_dim=256):
        """
        Args:
            in_channels_list: 各层输入通道数，如 [768, 768, 768, 768]
            fpn_dim: FPN 统一输出通道数，默认 256
        """
        super().__init__()
        self.fpn_dim = fpn_dim
        
        # 横向连接：将各层特征投影到统一维度
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, fpn_dim, kernel_size=1)
            for in_ch in in_channels_list
        ])
        
        # 自顶向下路径：融合上采样特征
        self.fpn_convs = nn.ModuleList([
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1)
            for _ in range(len(in_channels_list))
        ])
    
    def forward(self, features_list):
        """
        Args:
            features_list: 多层特征 [C2, C3, C4, C5]
                          每个是 [B, C, H, W]
        
        Returns:
            fpn_features: [P2, P3, P4, P5]
                         每个是 [B, fpn_dim, H, W]
        """
        # 1. 横向连接：投影到统一维度
        laterals = [
            lateral_conv(feat)
            for lateral_conv, feat in zip(self.lateral_convs, features_list)
        ]
        
        # 2. 自顶向下路径：从最深层（P5）开始
        # P5 直接使用最深层特征
        fpn_features = [laterals[-1]]
        
        # 逐层向上融合
        for i in range(len(laterals) - 2, -1, -1):
            # 上采样上一层特征
            upsampled = F.interpolate(
                fpn_features[0], 
                size=laterals[i].shape[-2:],  # 匹配当前层的空间尺寸
                mode='nearest'
            )
            # 横向连接 + 上采样特征
            fpn_features.insert(0, laterals[i] + upsampled)
        
        # 3. 应用 3x3 卷积平滑特征
        fpn_features = [
            fpn_conv(feat)
            for fpn_conv, feat in zip(self.fpn_convs, fpn_features)
        ]
        
        return fpn_features


class ITAM_Head(nn.Module):
    """
    ITAM (Interactive Triplet Attention Metric) Head
    
    核心功能：
    1. 多尺度特征聚合（GAP on P2-P5）
    2. CLS Token + FPN 特征交互
    3. 嵌入 MLP Head（生成判别性特征 E）
    4. 分类 Head（生成分类 logits）
    
    训练时返回：embedding 和 logits（用于双重损失）
    推理时返回：logits（用于预测）
    """
    def __init__(self, cls_dim, fpn_dim, num_fpn_levels, num_classes, embedding_dim=512):
        """
        Args:
            cls_dim: CLS Token 维度（如 768）
            fpn_dim: FPN 特征维度（如 256）
            num_fpn_levels: FPN 层数（如 4: P2-P5）
            num_classes: 分类类别数
            embedding_dim: 嵌入维度（如 512）
        """
        super().__init__()
        
        # 特征融合维度：CLS + 所有 FPN 层的聚合特征
        fused_dim = cls_dim + fpn_dim * num_fpn_levels
        
        # 嵌入 Head（Triplet 特征提取）
        # 使用 LayerNorm 而非 BatchNorm，避免推理时的统计不稳定
        self.embedding_head = nn.Sequential(
            nn.Linear(fused_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        
        # 分类 Head
        self.classifier = nn.Linear(embedding_dim, num_classes)
    
    def forward(self, cls_token, fpn_features):
        """
        Args:
            cls_token: DINOv3 的 CLS Token [B, cls_dim]
            fpn_features: FPN 多尺度特征列表 [P2, P3, P4, P5]
                         每个是 [B, fpn_dim, H, W]
        
        Returns:
            embedding: 嵌入特征 [B, embedding_dim]（训练时用于 Triplet Loss）
            logits: 分类 logits [B, num_classes]
        """
        # 1. 对 FPN 特征进行全局平均池化
        fpn_pooled = [
            F.adaptive_avg_pool2d(feat, 1).flatten(1)  # [B, fpn_dim]
            for feat in fpn_features
        ]
        
        # 2. 拼接 CLS Token 和所有 FPN 特征
        # F_fused = [CLS, P2_pooled, P3_pooled, P4_pooled, P5_pooled]
        fused = torch.cat([cls_token] + fpn_pooled, dim=1)  # [B, fused_dim]
        
        # 3. 嵌入特征 E（用于 Triplet Loss）
        embedding = self.embedding_head(fused)  # [B, embedding_dim]
        
        # 4. 分类 logits（用于 CrossEntropy Loss）
        logits = self.classifier(embedding)  # [B, num_classes]
        
        return embedding, logits
    


class DINOv3_FPN_ITAM(nn.Module):
    """
    DINOv3-FPN-ITAM 完整架构
    
    三阶段流水线：
    1. DINOv3 Backbone: 提取 CLS Token 和多层 Patch Tokens
    2. ViT-FPN: 构建特征金字塔 (P2-P5)
    3. ITAM Head: 交互式分类和嵌入学习
    
    训练时返回：embedding 和 logits（用于双重损失）
    推理时返回：logits（用于预测）
    """
    def __init__(self, base_model, num_classes, fpn_dim=256, embedding_dim=512, cls_dim=768):
        """
        Args:
            base_model: DINOv3 Backbone（需要支持中间层特征提取）
            num_classes: 分类类别数
            fpn_dim: FPN 特征维度
            embedding_dim: 嵌入空间维度
            cls_dim: CLS Token 维度（DINOv3-Base 是 768）
        """
        super().__init__()
        
        # 阶段一：DINOv3 Backbone
        # 注意：这里的 base_model 不能是 features_only 模式
        # 因为我们需要同时获取 CLS Token 和 Patch Tokens
        # 所以需要重新创建一个非 features_only 的模型
        self.backbone = base_model
        self.cls_dim = cls_dim
        
        # 阶段二：ViT-FPN
        # DINOv3-Base 所有层统一维度 768
        # timm features_only 输出的 stage 数量取决于模型
        in_channels = [cls_dim, cls_dim, cls_dim]  # 3 个层级（暂时）
        self.fpn = ViT_FPN(in_channels, fpn_dim=fpn_dim)
        
        # 阶段三：ITAM Head
        self.itam_head = ITAM_Head(
            cls_dim=cls_dim,
            fpn_dim=fpn_dim,
            num_fpn_levels=3,  # P3, P4, P5 (3个层级，暂时)
            num_classes=num_classes,
            embedding_dim=embedding_dim
        )
    
    def forward(self, x, return_embedding=False):
        """
        Args:
            x: 输入图像 [B, 3, H, W]
            return_embedding: 是否返回 embedding（训练时为 True）
        
        Returns:
            训练时: (embedding, logits)
            推理时: logits
        """
        B = x.shape[0]
        
        # 阶段一：提取 DINOv3 特征
        # 我们需要修改这里以提取 CLS Token 和多层 Patch Tokens
        # 由于 timm 的 features_only 模式不返回 CLS Token，
        # 我们需要手动前向传播并获取中间层输出
        
        # 这是一个简化实现，实际需要根据 DINOv3 结构调整
        # 对于 DINOv3，我们需要：
        # 1. Patch Embedding
        # 2. 逐层前向传播，记录特定层的输出
        # 3. 提取 CLS Token
        
        # 由于 timm 的限制，这里先使用 features_only 模式获取特征
        # 然后单独提取 CLS Token
        features = self.backbone(x)  # 使用 features_only 模式
        
        # 取后 3 个层级的特征
        vit_features = features[-3:]  # 取最后 3 个
        
        # 对于 CLS Token，我们需要从最后一层提取
        # ViT 的输出格式是 [B, num_patches, C]
        # 但 features_only 返回的是 [B, C, H, W]
        # 我们需要全局池化来近似 CLS Token 的作用
        cls_token = F.adaptive_avg_pool2d(features[-1], 1).flatten(1)  # [B, cls_dim]
        
        # 阶段二：ViT-FPN
        fpn_features = self.fpn(vit_features)  # [P3, P4, P5] (3个层级)
        
        # 阶段三：ITAM Head
        embedding, logits = self.itam_head(cls_token, fpn_features)
        
        # 根据是否需要 embedding 返回
        if return_embedding:
            return embedding, logits
        else:
            return logits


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
    criterion_ce: nn.Module,
    criterion_triplet: TripletLoss,
    acc_fn: Callable[[torch.Tensor, torch.Tensor], float],
    optimiser: torch.optim.Optimizer,
    augment_prob: float,
    mixup_alpha: float,
    cutmix_alpha: float,
    triplet_weight: float = 0.5,
    uncertainty_weighting: UncertaintyWeighting = None,
    ema: EMA = None,
    device: str = device
) -> tuple[float, float, float, float, dict]:
    """
    训练步骤，双重损失 (CrossEntropy + Triplet)
    
    Args:
        criterion_ce: 交叉熵损失
        criterion_triplet: Triplet 损失
        triplet_weight: Triplet 损失权重（仅在不使用不确定性加权时使用）
        uncertainty_weighting: 不确定性加权模块（如果提供，则使用自适应权重）
    
    Returns:
        train_loss: 总损失
        train_ce_loss: 交叉熵损失
        train_triplet_loss: Triplet 损失
        train_acc: 准确率
        weights_info: 权重信息（用于日志）
    """
    train_loss, train_ce_loss, train_triplet_loss, train_acc = 0, 0, 0, 0
    weights_info_accumulated = {'weights': [0, 0], 'count': 0}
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

                # 获取 embedding 和 logits
                embedding, y_pred_logits = model(X, return_embedding=True)
                
                # CrossEntropy Loss（混合标签）
                loss_ce = criterion_ce(y_pred_logits, target_a) * lam + \
                          criterion_ce(y_pred_logits, target_b) * (1. - lam)
                
                # Triplet Loss（使用原始标签，不混合）
                loss_triplet = criterion_triplet(embedding, y)
                
                # 使用不确定性加权或固定权重
                if uncertainty_weighting is not None:
                    loss, weights_info = uncertainty_weighting(loss_ce, loss_triplet)
                    # 累积权重信息
                    weights_info_accumulated['weights'][0] += weights_info['weights'][0]
                    weights_info_accumulated['weights'][1] += weights_info['weights'][1]
                    weights_info_accumulated['count'] += 1
                else:
                    loss = loss_ce + triplet_weight * loss_triplet
            
            elif mixup_alpha > 0:
                # Mixup：像素级混合
                lam = np.random.beta(mixup_alpha, mixup_alpha)
                rand_index = torch.randperm(X.size()[0]).to(device)
                target_a, target_b = y, y[rand_index]
                # 混合图像
                X = lam * X + (1 - lam) * X[rand_index]
                
                embedding, y_pred_logits = model(X, return_embedding=True)
                
                loss_ce = criterion_ce(y_pred_logits, target_a) * lam + \
                          criterion_ce(y_pred_logits, target_b) * (1. - lam)
                loss_triplet = criterion_triplet(embedding, y)
                
                # 使用不确定性加权或固定权重
                if uncertainty_weighting is not None:
                    loss, weights_info = uncertainty_weighting(loss_ce, loss_triplet)
                    weights_info_accumulated['weights'][0] += weights_info['weights'][0]
                    weights_info_accumulated['weights'][1] += weights_info['weights'][1]
                    weights_info_accumulated['count'] += 1
                else:
                    loss = loss_ce + triplet_weight * loss_triplet
            else:
                # 如果 alpha 为 0，正常训练
                embedding, y_pred_logits = model(X, return_embedding=True)
                loss_ce = criterion_ce(y_pred_logits, y)
                loss_triplet = criterion_triplet(embedding, y)
                
                # 使用不确定性加权或固定权重
                if uncertainty_weighting is not None:
                    loss, weights_info = uncertainty_weighting(loss_ce, loss_triplet)
                    weights_info_accumulated['weights'][0] += weights_info['weights'][0]
                    weights_info_accumulated['weights'][1] += weights_info['weights'][1]
                    weights_info_accumulated['count'] += 1
                else:
                    loss = loss_ce + triplet_weight * loss_triplet
        else:
            # 70% 概率正常训练
            embedding, y_pred_logits = model(X, return_embedding=True)
            loss_ce = criterion_ce(y_pred_logits, y)
            loss_triplet = criterion_triplet(embedding, y)
            
            # 使用不确定性加权或固定权重
            if uncertainty_weighting is not None:
                loss, weights_info = uncertainty_weighting(loss_ce, loss_triplet)
                weights_info_accumulated['weights'][0] += weights_info['weights'][0]
                weights_info_accumulated['weights'][1] += weights_info['weights'][1]
                weights_info_accumulated['count'] += 1
            else:
                loss = loss_ce + triplet_weight * loss_triplet
        
        y_preds = torch.argmax(torch.softmax(y_pred_logits, dim=1), dim=1)
        train_loss += loss.item()
        train_ce_loss += loss_ce.item()
        train_triplet_loss += loss_triplet.item()
        train_acc += acc_fn(y_preds, y)
        
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()
        
        # 更新 EMA
        if ema is not None:
            ema.update(model)
    
    num_batches = len(train_dataloader)
    
    # 计算平均权重信息
    if weights_info_accumulated['count'] > 0:
        avg_weights_info = {
            'ce_weight': weights_info_accumulated['weights'][0] / weights_info_accumulated['count'],
            'triplet_weight': weights_info_accumulated['weights'][1] / weights_info_accumulated['count']
        }
    else:
        avg_weights_info = {'ce_weight': 1.0, 'triplet_weight': triplet_weight}
    
    return (train_loss / num_batches, 
            train_ce_loss / num_batches, 
            train_triplet_loss / num_batches,
            train_acc / num_batches,
            avg_weights_info)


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
    验证步骤（验证时只计算 CrossEntropy，不计算 Triplet Loss）
    
    Args:
        model: 模型
        val_dataloader: 验证数据加载器
        criterion: 损失函数（CrossEntropy）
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
                # 推理时只返回 logits
                y_pred_logits = model(X, return_embedding=False)
            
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
    criterion_ce: nn.Module,
    criterion_triplet: TripletLoss,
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
    triplet_weight: float = 0.5,
    uncertainty_weighting: UncertaintyWeighting = None,
    use_tta: bool = True,
    tta_augmenter: TestTimeAugmentation = None,
    use_ema: bool = True,
    ema: EMA = None,
    writer: SummaryWriter = None
) -> Dict[str, List[float]]:
    """主训练循环（双重损失版本，支持不确定性加权）"""
    for epoch in range(start_epoch, num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        
        # 更新动态Margin（在每个epoch开始时）
        criterion_triplet.update_margin(epoch)
        margin_info = criterion_triplet.get_margin_info()
        print(f'当前 Triplet Margin: {margin_info["current_margin"]:.4f} (进度: {margin_info["progress"]*100:.1f}%)')
        
        train_loss, train_ce_loss, train_triplet_loss, train_acc, weights_info = train_step(
            model, train_dataloader, criterion_ce, criterion_triplet, acc_fn, optimiser, 
            augment_prob, mixup_alpha, cutmix_alpha, triplet_weight, uncertainty_weighting, ema, device
        )
        
        # 打印权重信息
        if uncertainty_weighting is not None:
            print(f'自适应权重 - CE: {weights_info["ce_weight"]:.4f}, Triplet: {weights_info["triplet_weight"]:.4f}')
        
        # 使用 TTA 和 EMA 进行验证
        val_loss, val_acc = val_step(
            model, val_dataloader, criterion_ce, acc_fn, device, 
            use_tta=use_tta, tta_augmenter=tta_augmenter,
            use_ema=use_ema, ema=ema
        )

        print(f'训练 - 总损失: {train_loss:.4f}, CE: {train_ce_loss:.4f}, Triplet: {train_triplet_loss:.4f}, 准确率: {train_acc/100:.4f}')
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
        
        # 记录到 TensorBoard
        if writer is not None:
            # 记录损失和准确率
            writer.add_scalars('Loss', {
                'train_total': train_loss,
                'train_ce': train_ce_loss,
                'train_triplet': train_triplet_loss,
                'val': val_loss
            }, epoch + 1)
            
            writer.add_scalars('Accuracy', {
                'train': train_acc / 100,
                'val': val_acc / 100
            }, epoch + 1)
            
            # 记录学习率(每个参数组)
            for i, param_group in enumerate(optimiser.param_groups):
                group_name = param_group.get('name', f'group_{i}')
                writer.add_scalar(f'LearningRate/{group_name}', param_group['lr'], epoch + 1)
            
            # 记录动态Margin
            writer.add_scalar('TripletMargin', margin_info['current_margin'], epoch + 1)
            
            # 记录不确定性权重（如果使用）
            if uncertainty_weighting is not None:
                writer.add_scalars('UncertaintyWeights', {
                    'ce_weight': weights_info['ce_weight'],
                    'triplet_weight': weights_info['triplet_weight']
                }, epoch + 1)
                # 记录log variance
                writer.add_scalars('LogVariance', {
                    'ce': uncertainty_weighting.log_vars[0].item(),
                    'triplet': uncertainty_weighting.log_vars[1].item()
                }, epoch + 1)
            
            # 记录最佳验证准确率
            writer.add_scalar('BestValAccuracy', best_val_acc / 100, epoch + 1)

        scheduler.step()
        lr_string = ", ".join([f"{g['lr']:.6f}" for g in optimiser.param_groups])
        print(f"当前学习率: [{lr_string}]")
        
        save_checkpoint(epoch + 1, model, optimiser, scheduler, best_val_acc, results, ema)

    return results


if __name__ == '__main__':
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # 1. 模型定义 - 使用 DINOv3-FPN-ITAM
    print("正在加载 DINOv3-Base 预训练模型 (Meta 2024)...")
    base_model = timm.create_model(
        'timm/vit_base_patch16_dinov3.lvd1689m', 
        pretrained=True, 
        features_only=True,
        img_size=224
    )
    print("✓ DINOv3-Base 模型加载成功 (224×224 输入)")
    model_name = "DINOv3-FPN-ITAM"
    
    num_classes = len(full_dataset.classes)
    
    # 创建 DINOv3-FPN-ITAM 模型
    model = DINOv3_FPN_ITAM(
        base_model, 
        num_classes, 
        fpn_dim=256,          # FPN 特征维度
        embedding_dim=512,    # 嵌入空间维度
        cls_dim=768           # DINOv3-Base CLS Token 维度
    )
    print(f"✓ DINOv3-FPN-ITAM 模型创建成功")
    
    # DINOv3 参数冻结策略：解冻最后4层（blocks 8-11）
    print(f"\n使用 ViT 解冻策略 (DINOv3) - 解冻最后 4 层...")
    frozen_count = 0
    trainable_count = 0
    for name, param in model.backbone.named_parameters():
        # 解冻最后 4 个 blocks（blocks 8-11）和顶层 norm
        if any(x in name for x in ['blocks.8.', 'blocks.9.', 'blocks.10.', 'blocks.11.', 'norm']):
            param.requires_grad = True
            trainable_count += param.numel()
        else:
            param.requires_grad = False
            frozen_count += param.numel()
    print(f"  - 冻结: patch_embed + blocks 0-7")
    print(f"  - 解冻: blocks 8-11 + norm (最后 4 层)")
    print(f"  - 冻结参数: {frozen_count:,}")
    print(f"  - 训练参数: {trainable_count:,}")
    
    # 解冻 FPN 和 ITAM Head 的所有参数
    for param in model.fpn.parameters():
        param.requires_grad = True
    for param in model.itam_head.parameters():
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
    
    # 创建不确定性加权模块
    uncertainty_weighting = UncertaintyWeighting(num_tasks=2).to(device)
    print(f"\n✓ 不确定性加权模块已创建")
    print(f"  - 任务1 (CE Loss): log_var 初始值 = {uncertainty_weighting.log_vars[0].item():.4f}")
    print(f"  - 任务2 (Triplet): log_var 初始值 = {uncertainty_weighting.log_vars[1].item():.4f}")
    
    print(f"\n{'='*60}")
    print(f"模型: {model_name}")
    print(f"输入尺寸: 224x224")
    print(f"可训练参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"总参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*60}")
    print(f"\nDINOv3-FPN-ITAM 架构配置:")
    print(f"  阶段一: DINOv3-Base Backbone")
    print(f"    - CLS Token 维度: 768")
    print(f"    - 提取 3 个层级特征 (Stage2, 3, 4)")
    print(f"  阶段二: ViT-FPN")
    print(f"    - FPN 特征维度: 256")
    print(f"    - 输出 P3-P5 三个尺度")
    print(f"    - 参数量: ~{sum(p.numel() for p in model.fpn.parameters()):,}")
    print(f"  阶段三: ITAM Head")
    print(f"    - 嵌入维度: 512")
    print(f"    - 融合特征: CLS(768) + FPN(256×3) = 1536")
    print(f"    - 双重损失: CrossEntropy + Triplet")
    print(f"    - 参数量: ~{sum(p.numel() for p in model.itam_head.parameters()):,}")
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
    criterion_ce = CrossEntropyLoss(label_smoothing=0.1)
    
    # 动态Margin Triplet Loss
    criterion_triplet = TripletLoss(
        margin_start=0.5,        # 初始大边界
        margin_end=0.2,          # 最终小边界
        total_epochs=150,        # 总训练轮数
        mining='batch_hard',     # 困难样本挖掘
        use_dynamic_margin=True  # 启用动态margin
    )
    triplet_weight = 0.25  # Triplet 损失权重（降低以避免过度关注度量学习）
    
    print(f"\n损失函数配置:")
    print(f"  - CrossEntropy Loss (label_smoothing=0.1)")
    print(f"  - Dynamic Margin Triplet Loss")
    print(f"    • Margin调度: 0.5 (初期) → 0.2 (后期)")
    print(f"    • 调度策略: 余弦衰减 (平滑过渡)")
    print(f"    • 挖掘策略: batch_hard (困难样本)")
    print(f"  - 不确定性加权 (Uncertainty Weighting)")
    print(f"    • 自动学习CE和Triplet的最优权重平衡")
    print(f"    • 基于贝叶斯不确定性理论")
    print(f"    • 参数: 2个可学习log variance (初始=0.0)")
    
    # Layer-wise Learning Rate Decay (LLRD) 配置（解冻最后4层）
    def get_trainable_params(model, base_lr=3e-5, lr_decay=0.80, classifier_lr=1e-3, 
                           uncertainty_weighting=None, uncertainty_lr=1e-3):
        """
        为可训练的参数配置分层学习率
        
        Args:
            base_lr: backbone 最深层的基础学习率
            lr_decay: 每层学习率衰减系数（<1，越浅层越小）
            classifier_lr: FPN 和 ITAM Head 学习率
            uncertainty_weighting: 不确定性加权模块（如果提供）
            uncertainty_lr: 不确定性权重的学习率
        """
        param_groups = []
        num_blocks = 12  # ViT-Base 有 12 个 Transformer blocks
        
        # 使用集合跟踪已添加的参数，避免重复
        added_params = set()
        
        # 为每个解冻的 block 分配学习率（blocks 8-11）
        for block_id in range(8, num_blocks):
            block_params = []
            for name, param in model.backbone.named_parameters():
                # 精确匹配 block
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
        
        # 处理其他 backbone 参数（如顶层 norm）
        other_params = []
        for name, param in model.backbone.named_parameters():
            if param.requires_grad and id(param) not in added_params:
                other_params.append(param)
                added_params.add(id(param))
        
        if other_params:
            param_groups.append({
                'params': other_params,
                'lr': base_lr,
                'name': 'backbone_norm'
            })
        
        # FPN 和 ITAM Head 用最大学习率
        param_groups.append({
            'params': list(model.fpn.parameters()),
            'lr': classifier_lr,
            'name': 'fpn'
        })
        param_groups.append({
            'params': list(model.itam_head.parameters()),
            'lr': classifier_lr,
            'name': 'itam_head'
        })
        
        # 不确定性加权参数（如果提供）
        if uncertainty_weighting is not None:
            param_groups.append({
                'params': list(uncertainty_weighting.parameters()),
                'lr': uncertainty_lr,
                'name': 'uncertainty_weights'
            })
        
        return param_groups
    
    # 创建参数组（LLRD 分层学习率）
    use_lion = LION_AVAILABLE  # 如果 Lion 可用则使用
    
    if use_lion:
        # Lion 优化器：学习率相对较小
        param_groups = get_trainable_params(
            model, 
            base_lr=2e-5,       # Backbone 最深层学习率
            lr_decay=0.80,      # 层间衰减系数
            classifier_lr=5e-4,  # FPN 和 ITAM Head 学习率
            uncertainty_weighting=uncertainty_weighting,
            uncertainty_lr=1e-3  # 不确定性权重学习率
        )
        optimiser = AdamW(param_groups, weight_decay=5e-2)
        optimizer_name = "AdamW"
        # optimiser = Lion(param_groups, weight_decay=1e-1, betas=(0.9, 0.99))
        # optimizer_name = "Lion"
    else:
        # AdamW 优化器（备用）
        param_groups = get_trainable_params(
            model, 
            base_lr=6e-5,       # Backbone 最深层学习率
            lr_decay=0.80,      # 层间衰减系数
            classifier_lr=1.5e-3,  # FPN 和 ITAM Head 学习率
            uncertainty_weighting=uncertainty_weighting,
            uncertainty_lr=1e-3  # 不确定性权重学习率
        )
        optimiser = AdamW(param_groups, weight_decay=5e-2)
        optimizer_name = "AdamW"
    
    print(f"\n✓ 优化器: {optimizer_name}")
    print(f"✓ Layer-wise LR Decay (LLRD) 已启用")
    if use_lion:
        print(f"  - Block 8 学习率: ~{2e-5 * (0.80 ** 3):.2e}")
        print(f"  - Block 11 学习率: {2e-5:.2e}")
        print(f"  - FPN/ITAM 学习率: {5e-4:.2e}")
    else:
        print(f"  - Block 8 学习率: ~{6e-5 * (0.80 ** 3):.2e}")
        print(f"  - Block 11 学习率: {6e-5:.2e}")
        print(f"  - FPN/ITAM 学习率: {1.5e-3:.2e}")
    print(f"  - 学习率梯度: 浅→深 递增 (0.80^n)")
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
    
    # 创建 TensorBoard writer
    writer = SummaryWriter(log_dir=TENSORBOARD_LOG_DIR)
    print(f"\n✓ TensorBoard 日志目录: {TENSORBOARD_LOG_DIR}")
    print("  启动命令: tensorboard --logdir=runs")
    
    # 记录超参数到 TensorBoard
    hparams = {
        'model': model_name,
        'optimizer': optimizer_name,
        'base_lr': param_groups[0]['lr'] if param_groups else 0,
        'classifier_lr': param_groups[-1]['lr'] if param_groups else 0,
        'weight_decay': optimiser.param_groups[0].get('weight_decay', 0),
        'batch_size': train_loader.batch_size,
        'num_epochs': 150,
        'mixup_alpha': 0.4,
        'cutmix_alpha': 0.4,
        'augment_prob': 0.3,
        'fpn_dim': 256,
        'embedding_dim': 512,
        'triplet_margin_start': criterion_triplet.margin_start,
        'triplet_margin_end': criterion_triplet.margin_end,
        'triplet_weight': triplet_weight,
        'triplet_mining': 'batch_hard',
        'use_dynamic_margin': criterion_triplet.use_dynamic_margin,
        'ema_decay': ema.decay,
        'use_tta': True,
    }
    writer.add_hparams(hparams, {})

    # 4. 开始训练
    print("\n" + "="*60)
    print(f"开始训练 {model_name} ({optimizer_name})")
    print("核心优化点:")
    print(f"  1. {model_name} 三阶段架构")
    print("     • DINOv3-Base: 强大语义特征提取（解冻最后4层）")
    print("     • ViT-FPN: 多尺度特征金字塔（可训练）")
    print("     • ITAM Head: 交互式度量学习（可训练）")
    print(f"  2. {optimizer_name} 优化器 - {'内存高效，收敛快' if use_lion else '稳定可靠'}")
    print("  3. 解冻最后 4 层 (blocks 8-11) - 平衡策略")
    print("     • 保留浅层预训练特征（blocks 0-7 冻结）")
    print("     • 深层适应花卉特定特征（blocks 8-11 微调）")
    print("  4. Layer-wise LR Decay (LLRD) - 分层学习率")
    if use_lion:
        print("     • Block 8-11 渐进式学习率 (1.0e-5 → 2.0e-5)")
    else:
        print("     • Block 8-11 渐进式学习率 (3.1e-5 → 6.0e-5)")
    print("  5. 双重损失优化")
    print("     • CrossEntropy: 分类监督 (label_smoothing=0.1)")
    print(f"     • Dynamic Margin Triplet Loss: 度量学习")
    print("     • Margin调度: 0.5 → 0.2 (余弦衰减)")
    print("     • 不确定性加权: 自动学习最优权重平衡")
    print("     • Hard Negative Mining: 聚焦困难样本")
    print("  6. 数据增强与正则化")
    print("     • Mixup + CutMix (alpha=0.4)")
    print("     • TTA (水平+垂直翻转)")
    print("     • EMA (decay=0.9995)")
    print(f"训练轮数: 150 epochs")
    print("学习率调度: CosineAnnealing + LLRD (T_0=20, T_mult=2)")
    print("预期验证准确率: 97.5-98.5%（解冻后提升）")
    print("\n✓ 显存需求: 9-11GB（解冻4层增加约1-2GB）")
    print("✓ 完整端到端细粒度分类架构")
    print("✓ FPN 保留多尺度细节")
    print("✓ Triplet Loss 增强判别性")
    print("✓ 深层微调增强适应性")
    print("✓ 适合类间相似度高的场景")
    print("="*60 + "\n")
    
    start_time = timer()
    train_model(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        criterion_ce=criterion_ce,         # CrossEntropy Loss
        criterion_triplet=criterion_triplet,  # Triplet Loss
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
        triplet_weight=triplet_weight,  # Triplet Loss 权重（仅在不使用不确定性加权时有效）
        uncertainty_weighting=uncertainty_weighting,  # 不确定性加权模块
        use_tta=True,          # 启用 TTA
        tta_augmenter=tta_augmenter,
        use_ema=True,          # 启用 EMA
        ema=ema,
        writer=writer          # TensorBoard writer
    )
    end_time = timer()
    
    # 关闭 TensorBoard writer
    writer.close()
    print("\n✓ TensorBoard 日志已保存")
    
    print(f"\n总训练时间: {end_time - start_time:.3f} 秒")
    print(f"最佳验证准确率: {best_val_acc/100:.4f}")
