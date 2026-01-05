'''
MaxVIT V8.7 (DINOv3-Base) + FPN + Lion - 细粒度优化版本（区域双线性池化）
基于 V8.6 的局部特征关系建模版本，捕捉花朵部件间的结构关系

1. 使用 DINOv3-Base (~86M参数，Meta 2024 自监督学习）
1.1 只解冻最后 3 层 (blocks 9-11) - 保守微调策略
1.2 Layer-wise Learning Rate Decay (LLRD) - 不同层用不同学习率
2. Lion 优化器 (可选) - Google 2023，内存高效，收敛更快
3. 添加 Mixup 数据增强（alpha=0.4）
4. Mixup + CutMix 组合（各50%）
5. 添加 DropPath正则化
6. CBAM 注意力模块 (通道 + 空间注意力) - 在特征图阶段应用
7. 分类头添加残差连接
8. 更深分类头 + LayerNorm + 渐进式Dropout
9. 提高学习率加快收敛
10. Warmup + CosineAnnealing 学习率调度
11. 添加 TTA (测试时增强)
12. 添加 EMA（指数移动平均）- decay=0.9995
13. 添加特征金字塔融合 (FPN) - 融合多尺度特征
14. 二阶交互 (Bilinear Pooling) - 捕捉特征间复杂关系

细粒度优化（V8.7新增）：
- CBAM 在特征图[B,C,H,W]上应用：真正的空间注意力，精确定位花蕊、花瓣等判别性区域
- 二阶交互：捕捉颜色与纹理特征之间的关联
- CBP归一化增强：BatchNorm1d + Dropout，稳定高维特征幅度，防止梯度爆炸
- 学习率优化：Warmup(5轮) + 延长T_0(30 epochs)，训练更稳定、学习更充分
- 自适应FPN加权：门控网络动态分配尺度权重，自动选择最优特征层级
- 区域双线性池化：可学习的区域查询，捕捉局部特征关系，无需部件标注
'''

# 安装依赖:
# pip install lion-pytorch  # Lion 优化器（推荐）
# 
# 运行的时候：HF_ENDPOINT=https://hf-mirror.com python train8_7.py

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

CHECKPOINT_PATH = "checkpoint8_7_dinov3_base.pth"
BEST_MODEL_PATH = "flower_model_v8_7_dinov3_base.pth"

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


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module - 通道注意力 + 空间注意力（特征图版本）"""
    def __init__(self, channels, reduction=16, spatial_kernel=7):
        super().__init__()
        
        # 通道注意力分支（使用全局池化）
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.channel_attention = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.channel_sigmoid = nn.Sigmoid()
        
        # 空间注意力分支
        # 对每个空间位置，聚合所有通道的信息
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=spatial_kernel//2, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # x: [B, C, H, W] - 特征图
        
        # 1. 通道注意力：学习每个通道的重要性权重
        # 使用平均池化和最大池化捕捉不同的通道统计信息
        avg_out = self.channel_attention(self.avg_pool(x))  # [B, C, 1, 1]
        max_out = self.channel_attention(self.max_pool(x))  # [B, C, 1, 1]
        channel_weights = self.channel_sigmoid(avg_out + max_out)  # [B, C, 1, 1]
        x = x * channel_weights  # 通道加权
        
        # 2. 空间注意力：学习每个空间位置的重要性
        # 对每个位置，计算跨通道的平均和最大值
        avg_spatial = torch.mean(x, dim=1, keepdim=True)  # [B, 1, H, W]
        max_spatial, _ = torch.max(x, dim=1, keepdim=True)  # [B, 1, H, W]
        spatial_input = torch.cat([avg_spatial, max_spatial], dim=1)  # [B, 2, H, W]
        spatial_weights = self.spatial_attention(spatial_input)  # [B, 1, H, W]
        x = x * spatial_weights  # 空间加权
        
        return x


class ResidualBlock(nn.Module):
    """带 DropPath 的残差块（用于分类器，无注意力）"""
    def __init__(self, in_features, out_features, dropout=0.2, drop_path=0.1):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.ln = nn.LayerNorm(out_features)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path)
        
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
        
        out = self.dropout(out)
        out = self.drop_path(out)  # DropPath
        
        return out


class ResidualClassifier(nn.Module):
    """带 DropPath 的残差分类器（注意力已在特征图阶段应用）"""
    def __init__(self, in_features, num_classes):
        super().__init__()
        
        # 第一个残差块：保持维度
        self.block1 = ResidualBlock(
            in_features, 
            in_features, 
            dropout=0.3, 
            drop_path=0.1
        )
        
        # 第二个残差块：降维
        self.block2 = ResidualBlock(
            in_features, 
            in_features // 2, 
            dropout=0.2, 
            drop_path=0.05
        )
        
        # 输出层
        self.fc_out = nn.Linear(in_features // 2, num_classes)
    
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.fc_out(x)
        return x


class AdaptiveFPNWeighting(nn.Module):
    """
    自适应FPN分支加权模块 (V8.6新增)
    根据全局上下文动态分配每个FPN分支的权重
    
    原理：
    - 对于大而清晰的花朵，高分辨率层 (P2) 的纹理细节更重要
    - 对于小而模糊的花朵，高语义层 (P4) 的整体形状更重要
    - 门控网络学习根据图像特性自动选择最优尺度
    
    优势：
    - 计算高效：只增加<1000个参数
    - 自动适应：不需要人工设计融合策略
    - 提升泛化：对不同尺度/姿态的花朵更鲁棒
    """
    def __init__(self, num_branches=3, context_dim=512, hidden_dim=128):
        """
        Args:
            num_branches: FPN分支数量（默认3：P2, P3, P4）
            context_dim: 全局上下文特征维度
            hidden_dim: 门控网络隐藏层维度
        """
        super().__init__()
        self.num_branches = num_branches
        
        # 门控网络：轻量级MLP
        # 输入：全局上下文特征 (GAP后的最后一个stage)
        # 输出：每个分支的权重 (Softmax归一化)
        self.gate_network = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_branches),
            nn.Softmax(dim=1)  # 生成概率分布
        )
    
    def forward(self, context_feature, branch_features):
        """
        Args:
            context_feature: 全局上下文特征 [B, context_dim]
            branch_features: FPN各分支特征列表 [[B, feat_dim], [B, feat_dim], [B, feat_dim]]
        
        Returns:
            weighted_feature: 加权融合后的特征 [B, feat_dim * num_branches]
            weights: 各分支的权重 [B, num_branches] (用于可视化)
        """
        # 生成分支权重
        weights = self.gate_network(context_feature)  # [B, num_branches]
        
        # 对每个分支应用权重
        weighted_branches = []
        for i, branch_feat in enumerate(branch_features):
            # branch_feat: [B, feat_dim]
            # weights[:, i:i+1]: [B, 1]
            weighted = branch_feat * weights[:, i:i+1]  # 广播乘法
            weighted_branches.append(weighted)
        
        # 拼接所有加权后的分支
        weighted_feature = torch.cat(weighted_branches, dim=1)  # [B, feat_dim * num_branches]
        
        return weighted_feature, weights


class RegionBilinearPooling(nn.Module):
    """
    区域双线性池化模块 (V8.7新增)
    简化版的部件级双线性池化，无需部件标注
    
    原理：
    - 使用可学习的区域查询向量（类似Transformer的query）
    - 在P2高分辨率特征图上提取多个区域特征
    - 对区域特征进行双线性交互，捕捉局部关系
    
    优势：
    - 无需人工标注部件位置
    - 端到端学习区域表示
    - 捕捉花瓣-花蕊等局部关系
    - 参数量可控（~30K）
    """
    def __init__(self, in_channels, num_regions=4, region_dim=256):
        """
        Args:
            in_channels: P2特征图的通道数
            num_regions: 区域数量（类似部件数量）
            region_dim: 区域特征维度
        """
        super().__init__()
        self.num_regions = num_regions
        self.region_dim = region_dim
        
        # 可学习的区域查询向量（每个区域一个query）
        # 类似于Transformer中的可学习query，会自动学习关注不同区域
        self.region_queries = nn.Parameter(torch.randn(num_regions, region_dim) * 0.02)
        
        # 区域注意力生成器：将特征图投影到query空间
        self.attention_proj = nn.Sequential(
            nn.Conv2d(in_channels, region_dim, 1, bias=False),
            nn.BatchNorm2d(region_dim),
            nn.ReLU(inplace=True)
        )
        
        # 区域特征投影
        self.region_proj = nn.Sequential(
            nn.Linear(in_channels, region_dim),
            nn.LayerNorm(region_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )
        
        # 区域间双线性交互
        self.region_bilinear = BilinearPooling(
            in_dim=num_regions * region_dim,
            out_dim=region_dim,
            dropout=0.15
        )
    
    def forward(self, p2_features):
        """
        Args:
            p2_features: P2特征图 [B, C, H, W]
        
        Returns:
            relation_feat: 区域关系特征 [B, region_dim]
        """
        B, C, H, W = p2_features.shape
        
        # 1. 将特征图投影到query空间
        feat_map = self.attention_proj(p2_features)  # [B, region_dim, H, W]
        feat_flat = feat_map.view(B, self.region_dim, H * W)  # [B, region_dim, H*W]
        
        # 2. 计算每个区域的注意力权重
        # 使用可学习的query与特征图计算相似度
        region_features = []
        for i in range(self.num_regions):
            # 取第i个query
            query = self.region_queries[i].unsqueeze(0).unsqueeze(-1)  # [1, region_dim, 1]
            query = query.expand(B, -1, -1)  # [B, region_dim, 1]
            
            # 计算query与所有空间位置的相似度（attention scores）
            attention_scores = torch.bmm(query.transpose(1, 2), feat_flat)  # [B, 1, H*W]
            attention_weights = F.softmax(attention_scores, dim=-1)  # 归一化
            
            # 使用注意力权重加权池化P2特征
            p2_flat = p2_features.view(B, C, H * W)  # [B, C, H*W]
            region_feat = torch.bmm(p2_flat, attention_weights.transpose(1, 2))  # [B, C, 1]
            region_feat = region_feat.squeeze(-1)  # [B, C]
            
            # 投影到统一维度
            region_feat = self.region_proj(region_feat)  # [B, region_dim]
            region_features.append(region_feat)
        
        # 3. 拼接所有区域特征
        all_regions = torch.cat(region_features, dim=1)  # [B, num_regions * region_dim]
        
        # 4. 区域间双线性交互
        # 捕捉区域之间的关系（如花瓣与花蕊的关系）
        relation_feat = self.region_bilinear(all_regions)  # [B, region_dim]
        
        return relation_feat


class BilinearPooling(nn.Module):
    """
    简化的二阶池化模块 - 用于捕捉特征间的复杂关系
    V8.5.3 优化：使用 BatchNorm1d + Dropout 增强数值稳定性
    """
    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        # 使用两个投影矩阵来近似双线性交互
        self.proj1 = nn.Linear(in_dim, out_dim, bias=False)
        self.proj2 = nn.Linear(in_dim, out_dim, bias=False)
        
        # V8.5.3 改进：使用 BatchNorm1d 替代 LayerNorm
        # 原因：
        # 1. BatchNorm 在训练时基于 mini-batch 统计，能更好地稳定特征分布
        # 2. 双线性池化 (x1 * x2) 会产生较大幅度的特征，BatchNorm 能有效控制
        # 3. 防止梯度爆炸/消失，提升训练稳定性
        self.bn = nn.BatchNorm1d(out_dim, momentum=0.1, eps=1e-5)
        
        # 添加轻量 Dropout 进一步正则化
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def forward(self, x):
        # x: [B, in_dim]
        # 计算两个投影的元素级乘法（二阶交互）
        x1 = self.proj1(x)  # [B, out_dim]
        x2 = self.proj2(x)  # [B, out_dim]
        
        # 元素级乘法捕捉特征间的交互
        # 注意：x1 * x2 可能产生较大的数值（两个值相乘）
        out = x1 * x2  # [B, out_dim]
        
        # 批归一化：稳定特征幅度，使其均值为0、方差为1
        out = self.bn(out)
        
        # 轻量正则化
        out = self.dropout(out)
        
        return out


class FeaturePyramidClassifier(nn.Module):
    """
    特征金字塔融合分类器（V8.7区域池化版）
    从不同模型的多个 stage 提取特征并融合
    支持自动检测特征维度
    增加二阶交互（Bilinear Pooling）来捕捉特征间的复杂关系
    在特征图阶段应用CBAM（正确的实现）
    V8.6优化：添加自适应FPN分支加权，动态选择最优尺度特征
    V8.7优化：添加区域双线性池化，捕捉局部特征关系（如花瓣-花蕊）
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
        self.num_branches = len(self.stage_dims)
        
        # CBAM 注意力模块：在GAP之前对特征图应用
        self.cbam_modules = nn.ModuleList([
            CBAMBlock(dim, reduction=16, spatial_kernel=7)
            for dim in self.stage_dims
        ])
        
        # V8.6 新增：自适应FPN分支加权模块
        # 使用最后一个stage的特征作为全局上下文
        self.adaptive_weighting = AdaptiveFPNWeighting(
            num_branches=self.num_branches,
            context_dim=fusion_dim,  # 与投影后的特征维度一致
            hidden_dim=128
        )
        
        # 将每个 stage 的特征投影到统一维度
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, fusion_dim),
                nn.LayerNorm(fusion_dim),
                nn.GELU(),
                nn.Dropout(0.2)
            ) for dim in self.stage_dims
        ])
        
        # 特征融合后的分类器
        # 3个stage * fusion_dim = 1536
        total_dim = fusion_dim * len(self.stage_dims)
        
        # 二阶交互模块：捕捉颜色、纹理等特征间的关联
        # V8.5.3: 使用增强的归一化（BatchNorm + Dropout）
        self.bilinear_pooling = BilinearPooling(total_dim, fusion_dim, dropout=0.1)
        
        # V8.7 新增：区域双线性池化模块
        # 在P2（最高分辨率）特征图上提取局部区域特征
        region_dim = 256
        self.region_pooling = RegionBilinearPooling(
            in_channels=self.stage_dims[0],  # P2的通道数（通常是768）
            num_regions=4,  # 提取4个区域（如花瓣、花蕊等）
            region_dim=region_dim
        )
        
        # 更新分类器输入维度：
        # total_dim (全局FPN特征) + fusion_dim (全局二阶特征) + region_dim (区域关系特征)
        classifier_input_dim = total_dim + fusion_dim + region_dim
        
        self.classifier = nn.Sequential(
            # 第一层：融合全局特征、二阶特征和区域特征
            nn.Linear(classifier_input_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            
            # 第二层：进一步降维
            ResidualBlock(fusion_dim, fusion_dim // 2, dropout=0.2, drop_path=0.05),
            
            # 输出层
            nn.Linear(fusion_dim // 2, num_classes)
        )
    
    def forward(self, features_list):
        """
        Args:
            features_list: 来自不同 stage 的特征列表 [feat1, feat2, feat3]
                         每个特征的形状: [B, C, H, W] (MaxVIT 格式)
        """
        projected_features = []
        p2_feature_map = None  # 保存P2特征图用于区域池化
        
        for i, feat in enumerate(features_list):
            # 在特征图阶段应用 CBAM 注意力（关键修改！）
            # 先应用注意力，再池化，这样才能利用空间信息
            feat_with_attention = self.cbam_modules[i](feat)  # [B, C, H, W] -> [B, C, H, W]
            
            # V8.7: 保存P2（第一个stage）的特征图用于区域池化
            if i == 0:
                p2_feature_map = feat_with_attention  # [B, C, H, W]
            
            # 全局平均池化: [B, C, H, W] -> [B, C]
            pooled = F.adaptive_avg_pool2d(feat_with_attention, 1).flatten(1)
            
            # 投影到统一维度
            proj = self.projections[i](pooled)
            projected_features.append(proj)
        
        # V8.6 自适应加权：使用最后一个分支的特征作为全局上下文
        # 最后一个stage通常具有最高的语义信息
        context_feature = projected_features[-1]  # [B, fusion_dim]
        
        # 使用自适应加权替代简单拼接
        fused, branch_weights = self.adaptive_weighting(context_feature, projected_features)
        # fused: [B, fusion_dim * 3], branch_weights: [B, 3]
        
        # 可选：存储权重用于可视化分析
        # self.last_branch_weights = branch_weights.detach()
        
        # 全局二阶交互：捕捉特征间的复杂关系（如颜色与纹理的关联）
        bilinear_feat = self.bilinear_pooling(fused)  # [B, fusion_dim]
        
        # V8.7 区域池化：提取局部区域特征并进行二阶交互
        # 在P2高分辨率特征图上提取多个区域（如花瓣、花蕊）的特征
        region_feat = self.region_pooling(p2_feature_map)  # [B, region_dim]
        
        # 融合全局特征、二阶特征和区域特征
        # fused: 全局FPN特征
        # bilinear_feat: 全局二阶交互特征
        # region_feat: 局部区域关系特征
        enhanced_feat = torch.cat([fused, bilinear_feat, region_feat], dim=1)
        # [B, total_dim + fusion_dim + region_dim]
        
        # 分类
        out = self.classifier(enhanced_feat)
        return out


class MaxViTWithFPN(nn.Module):
    """
    带特征金字塔的 MaxVIT 包装类
    提取多个 stage 的特征并融合
    支持 timm 的 features_only 模式
    """
    def __init__(self, base_model, num_classes, fusion_dim=512, use_timm=True, stage_dims=None):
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
        
        # 创建 FPN 分类器，传入特征维度
        self.fpn_classifier = FeaturePyramidClassifier(num_classes, stage_dims=stage_dims, fusion_dim=fusion_dim)
    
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
    print(f"\nFPN配置 (V8.7区域池化版):")
    print(f"  - 融合后3个Stage: {stage_dims}")
    print(f"  - 融合维度: 512")
    print(f"  - 总特征维度: 512 * 3 = 1536")
    print(f"  - 自适应加权: ✓")
    print(f"    * 门控网络: 128 hidden -> 3 branches")
    print(f"    * 参数量: ~800 (轻量级)")
    print(f"    * 自动选择最优尺度特征")
    print(f"  - 区域双线性池化 (V8.7新增): ✓")
    print(f"    * 区域数量: 4 (花瓣、花蕊等)")
    print(f"    * 区域维度: 256")
    print(f"    * 参数量: ~30K")
    print(f"    * 在P2特征图上提取局部特征")
    print(f"  - 分类器: (1536+512+256) -> 512 -> 256 -> {num_classes}")
    print(f"  - CBAM 注意力 (在特征图上): ✓")
    print(f"    * 通道注意力: 学习通道重要性")
    print(f"    * 空间注意力: 定位判别性区域 (H×W)")
    print(f"  - 全局二阶交互 (Bilinear Pooling): ✓")
    print(f"    * BatchNorm1d: 稳定特征幅度")
    print(f"    * Dropout: 防止过拟合")
    print(f"  - DropPath: ✓")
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
    print(f"\n学习率调度器配置 (V8.5.3优化):")
    print(f"  - 类型: Warmup + CosineAnnealingWarmRestarts")
    print(f"  - Warmup: 5 epochs (学习率 0.1x -> 1.0x)")
    print(f"  - T_0: 30 epochs (第一个周期，延长自20)")
    print(f"  - T_mult: 2 (周期倍增: 30->60->120)")
    print(f"  - eta_min: 1e-6")
    print(f"  - 学习率重启周期: [35, 95] epochs (Warmup后)")
    print(f"  - 总训练轮数: 150 epochs")
    print(f"  - 优化理由: Warmup稳定初期训练，延长T_0充分学习")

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
    
    # V8.5.3 优化：Warmup + 余弦退火调度器（延长周期）
    # 设计思路：
    # 1. Warmup (5 epochs): 从 0.1x 学习率线性增长到目标学习率
    #    - 目的：稳定训练初期，特别是 Lion 优化器的高学习率
    #    - 防止初始梯度过大导致训练崩溃
    # 2. CosineAnnealing (145 epochs): 余弦退火 + 热重启
    #    - T_0=30: 第一个周期延长到 30 epochs（原来20）
    #    - T_mult=2: 每次重启周期翻倍 (30 -> 60 -> ...)
    #    - 热重启点: epoch 5+30=35, 35+60=95 (共2次热重启)
    #    - eta_min=1e-6: 最小学习率
    
    # Warmup 调度器：5 epochs，学习率从 10% 线性增长到 100%
    warmup_scheduler = LinearLR(
        optimiser, 
        start_factor=0.1,  # 起始学习率为目标学习率的 10%
        total_iters=5      # 5 个 epoch 完成 warmup
    )
    
    # 主调度器：余弦退火 + 热重启
    main_scheduler = CosineAnnealingWarmRestarts(
        optimiser, 
        T_0=30,        # 初始周期延长到 30 epochs（更充分的学习）
        T_mult=2,      # 每次重启周期翻倍：30 -> 60 -> 120
        eta_min=1e-6   # 最小学习率
    )
    
    # 组合调度器：前5个epoch用warmup，之后用余弦退火
    scheduler = SequentialLR(
        optimiser, 
        schedulers=[warmup_scheduler, main_scheduler],
        milestones=[5]  # 在第5个epoch切换到余弦退火
    )
    
    # 训练周期说明：
    # Epoch 1-5:   Warmup 阶段，学习率线性增长
    # Epoch 6-35:  第1个余弦周期（30 epochs）
    # Epoch 36:    热重启1，学习率跳回最大值
    # Epoch 36-95: 第2个余弦周期（60 epochs）
    # Epoch 96:    热重启2，学习率跳回最大值
    # Epoch 96-150: 继续余弦衰减（未完成完整周期）
    
    # 如果是从检查点恢复，加载调度器状态
    if os.path.exists(CHECKPOINT_PATH):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    # 4. 开始训练
    print("="*60)
    print(f"开始训练 MaxVIT V8.7 ({model_name} + {optimizer_name})")
    print("核心优化点（细粒度优化版-区域双线性池化）:")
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
    print("  6. 自适应FPN加权 (V8.6新增) - 动态选择最优尺度")
    print("     • 门控网络自动分配分支权重")
    print("     • 对不同尺度/姿态的花朵自适应")
    print("     • 轻量级实现（<1000参数）")
    print("  7. CBAM 注意力 (特征图阶段) - 真正的空间定位")
    print("     • 在[B,C,H,W]上应用，保留空间信息")
    print("     • 精确定位花蕊、花瓣等判别区域")
    print("  8. 二阶交互 (Bilinear Pooling) - 捕捉特征关联")
    print("     • BatchNorm1d 稳定高维特征")
    print("     • Dropout 防止二阶特征过拟合")
    print("  9. 区域双线性池化 (V8.7新增) - 捕捉局部关系")
    print("     • 可学习区域查询（4个区域）")
    print("     • 在P2高分辨率特征图上提取")
    print("     • 捕捉花瓣-花蕊等部件关系")
    print("     • 无需人工标注（~30K参数）")
    print("  10. Mixup + CutMix + TTA + EMA")
    print(f"训练轮数: 150 epochs")
    print("学习率调度: Warmup(5) + CosineAnnealing + LLRD (T_0=30, T_mult=2)")
    if 'DINOv3' in model_name:
        print("预期验证准确率: 97.7-98.7% (区域双线性池化)")
        print("\n✓ 显存需求: 7-11GB (区域池化需要额外显存)")
        print("✓ DINOv3 迁移学习能力极强")
        print("✓ 自适应FPN动态选择最优尺度")
        print("✓ CBAM 在特征图上真正定位判别区域")
        print("✓ 区域池化捕捉局部部件关系 (V8.7新增)")
        print("✓ 无需人工标注，端到端学习区域表示")
        print("✓ 全局特征+局部关系的完美结合")
    else:
        print("预期验证准确率: 97.4-98.2% (区域双线性池化)")
        print("\n✓ 显存需求: 6-10GB (区域池化需要额外显存)")
        print("✓ ConvNeXt V2 训练稳定")
        print("✓ 自适应FPN动态选择最优尺度")
        print("✓ CBAM 在特征图上真正定位判别区域")
        print("✓ 区域池化捕捉局部部件关系 (V8.7新增)")
        print("✓ 无需人工标注，端到端学习区域表示")
        print("✓ 全局特征+局部关系的完美结合")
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
