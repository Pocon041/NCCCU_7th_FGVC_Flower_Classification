'''
Swin Transformer V7.3 + 增强FPN - 融合 train6_1 成功经验
从 V7.2 的 E116 继续训练，借鉴 train6_1 达到 95.41% 的成功配置

核心改进（V7.3 vs V7.2）：
1. 降低数据增强：50% → 35%, alpha 0.6 → 0.45（借鉴 train6_1）
2. 学习率回温：在 E116 提升学习率 100%，恢复探索能力
3. 延长训练：150 epochs → 180 epochs
4. 保留 V7.2 优势：CBAM、强正则化、Swin-Base 等

V7.3 策略分析：
- 问题：V7.2 在 E105 达到 95.24% 后停滞（E105-116 无突破）
- 原因：50% 增强 + 1.2e-3 学习率 → 训练难度过高 + 探索能力不足
- 解决：降低增强 + 学习率回温 → 平衡训练难度 + 恢复探索

train6_1 成功经验：
- train6_1: Swin-Small + FPN, 30% 增强, 2e-3 学习率 → 95.41%
- V7.2: Swin-Base + FPN + CBAM, 50% 增强, 1.2e-3 学习率 → 95.24%
- V7.3: 融合两者优势 → 35% 增强 + 回温学习率 + 更大模型

预期目标：
- E120: 95.30-95.40%（降低增强效果显现）
- E130: 95.40-95.50%（超越 train6_1）
- E150: 95.48-95.58%
- E180: 95.55-95.65%（最终目标）
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import copy
from torchvision.models import swin_v2_b, Swin_V2_B_Weights
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.nn import CrossEntropyLoss
from tqdm.auto import tqdm
from timeit import default_timer as timer
from typing import Callable, Dict, List
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter  # TensorBoard 可视化

from data_torch_process import train_loader, val_loader, full_dataset

CHECKPOINT_PATH_V72 = "checkpoint7_2.pth"  # V7.2 检查点（用于加载 E116）
CHECKPOINT_PATH = "checkpoint7_3.pth"       # V7.3 检查点（新的保存路径）
BEST_MODEL_PATH = "flower_model_v7_3.pth"
TENSORBOARD_LOG_DIR = "runs/swin_v7_3_fpn"  # TensorBoard 日志目录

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


class GeM(nn.Module):
    """
    Generalized Mean Pooling（广义平均池化）
    相比普通平均池化，GeM可以学习最优的池化参数p
    当p=1时等价于平均池化，p越大越接近最大池化
    """
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)  # 可学习的p参数
        self.eps = eps
    
    def forward(self, x):
        # x: [B, C, H, W]
        # GeM公式: (1/HW * Σ(x^p))^(1/p)
        return F.avg_pool2d(
            x.clamp(min=self.eps).pow(self.p),
            (x.size(-2), x.size(-1))
        ).pow(1.0 / self.p)


class ChannelAttention(nn.Module):
    """CBAM的通道注意力模块"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # 共享的MLP
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x: [B, C, H, W]
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """CBAM的空间注意力模块"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x: [B, C, H, W]
        # 沿通道维度进行平均和最大池化
        avg_out = torch.mean(x, dim=1, keepdim=True)  # [B, 1, H, W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # [B, 1, H, W]
        x_cat = torch.cat([avg_out, max_out], dim=1)  # [B, 2, H, W]
        out = self.conv(x_cat)
        return self.sigmoid(out)


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module
    结合通道注意力和空间注意力，比单纯的SE更强
    """
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_att = ChannelAttention(channels, reduction)
        self.spatial_att = SpatialAttention(kernel_size)
    
    def forward(self, x):
        # x: [B, C, H, W]
        # 先通道注意力
        x = x * self.channel_att(x)
        # 再空间注意力
        x = x * self.spatial_att(x)
        return x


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


class FeaturePyramidClassifier(nn.Module):
    """
    增强版特征金字塔融合分类器
    从 Swin Transformer 的多个 stage 提取特征并融合
    V7.2改进：Swin-B + 4-Stage + GeM池化 + CBAM注意力 + 优化超参
    """
    def __init__(self, num_classes, fusion_dim=512, use_cbam=True):
        super().__init__()
        
        # Swin-B 各个 stage 的输出维度
        # Stage 0: 128,  Stage 1: 256,  Stage 2: 512,  Stage 3: 1024
        self.stage_dims = [128, 256, 512, 1024]  # 🆕 Swin-B 使用更大的维度
        self.fusion_dim = fusion_dim
        self.use_cbam = use_cbam
        
        # 🆕 为每个stage创建CBAM注意力模块（在池化之前应用）
        if use_cbam:
            self.cbam_modules = nn.ModuleList([
                CBAM(channels=dim, reduction=16, kernel_size=7) 
                for dim in self.stage_dims
            ])
        
        # 🆕 为每个stage创建独立的GeM池化
        self.gem_poolings = nn.ModuleList([
            GeM(p=3.0) for _ in self.stage_dims
        ])
        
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
        # 4个stage * fusion_dim = 2048
        total_dim = fusion_dim * len(self.stage_dims)
        
        self.classifier = nn.Sequential(
            # 第一层：降维
            nn.Linear(total_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            
            # 第二层：进一步降维（保持使用SE的残差块）
            ResidualBlockWithSE(fusion_dim, fusion_dim // 2, dropout=0.2, drop_path=0.05),
            
            # 输出层
            nn.Linear(fusion_dim // 2, num_classes)
        )
    
    def forward(self, features_list):
        """
        Args:
            features_list: 来自不同 stage 的特征列表 [feat0, feat1, feat2, feat3]
                         每个特征的形状: [B, H, W, C] (Swin Transformer 格式)
        """
        projected_features = []
        
        for i, feat in enumerate(features_list):
            # Swin 输出格式是 [B, H, W, C]，需要转换为 [B, C, H, W]
            feat = feat.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]
            
            # 🆕 应用CBAM注意力（在池化之前，对2D特征图）
            if self.use_cbam:
                feat = self.cbam_modules[i](feat)  # [B, C, H, W] -> [B, C, H, W]
            
            # 🆕 使用GeM池化替代平均池化: [B, C, H, W] -> [B, C, 1, 1]
            pooled = self.gem_poolings[i](feat).flatten(1)  # [B, C]
            
            # 投影到统一维度
            proj = self.projections[i](pooled)
            projected_features.append(proj)
        
        # 拼接所有特征
        fused = torch.cat(projected_features, dim=1)  # [B, fusion_dim * 4]
        
        # 分类
        out = self.classifier(fused)
        return out


class SwinWithFPN(nn.Module):
    """
    带特征金字塔的 Swin Transformer 包装类
    提取多个 stage 的特征并融合
    V7.2改进：Swin-B + 提取4个stage + CBAM注意力 + 优化超参
    """
    def __init__(self, base_model, num_classes, fusion_dim=512, use_cbam=True):
        super().__init__()
        self.features = base_model.features
        self.fpn_classifier = FeaturePyramidClassifier(num_classes, fusion_dim, use_cbam=use_cbam)
        
        # 记录需要提取特征的 stage 索引
        # Swin-B 的 features 结构：
        # [0] PatchEmbed, [1] Stage0(128D), [2] Merge, [3] Stage1(256D), 
        # [4] Merge, [5] Stage2(512D), [6] Merge, [7] Stage3(1024D)
        # 🆕 提取全部4个 stage 的输出（更细粒度的多尺度特征）
        self.stage_indices = [1, 3, 5, 7]
    
    def forward(self, x):
        features_list = []
        
        # 逐层前向传播，提取中间特征
        for i, layer in enumerate(self.features):
            x = layer(x)
            # 如果是我们需要的 stage，保存特征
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
    device: str = device,
    writer: SummaryWriter = None,
    epoch: int = 0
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
    
    avg_train_loss = train_loss / len(train_dataloader)
    avg_train_acc = train_acc / len(train_dataloader)
    
    # 记录到 TensorBoard
    if writer is not None:
        writer.add_scalar('Train/Loss', avg_train_loss, epoch)
        writer.add_scalar('Train/Accuracy', avg_train_acc, epoch)
    
    return avg_train_loss, avg_train_acc


def val_step(
    model: nn.Module,
    val_dataloader: DataLoader,
    criterion: nn.Module,
    acc_fn: Callable[[torch.Tensor, torch.Tensor], float],
    device: str = device,
    use_tta: bool = False,
    tta_augmenter: TestTimeAugmentation = None,
    use_ema: bool = False,
    ema: EMA = None,
    writer: SummaryWriter = None,
    epoch: int = 0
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
    
    avg_val_loss = val_loss / len(val_dataloader)
    avg_val_acc = val_acc / len(val_dataloader)
    
    # 记录到 TensorBoard
    if writer is not None:
        writer.add_scalar('Val/Loss', avg_val_loss, epoch)
        writer.add_scalar('Val/Accuracy', avg_val_acc, epoch)
    
    return avg_val_loss, avg_val_acc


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
    ema: EMA = None,
    writer: SummaryWriter = None,
    two_stage: bool = True,  # 是否使用两阶段训练
    stage2_epoch: int = 70   # 第二阶段起始 epoch
) -> Dict[str, List[float]]:
    """主训练循环（支持两阶段训练）"""
    for epoch in range(start_epoch, num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        
        # 两阶段训练：后期降低数据增强强度
        if two_stage and epoch >= stage2_epoch:
            current_augment_prob = augment_prob * 0.3  # 降低到原来的30%
            current_mixup_alpha = mixup_alpha * 0.7    # 降低混合强度
            current_cutmix_alpha = cutmix_alpha * 0.7
            if epoch == stage2_epoch:
                print(f"\n{'='*60}")
                print(f"进入第二阶段训练（Epoch {epoch+1}）")
                print(f"   - 数据增强概率: {augment_prob:.2f} → {current_augment_prob:.2f}")
                print(f"   - Mixup alpha: {mixup_alpha:.2f} → {current_mixup_alpha:.2f}")
                print(f"   - CutMix alpha: {cutmix_alpha:.2f} → {current_cutmix_alpha:.2f}")
                print(f"{'='*60}\n")
        else:
            current_augment_prob = augment_prob
            current_mixup_alpha = mixup_alpha
            current_cutmix_alpha = cutmix_alpha
        
        train_loss, train_acc = train_step(
            model, train_dataloader, criterion, acc_fn, optimiser, 
            current_augment_prob, current_mixup_alpha, current_cutmix_alpha, ema, device,
            writer, epoch
        )
        
        # 使用 TTA 和 EMA 进行验证
        val_loss, val_acc = val_step(
            model, val_dataloader, criterion, acc_fn, device, 
            use_tta=use_tta, tta_augmenter=tta_augmenter,
            use_ema=use_ema, ema=ema,
            writer=writer, epoch=epoch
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
        
        # 记录学习率到 TensorBoard
        if writer is not None:
            for idx, param_group in enumerate(optimiser.param_groups):
                writer.add_scalar(f'Learning_Rate/group_{idx}', param_group['lr'], epoch)
            # 记录最佳验证准确率
            writer.add_scalar('Val/Best_Accuracy', best_val_acc, epoch)
        
        save_checkpoint(epoch + 1, model, optimiser, scheduler, best_val_acc, results, ema)

    return results


if __name__ == '__main__':
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # 1. 模型定义 - 使用特征金字塔
    base_model = swin_v2_b(weights=Swin_V2_B_Weights.DEFAULT)
    num_classes = len(full_dataset.classes)
    
    # 创建带 FPN 的模型（默认启用CBAM）
    model = SwinWithFPN(base_model, num_classes, fusion_dim=512, use_cbam=True)
    
    # 只解冻后3层（实测比全部解冻效果更好：95.41% vs 94.96%）
    # 先冻结所有参数
    for param in model.parameters():
        param.requires_grad = False
    
    # Swin-B结构：[0]PatchEmbed, [1]Stage0, [2]Merge, [3]Stage1, [4]Merge, [5]Stage2, [6]Merge, [7]Stage3
    # 只解冻后3个stage: Stage1(256D), Stage2(512D), Stage3(1024D)
    for param in model.features[3].parameters():  # Stage 1
        param.requires_grad = True
    for param in model.features[5].parameters():  # Stage 2
        param.requires_grad = True
    for param in model.features[7].parameters():  # Stage 3
        param.requires_grad = True
    
    # 解冻FPN分类器（包含GeM、CBAM等所有新增模块）
    for param in model.fpn_classifier.parameters():
        param.requires_grad = True
    
    model = model.to(device)
    
    # 创建 TTA 增强器（仅使用水平和垂直翻转，速度较快）
    tta_augmenter = TestTimeAugmentation(
        use_hflip=True,   # 水平翻转
        use_vflip=True,   # 垂直翻转
        use_rotate=True  # 使用旋转
    )
    
    # 创建 EMA
    ema = EMA(model, decay=0.9995)
    
    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n{'='*60}")
    print(f"模型: Swin Transformer V2 Base + 增强FPN (V7.3 融合版)")
    print(f"{'='*60}")
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)") 
    print(f"冻结参数: {total_params-trainable_params:,} ({(total_params-trainable_params)/total_params*100:.1f}%)")
    print(f"\n目标: 融合 V7.2 + train6_1 优势，超越 95.41%，达到 95.5~95.7%")
    print(f"\nV7.3 核心改进（vs V7.2）:")
    print(f"  - 🔥 从 V7.2 E116 继续（95.24% 基础）")
    print(f"  - 🔥 学习率回温: 提升 100%（恢复探索能力）")
    print(f"  - 📉 数据增强降低: 50% → 35%, alpha 0.6 → 0.45（借鉴 train6_1）")
    print(f"  - ⏰ 延长训练: 150 epochs → 180 epochs")
    print(f"  - ✅ 保留 V7.2 优势: 强正则化 LS=0.15, WD=1.5e-2")
    print(f"  - ✅ 保留 CBAM 注意力和 Swin-V2-Base")
    print(f"\n训练策略:")
    print(f"  - 解冻策略: 只解冻后3层（Stage 1/2/3）")
    print(f"  - 学习率策略: 4层分层学习率 + E116回温x2")
    print(f"  - 数据增强: 全程 35% prob, alpha=0.45（平衡难度与泛化）")
    print(f"\n特征金字塔配置:")
    print(f"  - 融合 Stage: Stage 0 (128D), Stage 1 (256D), Stage 2 (512D), Stage 3 (1024D)")
    print(f"  - 融合维度: 512")
    print(f"  - 总特征维度: 512 * 4 = 2048")
    print(f"  - 分类器: 2048 -> 512 -> 256 -> {num_classes}")
    print(f"  - GeM池化: ✓ (p=3.0, 可学习)")
    print(f"  - CBAM注意力: ✓ (4个stage, reduction=16, kernel=7)")
    print(f"  - SE 注意力: ✓ (分类头)")
    print(f"  - DropPath: ✓")
    print(f"\n数据增强配置:")
    print(f"  - 全程: 增强概率35%, alpha=0.45 (V7.3优化)")
    print(f"\nTTA 配置:")
    print(f"  - 水平翻转: ✓")
    print(f"  - 垂直翻转: ✓")
    print(f"  - 旋转增强: ✓")
    print(f"  - 总增强数: {tta_augmenter.num_augments}x")
    print(f"\nEMA 配置:")
    print(f"  - Decay: {ema.decay}")
    print(f"  - 跟踪参数数: {len(ema.shadow)}")

    # 2. 创建 TensorBoard Writer
    log_dir = f"runs/swin_v7_3_fpn"
    writer = SummaryWriter(log_dir=log_dir)
    print(f"\nTensorBoard 日志目录: {log_dir}")
    print(f"   运行命令查看: tensorboard --logdir={log_dir}")

    # 3. 损失函数、优化器、学习率调度器
    criterion = CrossEntropyLoss(label_smoothing=0.15)  # 🆕 0.1 → 0.15 增强正则化
    
    # 4层分层学习率：只优化后3个stage + FPN分类器
    # 🆕 V7.2: 全面降低学习率30-40%，防止过拟合
    optimiser = AdamW([
        {'params': model.features[3].parameters(), 'lr': 3e-5},    # Stage 1 (256D) - 降低40%
        {'params': model.features[5].parameters(), 'lr': 7e-5},    # Stage 2 (512D) - 降低30%
        {'params': model.features[7].parameters(), 'lr': 1.2e-4},  # Stage 3 (1024D) - 降低40%
        {'params': model.fpn_classifier.parameters(), 'lr': 1.2e-3} # FPN 分类器 - 降低40%
    ], weight_decay=1.5e-2)  # 🆕 1e-2 → 1.5e-2 增强正则化
    
    # 4. 加载检查点
    start_epoch = 0
    best_val_acc = 0.0
    results = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    
    # 🆕 V7.3：优先从 V7.2 的 E116 检查点加载
    checkpoint_to_load = CHECKPOINT_PATH_V72 if os.path.exists(CHECKPOINT_PATH_V72) else CHECKPOINT_PATH
    
    if os.path.exists(checkpoint_to_load):
        print(f"--- 加载检查点: {checkpoint_to_load} ---")
        checkpoint = torch.load(checkpoint_to_load)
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
        
        # 🆕 V7.3: 学习率回温策略（在 E116 提升学习率 100%）
        if checkpoint_to_load == CHECKPOINT_PATH_V72:
            print(f"\n{'='*60}")
            print(f"🔥 V7.3 学习率回温策略启动！")
            print(f"{'='*60}")
            print(f"当前 Epoch: {start_epoch + 1}")
            print(f"\n策略说明：")
            print(f"  - 从 V7.2 (E{start_epoch}) 继续训练")
            print(f"  - 学习率提升 100%（恢复探索能力）")
            print(f"  - 降低数据增强到 35%（降低训练难度）")
            print(f"  - 目标：突破 95.24%，达到 95.4%+\n")
            
            # 提升每个参数组的学习率
            for i, param_group in enumerate(optimiser.param_groups):
                old_lr = param_group['lr']
                new_lr = old_lr * 2.0  # 提升 100%
                param_group['lr'] = new_lr
                print(f"  参数组 {i}: {old_lr:.6f} → {new_lr:.6f} (+100%)")
            
            print(f"\n预期效果：")
            print(f"  E120: 95.30-95.40%")
            print(f"  E130: 95.40-95.50%（超越 train6_1 的 95.41%）")
            print(f"  E150: 95.48-95.58%")
            print(f"  E180: 95.55-95.65%")
            print(f"{'='*60}\n")
    
    # 🆕 V7.3: Warmup (10 epochs) + Cosine Annealing (170 epochs) - 延长到 180 epochs
    warmup_scheduler = LinearLR(optimiser, start_factor=0.1, total_iters=10)
    cosine_scheduler = CosineAnnealingLR(optimiser, T_max=170, eta_min=1e-6)
    scheduler = SequentialLR(optimiser, [warmup_scheduler, cosine_scheduler], milestones=[10])
    
    # 如果是从 V7.3 检查点恢复，加载调度器状态
    # 注意：从 V7.2 加载时不加载 scheduler，让它从当前学习率重新开始 cosine 衰减
    if os.path.exists(CHECKPOINT_PATH) and checkpoint_to_load == CHECKPOINT_PATH:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        print("✓ 学习率调度器状态已恢复")
    else:
        print("⚠️  学习率调度器重新初始化（从当前学习率开始 cosine 衰减）")

    # 5. 记录超参数到 TensorBoard
    hparams = {
        'version': 'V7.3',
        'num_epochs': 180,         # 🆕 150 → 180
        'augment_prob': 0.35,      # 🆕 0.5 → 0.35（借鉴 train6_1）
        'mixup_alpha': 0.45,       # 🆕 0.6 → 0.45
        'cutmix_alpha': 0.45,      # 🆕 0.6 → 0.45
        'fusion_dim': 512,
        'label_smoothing': 0.15,   # 保持 0.15
        'weight_decay': 1.5e-2,    # 保持 1.5e-2
        'warmup_epochs': 10,       # 保持 10
        'lr_stage1': 3e-5,         # 初始（E116后回温x2）
        'lr_stage2': 7e-5,         # 初始（E116后回温x2）
        'lr_stage3': 1.2e-4,       # 初始（E116后回温x2）
        'lr_fpn': 1.2e-3,          # 初始（E116后回温x2）
        'lr_warmup': '2x at E116', # V7.3 特色：学习率回温
        'ema_decay': 0.9995,
        'use_tta': True,
        'use_ema': True,
        'batch_size': train_loader.batch_size,
        'from_v72_e116': True,     # 从 V7.2 E116 继续
    }
    # 记录超参数（在训练开始前）
    writer.add_text('Hyperparameters', 
                    '\n'.join([f'{k}: {v}' for k, v in hparams.items()]), 0)
    
    # 6. 开始训练
    print("\n" + "="*60)
    print("开始训练 Swin Transformer V7.3 (融合 train6_1 成功经验)")
    print("V7.3: 降低数据增强 + 学习率回温 + 延长训练")
    print("目标：95.5~95.7% (超越 train6_1 的 95.41%)")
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
            num_epochs=180,  # 🆕 150 → 180 轮
            start_epoch=start_epoch,
            best_val_acc=best_val_acc,
            results=results,
            augment_prob=0.35,     # 🆕 V7.3: 35%概率（降低训练难度）
            mixup_alpha=0.45,      # 🆕 V7.3: alpha=0.45
            cutmix_alpha=0.45,     # 🆕 V7.3: alpha=0.45
            use_tta=True,          # 启用 TTA
            tta_augmenter=tta_augmenter,
            use_ema=True,          # 启用 EMA
            ema=ema,
            writer=writer,         # TensorBoard writer
            two_stage=False,       # 取消两阶段（实测第二阶段会导致过拟合）
            stage2_epoch=70        # 不使用
        )
    finally:
        # 确保关闭 TensorBoard writer
        writer.close()
        print("\n✓ TensorBoard writer 已关闭")
    
    end_time = timer()
    print(f"\n总训练时间: {end_time - start_time:.3f} 秒")
    print(f"最佳验证准确率: {best_val_acc/100:.4f}")
    print(f"\n查看训练可视化: tensorboard --logdir={log_dir}")
