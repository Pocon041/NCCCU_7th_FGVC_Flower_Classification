import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DropPath(nn.Module):
    """随机丢弃路径（Stochastic Depth）"""
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output

class ExtremeLocalChannelAttention(nn.Module):
    """极值局部通道注意力模块 (Extreme Local Channel Attention)
    
    通过局部最大池化捕捉局部极值特征，结合全局平均信息，
    实现更精准的通道权重计算，提升细粒度特征判别能力。
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        # 局部最大池化：捕捉局部极值点
        self.local_max_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        # 全局平均池化：聚合统计信息
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # 共享的全连接层
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # 1. 局部极值捕捉 (LMP)
        # 找出每个通道上的局部最强激活点
        local_extreme_out = self.local_max_pool(x)
        
        # 2. 聚合局部极值信息 (GAP)
        # 对极值特征图进行全局平均池化，作为通道统计信息
        extreme_stats = self.global_avg_pool(local_extreme_out)
        
        # 3. 保留原有的全局平均信息
        # 结合原始的全局平均信息，提供更全面的通道视图
        avg_stats = self.global_avg_pool(x)
        
        # 4. FC 层计算权重
        # 4.1 计算极值引导的权重
        extreme_weight = self.fc(extreme_stats)
        
        # 4.2 计算原始全局权重
        avg_weight = self.fc(avg_stats)
        
        # 4.3 权重融合
        combined_weight = extreme_weight + avg_weight
        
        # 5. 调制
        weight_map = self.sigmoid(combined_weight)
        
        return x * weight_map

class SpatialAttention(nn.Module):
    """CBAM 空间注意力模块"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return x * self.sigmoid(out)

class CBAM(nn.Module):
    """卷积块注意力模块（Convolutional Block Attention Module）
    
    集成极值局部通道注意力 (ELCA) + 空间注意力
    """
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ExtremeLocalChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x

class CompactBilinearPooling(nn.Module):
    """紧凑双线性池化（Compact Bilinear Pooling）用于二阶特征交互"""
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # 使用两个投影矩阵实现紧凑双线性池化
        self.proj1 = nn.Linear(input_dim, output_dim)
        self.proj2 = nn.Linear(input_dim, output_dim)
        
        # 归一化和激活
        self.bn = nn.BatchNorm1d(output_dim)
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        # Self-bilinear pooling: 特征与自身进行双线性交互
        proj1 = self.proj1(x)
        proj2 = self.proj2(x)
        
        # 逐元素相乘实现双线性交互
        bilinear = proj1 * proj2
        
        # Signed square root normalization
        bilinear = torch.sign(bilinear) * torch.sqrt(torch.abs(bilinear) + 1e-12)
        
        # L2 normalization
        bilinear = F.normalize(bilinear, p=2, dim=1)
        
        bilinear = self.bn(bilinear)
        bilinear = self.dropout(bilinear)
        
        return bilinear

class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力模块（保留用于残差块）"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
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
        
        self.use_se = use_se
        if use_se:
            self.se = SEBlock(out_features, reduction=16)
        
        if in_features != out_features:
            self.residual_proj = nn.Linear(in_features, out_features)
        else:
            self.residual_proj = nn.Identity()
    
    def forward(self, x):
        identity = self.residual_proj(x)
        out = self.fc(x)
        out = self.ln(out)
        out = out + identity
        out = self.act(out)
        
        if self.use_se:
            out = self.se(out)
        
        out = self.dropout(out)
        out = self.drop_path(out)
        return out

class FeaturePyramidClassifier(nn.Module):
    """特征金字塔融合分类器（集成 CBAM + CBP）"""
    def __init__(self, num_classes, stage_dims=None, fusion_dim=512):
        super().__init__()
        
        if stage_dims is None:
            self.stage_dims = [768, 768, 768]  # DINOv3-Base 默认维度
        else:
            self.stage_dims = stage_dims
        
        self.fusion_dim = fusion_dim
        self.num_stages = len(self.stage_dims)
        
        # 为每个 stage 添加 CBAM 注意力模块
        self.cbam_modules = nn.ModuleList([
            CBAM(dim, reduction=16) for dim in self.stage_dims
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
        
        # 融合后的总维度
        total_dim = fusion_dim * self.num_stages
        
        # CBP 模块：将融合特征降到 1024 维进行双线性交互
        cbp_output_dim = 1024
        self.cbp = CompactBilinearPooling(total_dim, cbp_output_dim)
        
        # 最终分类头
        self.classifier = nn.Sequential(
            nn.Linear(cbp_output_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            ResidualBlockWithSE(fusion_dim, fusion_dim // 2, dropout=0.2, drop_path=0.05),
            nn.Linear(fusion_dim // 2, num_classes)
        )
    
    def forward(self, features_list):
        """
        前向传播流程：
        特征图 -> CBAM -> GAP -> 投影 -> 拼接 -> CBP -> 分类器
        """
        projected_features = []
        
        for i, feat in enumerate(features_list):
            # 应用 CBAM 注意力
            feat_cbam = self.cbam_modules[i](feat)  # [B, C, H, W]
            
            # 全局平均池化
            pooled = F.adaptive_avg_pool2d(feat_cbam, 1).flatten(1)  # [B, C]
            
            # 投影到统一维度
            proj = self.projections[i](pooled)  # [B, fusion_dim]
            projected_features.append(proj)
        
        # 拼接多尺度特征
        fused = torch.cat(projected_features, dim=1)  # [B, total_dim]
        
        # CBP 双线性池化
        bilinear_features = self.cbp(fused)  # [B, cbp_output_dim]
        
        # 最终分类
        out = self.classifier(bilinear_features)
        return out

class MaxViTWithFPN(nn.Module):
    """带特征金字塔的 MaxVIT 包装类"""
    def __init__(self, base_model, num_classes, fusion_dim=512, use_timm=True, stage_dims=None):
        super().__init__()
        self.use_timm = use_timm
        
        if use_timm:
            self.backbone = base_model
        else:
            # 预测时不需要真实的backbone，只是保持接口一致
            self.stem = None
            self.blocks = None
            self.stage_indices = [1, 2, 3]
        
        self.fpn_classifier = FeaturePyramidClassifier(num_classes, stage_dims=stage_dims, fusion_dim=fusion_dim)
    
    def forward(self, x):
        if self.use_timm:
            all_features = self.backbone(x)
            features_list = all_features[-3:]  # 取最后3个stage
        else:
            # 预测模式下，直接使用分类器（实际权重已加载）
            # 这里需要根据实际输入调整
            features_list = [x, x, x]  # 占位符，实际预测时应该使用真实特征
        
        out = self.fpn_classifier(features_list)
        return out

class TestTimeAugmentation:
    """
    测试时增强（TTA）
    对同一张图像应用多种变换，对预测结果求平均以提升准确率
    """
    def __init__(self, use_hflip=True, use_vflip=True, use_rotate=True):
        """
        Args:
            use_hflip: 是否使用水平翻转
            use_vflip: 是否使用垂直翻转
            use_rotate: 是否使用旋转（会大幅增加计算时间，7x 增强）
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
        
        # 4. 旋转（可选）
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
    指数移动平均
    """
    def __init__(self, model, decay=0.9995):
        """
        Args:
            model: 要跟踪的模型
            decay: EMA 衰减系数，越接近 1 更新越慢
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