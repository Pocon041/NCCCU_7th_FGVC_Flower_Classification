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
    
    def forward(self, x, return_attention_map=False):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        attention_map = self.sigmoid(out)
        
        if return_attention_map:
            return x * attention_map, attention_map
        return x * attention_map

class CBAM(nn.Module):
    """卷积块注意力模块（Convolutional Block Attention Module）
    
    集成极值局部通道注意力 (ELCA) + 空间注意力
    支持返回空间注意力图用于多视图学习
    """
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ExtremeLocalChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x, return_attention_map=False):
        x = self.channel_attention(x)
        if return_attention_map:
            x, spatial_map = self.spatial_attention(x, return_attention_map=True)
            return x, spatial_map
        x = self.spatial_attention(x)
        return x

class AttentionCropper(nn.Module):
    """注意力引导的区域裁剪模块
    
    根据空间注意力图定位并裁剪最具判别性的区域
    """
    def __init__(self, num_parts=2, crop_scale=0.6, img_size=224):
        super().__init__()
        self.num_parts = num_parts
        self.crop_scale = crop_scale
        self.img_size = img_size
    
    def forward(self, images, attention_maps, crop_scales=None):
        """
        根据注意力图裁剪图像区域
        
        Args:
            images: 输入图像 [B, C, H, W]
            attention_maps: 空间注意力图 [B, 1, H', W']
            crop_scales: 每个 part 的裁剪尺度列表 [scale1, scale2, ...]
                        如果为 None，则所有 part 使用 self.crop_scale
            
        Returns:
            cropped_images: 裁剪后的图像列表，每个 [B, C, img_size, img_size]
        """
        # 如果未指定 crop_scales，使用默认值
        if crop_scales is None:
            crop_scales = [self.crop_scale] * self.num_parts
        B, C, H, W = images.shape
        _, _, H_att, W_att = attention_maps.shape
        
        # 停止梯度，定位操作不影响主干梯度
        attention_maps = attention_maps.detach()
        
        cropped_images = []
        
        for part_idx in range(self.num_parts):
            # 为每个 part 找到不同的区域
            # 简化版本：使用注意力图的不同阈值来定位不同区域
            
            # 上采样注意力图到图像尺寸
            attention_upsampled = F.interpolate(
                attention_maps, 
                size=(H, W), 
                mode='bilinear', 
                align_corners=False
            )  # [B, 1, H, W]
            
            batch_crops = []
            for b in range(B):
                # 获取单张图像的注意力图
                att_map = attention_upsampled[b, 0]  # [H, W]
                
                # 找到最强激活区域的中心
                # 使用 top-k 方法，每个 part 关注不同的区域
                flat_att = att_map.view(-1)
                k = max(1, int(0.1 * H * W))  # 前 10% 的激活区域
                
                # 为不同的 part 选择不同的区域
                offset = part_idx * k // self.num_parts
                topk_values, topk_indices = torch.topk(flat_att, k)
                
                # 选择该 part 对应的区域
                if part_idx < len(topk_indices):
                    center_idx = topk_indices[min(offset, len(topk_indices)-1)]
                else:
                    center_idx = topk_indices[0]
                
                cy = center_idx // W
                cx = center_idx % W
                
                # === 注意力区域抖动 (仅在训练时) ===
                # 添加±5像素的随机偏移，防止局部特征过拟合
                if self.training:
                    jitter_range = 5
                    cy = cy + torch.randint(-jitter_range, jitter_range + 1, (1,)).item()
                    cx = cx + torch.randint(-jitter_range, jitter_range + 1, (1,)).item()
                    # 确保中心点在有效范围内
                    cy = max(0, min(H - 1, cy))
                    cx = max(0, min(W - 1, cx))
                
                # 计算裁剪框大小（使用该 part 对应的尺度）
                current_scale = crop_scales[part_idx]
                crop_h = int(H * current_scale)
                crop_w = int(W * current_scale)
                
                # 计算裁剪框的边界
                y1 = max(0, cy - crop_h // 2)
                y2 = min(H, y1 + crop_h)
                x1 = max(0, cx - crop_w // 2)
                x2 = min(W, x1 + crop_w)
                
                # 调整边界确保大小一致
                if y2 - y1 < crop_h:
                    y1 = max(0, y2 - crop_h)
                if x2 - x1 < crop_w:
                    x1 = max(0, x2 - crop_w)
                
                # 裁剪图像
                cropped = images[b:b+1, :, y1:y2, x1:x2]
                
                # 调整大小到目标尺寸
                cropped_resized = F.interpolate(
                    cropped,
                    size=(self.img_size, self.img_size),
                    mode='bilinear',
                    align_corners=False
                )
                
                batch_crops.append(cropped_resized)
            
            # 拼接成批次
            cropped_batch = torch.cat(batch_crops, dim=0)  # [B, C, img_size, img_size]
            cropped_images.append(cropped_batch)
        
        return cropped_images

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

class MVALClassifier(nn.Module):
    """自适应融合分类器 (Adaptive Fusion Classifier for MVAL)
    
    通过可学习的权重对全局和局部分支的 logits 进行自适应融合
    """
    def __init__(self, num_classes, stage_dims=None, fusion_dim=512, num_parts=2):
        super().__init__()
        
        if stage_dims is None:
            self.stage_dims = [768, 768, 768]
        else:
            self.stage_dims = stage_dims
        
        self.fusion_dim = fusion_dim
        self.num_stages = len(self.stage_dims)
        self.num_parts = num_parts
        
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
        
        # 全局分支的 CBP
        cbp_output_dim = 1024
        self.global_cbp = CompactBilinearPooling(total_dim, cbp_output_dim)
        
        # 局部分支的 CBP (每个 part 一个)
        self.local_cbp_layers = nn.ModuleList([
            CompactBilinearPooling(total_dim, cbp_output_dim) 
            for _ in range(num_parts)
        ])
        
        # === 自适应融合模式：三个独立的分类头 ===
        # 每个分支都有独立的分类器（处理 CBP 输出的 1024 维特征）
        self.global_classifier = nn.Linear(cbp_output_dim, num_classes)
        self.local1_classifier = nn.Linear(cbp_output_dim, num_classes)
        self.local2_classifier = nn.Linear(cbp_output_dim, num_classes)
        
        # 自适应融合权重（可学习的标量参数）
        # 初始化为均等权重（经过 softmax 后每个约 0.33）
        self.adaptive_weights = nn.Parameter(torch.ones(3))
        
        # 温度参数τ：用于控制 Softmax 的柔化程度
        # 初始值 1.5 可以防止权重过早塌缩到某一个分支
        # τ > 1: 权重分布更均匀
        # τ = 1: 标准 Softmax
        # τ < 1: 权重分布更尖锐
        self.tau = nn.Parameter(torch.tensor(1.5))
    
    def forward(self, features_list, return_attention=False):
        """
        前向传播
        
        Args:
            features_list: 多尺度特征列表
            return_attention: 是否返回空间注意力图
            
        Returns:
            如果 return_attention=False: logits
            如果 return_attention=True: (logits, attention_map)
        """
        projected_features = []
        spatial_map = None
        
        for i, feat in enumerate(features_list):
            # 应用 CBAM 注意力，最后一层返回注意力图
            if i == len(features_list) - 1 and return_attention:
                feat_cbam, spatial_map = self.cbam_modules[i](feat, return_attention_map=True)
            else:
                feat_cbam = self.cbam_modules[i](feat)
            
            # 全局平均池化
            pooled = F.adaptive_avg_pool2d(feat_cbam, 1).flatten(1)
            
            # 投影到统一维度
            proj = self.projections[i](pooled)
            projected_features.append(proj)
        
        # 拼接多尺度特征
        fused = torch.cat(projected_features, dim=1)
        
        if return_attention:
            return fused, spatial_map
        return fused
    
    def forward_global(self, features_list):
        """全局分支前向传播"""
        fused = self.forward(features_list, return_attention=False)
        global_features = self.global_cbp(fused)
        return global_features
    
    def forward_local(self, features_list, part_idx):
        """局部分支前向传播"""
        fused = self.forward(features_list, return_attention=False)
        local_features = self.local_cbp_layers[part_idx](fused)
        return local_features
    
    def classify(self, global_features, local1_features, local2_features, return_features=False):
        """自适应融合分类
        
        Args:
            global_features: 全局分支的 CBP 特征 [B, 1024]
            local1_features: 局部分支1的 CBP 特征 [B, 1024]
            local2_features: 局部分支2的 CBP 特征 [B, 1024]
            return_features: 是否返回 CBP 特征（用于计算 FCL）
            
        Returns:
            final_logits: 融合后的最终预测 [B, num_classes]
            logits_g: 全局分支的预测 [B, num_classes]
            logits_l1: 局部分支1的预测 [B, num_classes]
            logits_l2: 局部分支2的预测 [B, num_classes]
            (可选) cbp_features: (local1_features, local2_features) 用于 FCL
        """
        # 1. 计算三个分支的独立 logits
        logits_g = self.global_classifier(global_features)
        logits_l1 = self.local1_classifier(local1_features)
        logits_l2 = self.local2_classifier(local2_features)
        
        # 2. 计算自适应权重（通过温度调节的 softmax 归一化，确保和为1）
        # 使用温度参数τ进行柔化，防止权重塌缩
        weights = F.softmax(self.adaptive_weights / self.tau, dim=0)
        w_g, w_l1, w_l2 = weights[0], weights[1], weights[2]
        
        # 3. 自适应融合 logits
        final_logits = w_g * logits_g + w_l1 * logits_l1 + w_l2 * logits_l2
        
        # 返回所有 logits 和特征（用于多任务损失和 FCL 计算）
        if return_features:
            return final_logits, logits_g, logits_l1, logits_l2, (local1_features, local2_features, weights)
        return final_logits, logits_g, logits_l1, logits_l2

class MaxViTWithFPN(nn.Module):
    """DINOv3-AFM: 自适应融合模型 (Adaptive Fusion Model)
    
    通过可学习的权重实现全局和局部分支的自适应融合
    - 三个独立的分类头：全局、局部1、局部2
    - 自适应 Logits 融合：通过 Softmax 归一化的权重进行加权求和
    - 多任务损失：同时监督每个分支的训练
    """
    def __init__(self, base_model, num_classes, fusion_dim=512, use_timm=True, 
                 stage_dims=None, num_parts=2, img_size=224, use_mval=True):
        super().__init__()
        self.use_timm = use_timm
        self.use_mval = use_mval
        self.num_parts = num_parts
        self.img_size = img_size
        
        if use_timm:
            self.backbone = base_model
        else:
            self.stem = None
            self.blocks = None
            self.stage_indices = [1, 2, 3]
        
        # 使用 MVAL 分类器
        if use_mval:
            self.mval_classifier = MVALClassifier(
                num_classes, 
                stage_dims=stage_dims, 
                fusion_dim=fusion_dim,
                num_parts=num_parts
            )
            # 注意力裁剪模块
            self.attention_cropper = AttentionCropper(
                num_parts=num_parts,
                crop_scale=0.6,
                img_size=img_size
            )
        else:
            # 兼容旧版本单分支模式
            self.fpn_classifier = FeaturePyramidClassifier(
                num_classes, 
                stage_dims=stage_dims, 
                fusion_dim=fusion_dim
            )
    
    def _forward_backbone(self, x):
        """提取 backbone 特征"""
        if self.use_timm:
            all_features = self.backbone(x)
            features_list = all_features[-3:]  # 取最后3个stage
            return features_list
        else:
            # 占位符
            return [x, x, x]
    
    def forward(self, x):
        if not self.use_mval:
            # 单分支模式（兼容旧版）
            features_list = self._forward_backbone(x)
            return self.fpn_classifier(features_list)
        
        # === 多视图注意力学习 (MVAL) 模式 ===
        
        # 1. 全局分支处理
        global_features_list = self._forward_backbone(x)
        
        # 获取空间注意力图（用于裁剪）
        _, spatial_map = self.mval_classifier.forward(
            global_features_list, 
            return_attention=True
        )
        
        # 计算全局特征
        global_features = self.mval_classifier.forward_global(global_features_list)
        
        all_features = [global_features]
        
        # 2. 局部细节分支处理
        if self.training or True:  # 训练和测试都使用裁剪
            # 使用注意力图裁剪区域（多尺度裁剪：0.6 和 0.4）
            # 局部1: 0.6 - 捕获较大范围的上下文
            # 局部2: 0.4 - 捕获更精细的局部细节
            crop_scales = [0.6, 0.4]
            cropped_images = self.attention_cropper(x, spatial_map, crop_scales=crop_scales)
            
            for part_idx in range(self.num_parts):
                # 提取局部特征
                local_features_list = self._forward_backbone(cropped_images[part_idx])
                
                # 计算局部特征
                local_features = self.mval_classifier.forward_local(
                    local_features_list, 
                    part_idx
                )
                
                all_features.append(local_features)
        
        # 3. 自适应融合分类（不再拼接特征，而是独立处理每个分支）
        global_features = all_features[0]
        local1_features = all_features[1]
        local2_features = all_features[2]
        
        # 4. 调用自适应融合分类器，获取所有 logits
        # 训练时返回特征用于 FCL 和 CP
        if self.training:
            final_logits, logits_g, logits_l1, logits_l2, features_and_weights = self.mval_classifier.classify(
                global_features, local1_features, local2_features, return_features=True
            )
            # 返回所有 logits 和额外信息（用于多任务损失、FCL、CP 计算）
            # features_and_weights: (local1_features, local2_features, weights)
            return final_logits, logits_g, logits_l1, logits_l2, features_and_weights
        else:
            final_logits, logits_g, logits_l1, logits_l2 = self.mval_classifier.classify(
                global_features, local1_features, local2_features
            )
            # 推理时只返回 logits
            return final_logits, logits_g, logits_l1, logits_l2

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
            model: 模型（支持多输出的 AFM 模型）
            images: 输入图像 [B, C, H, W]
            
        Returns:
            avg_logits: 平均后的预测 logits [B, num_classes]
        """
        batch_logits = []
        
        # 1. 原始图像
        final_logits, _, _, _ = model(images)  # 只使用 final_logits
        batch_logits.append(final_logits)
        
        # 2. 水平翻转
        if self.use_hflip:
            flipped = torch.flip(images, dims=[3])  # 水平翻转
            final_logits, _, _, _ = model(flipped)
            batch_logits.append(final_logits)
        
        # 3. 垂直翻转
        if self.use_vflip:
            flipped = torch.flip(images, dims=[2])  # 垂直翻转
            final_logits, _, _, _ = model(flipped)
            batch_logits.append(final_logits)
        
        # 4. 旋转（可选）
        if self.use_rotate:
            # 90度旋转
            rotated = torch.rot90(images, k=1, dims=[2, 3])
            final_logits, _, _, _ = model(rotated)
            batch_logits.append(final_logits)
            
            # 180度旋转
            rotated = torch.rot90(images, k=2, dims=[2, 3])
            final_logits, _, _, _ = model(rotated)
            batch_logits.append(final_logits)
            
            # 270度旋转
            rotated = torch.rot90(images, k=3, dims=[2, 3])
            final_logits, _, _, _ = model(rotated)
            batch_logits.append(final_logits)
        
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