""" 
独立预测脚本 - 使用 best_model.pt (TorchScript)
用于 DINOv3-AFM (自适应融合模型) 的推理

架构特性:
- DINOv3-Base backbone
- CBAM 注意力机制 (带 ExtremeLocalChannelAttention)
- AttentionCropper (注意力引导的区域裁剪)
- MVALClassifier (三分支自适应融合: 全局 + 局部1 + 局部2)
- CompactBilinearPooling (CBP)
- 输入尺寸: 448×448

加载 TorchScript 模型时不依赖 timm 库
内嵌模型定义仅用于文档参考
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
import pandas as pd
import sys

# ==================== 内嵌模型定义（不依赖外部文件和timm）====================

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
        local_extreme_out = self.local_max_pool(x)
        
        # 2. 聚合局部极值信息 (GAP)
        extreme_stats = self.global_avg_pool(local_extreme_out)
        
        # 3. 保留原有的全局平均信息
        avg_stats = self.global_avg_pool(x)
        
        # 4. FC 层计算权重
        extreme_weight = self.fc(extreme_stats)
        avg_weight = self.fc(avg_stats)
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
    def __init__(self, num_parts=2, crop_scale=0.6, img_size=448):
        super().__init__()
        self.num_parts = num_parts
        self.crop_scale = crop_scale
        self.img_size = img_size
    
    def forward(self, images, attention_maps):
        """
        根据注意力图裁剪图像区域
        
        Args:
            images: 输入图像 [B, C, H, W]
            attention_maps: 空间注意力图 [B, 1, H', W']
            
        Returns:
            cropped_images: 裁剪后的图像列表，每个 [B, C, img_size, img_size]
        """
        B, C, H, W = images.shape
        
        # 停止梯度，定位操作不影响主干梯度
        attention_maps = attention_maps.detach()
        
        cropped_images = []
        
        for part_idx in range(self.num_parts):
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
                flat_att = att_map.view(-1)
                k = max(1, int(0.1 * H * W))  # 前 10% 的激活区域
                
                # 为不同的 part 选择不同的区域
                offset = part_idx * k // self.num_parts
                topk_values, topk_indices = torch.topk(flat_att, k)
                
                # 选择该 part 对应的区域
                center_idx = topk_indices[min(offset, len(topk_indices)-1)]
                
                cy = center_idx // W
                cx = center_idx % W
                
                # 计算裁剪框大小（确保至少有最小尺寸）
                crop_h = max(int(H * self.crop_scale), 32)
                crop_w = max(int(W * self.crop_scale), 32)
                
                # 确保裁剪大小不超过图像大小
                crop_h = min(crop_h, H)
                crop_w = min(crop_w, W)
                
                # 计算裁剪框的边界
                y1 = max(0, cy - crop_h // 2)
                y2 = min(H, y1 + crop_h)
                x1 = max(0, cx - crop_w // 2)
                x2 = min(W, x1 + crop_w)
                
                # 调整边界确保大小一致且至少为1
                if y2 - y1 < crop_h:
                    y1 = max(0, y2 - crop_h)
                if x2 - x1 < crop_w:
                    x1 = max(0, x2 - crop_w)
                
                # 最终安全检查：确保裁剪区域至少为1x1
                y2 = max(y1 + 1, y2)
                x2 = max(x1 + 1, x2)
                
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
    def __init__(self, num_classes, stage_dims=None, fusion_dim=768):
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
    def __init__(self, num_classes, stage_dims=None, fusion_dim=768, num_parts=2):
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
        self.global_classifier = nn.Linear(cbp_output_dim, num_classes)
        self.local1_classifier = nn.Linear(cbp_output_dim, num_classes)
        self.local2_classifier = nn.Linear(cbp_output_dim, num_classes)
        
        # Feature-conditioned 动态权重预测网络（每张图一组权重）
        self.weight_mlp = nn.Sequential(
            nn.Linear(cbp_output_dim * 3, cbp_output_dim // 2, bias=False),
            nn.LayerNorm(cbp_output_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(cbp_output_dim // 2, 3)
        )
    
    def forward(self, features_list, return_attention=False):
        """前向传播"""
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
    
    def classify(self, global_features, local1_features, local2_features):
        """自适应融合分类（基于特征的动态权重）"""
        # 1. 计算三个分支的独立 logits
        logits_g = self.global_classifier(global_features)
        logits_l1 = self.local1_classifier(local1_features)
        logits_l2 = self.local2_classifier(local2_features)
        
        # 2. 根据三路特征预测每张图的权重
        fusion_vector = torch.cat([global_features, local1_features, local2_features], dim=1)
        weights_per_sample = F.softmax(self.weight_mlp(fusion_vector), dim=-1)  # [B, 3]
        
        # 3. 用 per-sample 权重融合 logits
        logits_stack = torch.stack([logits_g, logits_l1, logits_l2], dim=1)  # [B, 3, num_classes]
        final_logits = (weights_per_sample.unsqueeze(-1) * logits_stack).sum(dim=1)  # [B, num_classes]
        
        # 返回所有 logits
        return final_logits, logits_g, logits_l1, logits_l2

class MaxViTWithFPN(nn.Module):
    """DINOv3-AFM: 自适应融合模型 (Adaptive Fusion Model)
    
    通过可学习的权重实现全局和局部分支的自适应融合
    - 三个独立的分类头：全局、局部1、局部2
    - 自适应 Logits 融合：通过 Softmax 归一化的权重进行加权求和
    - 多任务损失：同时监督每个分支的训练
    """
    def __init__(self, base_model, num_classes, fusion_dim=768, use_timm=True, 
                 stage_dims=None, num_parts=2, img_size=448, use_mval=True):
        super().__init__()
        self.use_timm = use_timm
        self.use_mval = use_mval
        self.num_parts = num_parts
        self.img_size = img_size
        
        if use_timm:
            self.backbone = base_model
        else:
            self.stem = base_model.stem
            self.blocks = base_model.blocks
            self.stage_indices = [1, 2, 3]
        
        if use_mval:
            # MVAL 模式：使用 MVALClassifier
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
            # 单分支模式（兼容旧版）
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
            # 单分支模式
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
            # 使用注意力图裁剪区域
            cropped_images = self.attention_cropper(x, spatial_map)
            
            for part_idx in range(self.num_parts):
                # 提取局部特征
                local_features_list = self._forward_backbone(cropped_images[part_idx])
                
                # 计算局部特征
                local_features = self.mval_classifier.forward_local(
                    local_features_list, 
                    part_idx
                )
                
                all_features.append(local_features)
        
        # 3. 自适应融合分类
        global_features = all_features[0]
        local1_features = all_features[1]
        local2_features = all_features[2]
        
        # 4. 调用自适应融合分类器，获取所有 logits
        final_logits, logits_g, logits_l1, logits_l2 = self.mval_classifier.classify(
            global_features, local1_features, local2_features
        )
        
        # 返回所有 logits
        return final_logits, logits_g, logits_l1, logits_l2

# ==================== 模型定义结束 ====================
# 注意：使用 TorchScript 格式时，以上模型定义仅用于文档参考
# 实际加载时使用 torch.jit.load()，不需要重新定义模型结构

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


def load_model(model_path='../model/best_model_9793.pt'):
    """
    加载 DINOv3-AFM TorchScript 独立模型（完全不依赖 timm 和其他库）
    
    模型架构: DINOv3-AFM (自适应融合模型)
    - 三分支结构: 全局分支 + 2个局部分支
    - 输入尺寸: 448×448
    - 输出: (final_logits, logits_g, logits_l1, logits_l2)
    
    Args:
        model_path: TorchScript 模型文件路径（.pt 文件）
    
    Returns:
        model: 加载的完整模型（返回 4 个 logits）
        config: 配置信息
        device: 设备
    """
    config = {
      "num_classes": 152,
      "input_size": 448,
      "class_mapping": {
        "0": {
          "original_id": 164,
          "chinese_name": "紫叶竹节秋海棠（紫竹梅）",
          "english_name": "Tradescantia pallida"
        },
        "1": {
          "original_id": 165,
          "chinese_name": "龙牙草（仙鹤草）",
          "english_name": "Agrimonia eupatoria"
        },
        "2": {
          "original_id": 166,
          "chinese_name": "络石（风车茉莉）",
          "english_name": "Trachelospermum jasminoides"
        },
        "3": {
          "original_id": 167,
          "chinese_name": "湖北荚蒾",
          "english_name": "Eriocapitella hupehensis"
        },
        "4": {
          "original_id": 169,
          "chinese_name": "旱金莲",
          "english_name": "Tropaeolum majus"
        },
        "5": {
          "original_id": 171,
          "chinese_name": "白花雪果",
          "english_name": "Symphoricarpos albus"
        },
        "6": {
          "original_id": 172,
          "chinese_name": "吊兰",
          "english_name": "Chlorophytum comosum"
        },
        "7": {
          "original_id": 173,
          "chinese_name": "啤酒花",
          "english_name": "Humulus lupulus"
        },
        "8": {
          "original_id": 1734,
          "chinese_name": "欧鼠李",
          "english_name": "Rhamnus alaternus"
        },
        "9": {
          "original_id": 174,
          "chinese_name": "白景天",
          "english_name": "Sedum album"
        },
        "10": {
          "original_id": 1743,
          "chinese_name": "欧楂",
          "english_name": "Cydonia oblonga"
        },
        "11": {
          "original_id": 1747,
          "chinese_name": "苹果薄荷",
          "english_name": "Mentha suaveolens"
        },
        "12": {
          "original_id": 1749,
          "chinese_name": "北美鹅掌楸（郁金香树）",
          "english_name": "Liriodendron tulipifera"
        },
        "13": {
          "original_id": 1750,
          "chinese_name": "欧洲梨",
          "english_name": "Pyrus communis"
        },
        "14": {
          "original_id": 1751,
          "chinese_name": "欧洲椴（阔叶椴）",
          "english_name": "Tilia platyphyllos"
        },
        "15": {
          "original_id": 1759,
          "chinese_name": "香桃木",
          "english_name": "Myrtus communis"
        },
        "16": {
          "original_id": 176,
          "chinese_name": "忍冬（金银花）",
          "english_name": "Lonicera japonica"
        },
        "17": {
          "original_id": 1765,
          "chinese_name": "欧洲赤松",
          "english_name": "Pinus sylvestris"
        },
        "18": {
          "original_id": 177,
          "chinese_name": "紫花老鹳草",
          "english_name": "Geranium purpureum"
        },
        "19": {
          "original_id": 1770,
          "chinese_name": "香龙血树（巴西木）",
          "english_name": "Dracaena fragrans"
        },
        "20": {
          "original_id": 1772,
          "chinese_name": "水飞蓟",
          "english_name": "Silybum marianum"
        },
        "21": {
          "original_id": 1774,
          "chinese_name": "栾树",
          "english_name": "Koelreuteria paniculata"
        },
        "22": {
          "original_id": 1776,
          "chinese_name": "欧洲山杨（垂枝桦）",
          "english_name": "Betula pendula"
        },
        "23": {
          "original_id": 1777,
          "chinese_name": "日本木瓜（倭海棠）",
          "english_name": "Chaenomeles japonica"
        },
        "24": {
          "original_id": 178,
          "chinese_name": "榆叶黑莓",
          "english_name": "Rubus ulmifolius"
        },
        "25": {
          "original_id": 1780,
          "chinese_name": "宽叶山黧豆（香豌豆）",
          "english_name": "Lathyrus latifolius"
        },
        "26": {
          "original_id": 1784,
          "chinese_name": "打碗花（篱打碗花）",
          "english_name": "Calystegia sepium"
        },
        "27": {
          "original_id": 1785,
          "chinese_name": "龙舌兰",
          "english_name": "Agave americana"
        },
        "28": {
          "original_id": 1786,
          "chinese_name": "欧洲云杉（挪威云杉）",
          "english_name": "Picea abies"
        },
        "29": {
          "original_id": 1789,
          "chinese_name": "白柳",
          "english_name": "Salix alba"
        },
        "30": {
          "original_id": 179,
          "chinese_name": "蓝铃花",
          "english_name": "Hyacinthoides non-scripta"
        },
        "31": {
          "original_id": 1796,
          "chinese_name": "红花接骨木",
          "english_name": "Sambucus racemosa"
        },
        "32": {
          "original_id": 1797,
          "chinese_name": "黄杨",
          "english_name": "Buxus sempervirens"
        },
        "33": {
          "original_id": 180,
          "chinese_name": "熊葱（野蒜）",
          "english_name": "Allium ursinum"
        },
        "34": {
          "original_id": 1801,
          "chinese_name": "斑点蓼",
          "english_name": "Persicaria maculosa"
        },
        "35": {
          "original_id": 1805,
          "chinese_name": "留兰香（绿薄荷）",
          "english_name": "Mentha spicata"
        },
        "36": {
          "original_id": 1806,
          "chinese_name": "女贞（大叶女贞）",
          "english_name": "Ligustrum lucidum"
        },
        "37": {
          "original_id": 1808,
          "chinese_name": "泽珍珠菜",
          "english_name": "Lysimachia vulgaris"
        },
        "38": {
          "original_id": 1818,
          "chinese_name": "野甘蓝（花椰菜祖先）",
          "english_name": "Brassica oleracea"
        },
        "39": {
          "original_id": 1827,
          "chinese_name": "晚花稠李",
          "english_name": "Prunus serotina"
        },
        "40": {
          "original_id": 183,
          "chinese_name": "林生水苏",
          "english_name": "Stachys sylvatica"
        },
        "41": {
          "original_id": 1833,
          "chinese_name": "多叶羽扇豆（鲁冰花）",
          "english_name": "Lupinus polyphyllus"
        },
        "42": {
          "original_id": 184,
          "chinese_name": "马铃薯（阳芋）",
          "english_name": "Solanum tuberosum"
        },
        "43": {
          "original_id": 185,
          "chinese_name": "玫瑰",
          "english_name": "Rosa rugosa"
        },
        "44": {
          "original_id": 186,
          "chinese_name": "紫花红门兰",
          "english_name": "Orchis purpurea"
        },
        "45": {
          "original_id": 188,
          "chinese_name": "欧洲忍冬",
          "english_name": "Lonicera xylosteum"
        },
        "46": {
          "original_id": 189,
          "chinese_name": "柠檬",
          "english_name": "Citrus × limon"
        },
        "47": {
          "original_id": 190,
          "chinese_name": "血色老鹳草",
          "english_name": "Geranium sanguineum"
        },
        "48": {
          "original_id": 192,
          "chinese_name": "叶子花（三角梅）",
          "english_name": "Bougainvillea spectabilis"
        },
        "49": {
          "original_id": 193,
          "chinese_name": "大麦",
          "english_name": "Hordeum vulgare"
        },
        "50": {
          "original_id": 194,
          "chinese_name": "撒尔维亚叶岩蔷薇",
          "english_name": "Cistus salviifolius"
        },
        "51": {
          "original_id": 195,
          "chinese_name": "罗勒",
          "english_name": "Ocimum basilicum"
        },
        "52": {
          "original_id": 197,
          "chinese_name": "白毛岩蔷薇",
          "english_name": "Cistus albidus"
        },
        "53": {
          "original_id": 198,
          "chinese_name": "喉管草",
          "english_name": "Campanula trachelium"
        },
        "54": {
          "original_id": 199,
          "chinese_name": "欧石楠",
          "english_name": "Calluna vulgaris"
        },
        "55": {
          "original_id": 200,
          "chinese_name": "滨菊",
          "english_name": "Leucanthemum vulgare"
        },
        "56": {
          "original_id": 201,
          "chinese_name": "续随子",
          "english_name": "Euphorbia lathyris"
        },
        "57": {
          "original_id": 202,
          "chinese_name": "荠菜",
          "english_name": "Capsella bursa-pastoris"
        },
        "58": {
          "original_id": 203,
          "chinese_name": "日本小檗（红叶小檗）",
          "english_name": "Berberis thunbergii"
        },
        "59": {
          "original_id": 204,
          "chinese_name": "洋水仙（黄水仙）",
          "english_name": "Narcissus pseudonarcissus"
        },
        "60": {
          "original_id": 205,
          "chinese_name": "甜菜",
          "english_name": "Beta vulgaris"
        },
        "61": {
          "original_id": 206,
          "chinese_name": "黑毛蕊花",
          "english_name": "Verbascum nigrum"
        },
        "62": {
          "original_id": 207,
          "chinese_name": "苹果",
          "english_name": "Malus domestica"
        },
        "63": {
          "original_id": 208,
          "chinese_name": "橙黄花亚菊",
          "english_name": "Pilosella aurantiaca"
        },
        "64": {
          "original_id": 209,
          "chinese_name": "酢浆草（酸味草）",
          "english_name": "Oxalis corniculata"
        },
        "65": {
          "original_id": 210,
          "chinese_name": "白花矾根（墨西哥橘）",
          "english_name": "Choisya ternata"
        },
        "66": {
          "original_id": 211,
          "chinese_name": "欧洲接骨木",
          "english_name": "Sambucus ebulus"
        },
        "67": {
          "original_id": 212,
          "chinese_name": "小老鹳草",
          "english_name": "Geranium pusillum"
        },
        "68": {
          "original_id": 213,
          "chinese_name": "大叶黄杨",
          "english_name": "Euonymus japonicus"
        },
        "69": {
          "original_id": 214,
          "chinese_name": "林地老鹳草",
          "english_name": "Geranium sylvaticum"
        },
        "70": {
          "original_id": 215,
          "chinese_name": "酸橙（苦橙）",
          "english_name": "Citrus × aurantium"
        },
        "71": {
          "original_id": 216,
          "chinese_name": "母菊（洋甘菊）",
          "english_name": "Matricaria chamomilla"
        },
        "72": {
          "original_id": 217,
          "chinese_name": "伤口花",
          "english_name": "Anthyllis vulneraria"
        },
        "73": {
          "original_id": 218,
          "chinese_name": "山矢车菊",
          "english_name": "Centaurea montana"
        },
        "74": {
          "original_id": 220,
          "chinese_name": "盔瓣秋海棠",
          "english_name": "Begonia cucullata"
        },
        "75": {
          "original_id": 221,
          "chinese_name": "海滨千里光",
          "english_name": "Jacobaea maritima"
        },
        "76": {
          "original_id": 222,
          "chinese_name": "泽漆（五朵云）",
          "english_name": "Euphorbia helioscopia"
        },
        "77": {
          "original_id": 223,
          "chinese_name": "草地老鹳草",
          "english_name": "Geranium pratense"
        },
        "78": {
          "original_id": 224,
          "chinese_name": "三色堇",
          "english_name": "Viola tricolor"
        },
        "79": {
          "original_id": 225,
          "chinese_name": "库珀冰叶日中花",
          "english_name": "Delosperma cooperi"
        },
        "80": {
          "original_id": 226,
          "chinese_name": "吊竹梅（斑叶鸭跖草）",
          "english_name": "Tradescantia zebrina"
        },
        "81": {
          "original_id": 227,
          "chinese_name": "除虫菊",
          "english_name": "Tanacetum parthenium"
        },
        "82": {
          "original_id": 228,
          "chinese_name": "香花芥",
          "english_name": "Hesperis matronalis"
        },
        "83": {
          "original_id": 229,
          "chinese_name": "缬草（药用缬草）",
          "english_name": "Valeriana officinalis"
        },
        "84": {
          "original_id": 230,
          "chinese_name": "木瓜海棠（皱皮木瓜）",
          "english_name": "Chaenomeles speciosa"
        },
        "85": {
          "original_id": 231,
          "chinese_name": "假叶树（刺叶树）",
          "english_name": "Ruscus aculeatus"
        },
        "86": {
          "original_id": 232,
          "chinese_name": "细叶还阳参",
          "english_name": "Crepis capillaris"
        },
        "87": {
          "original_id": 233,
          "chinese_name": "绵毛水苏（羊耳朵草）",
          "english_name": "Stachys byzantina"
        },
        "88": {
          "original_id": 234,
          "chinese_name": "四裂荆芥",
          "english_name": "Galeopsis tetrahit"
        },
        "89": {
          "original_id": 235,
          "chinese_name": "普通千里光",
          "english_name": "Senecio vulgaris"
        },
        "90": {
          "original_id": 236,
          "chinese_name": "皱叶酸模",
          "english_name": "Rumex crispus"
        },
        "91": {
          "original_id": 237,
          "chinese_name": "猪殃殃（钝叶拉拉藤）",
          "english_name": "Galium mollugo"
        },
        "92": {
          "original_id": 238,
          "chinese_name": "杏叶大戟",
          "english_name": "Euphorbia amygdaloides"
        },
        "93": {
          "original_id": 239,
          "chinese_name": "斑叶掌裂兰",
          "english_name": "Dactylorhiza maculata"
        },
        "94": {
          "original_id": 240,
          "chinese_name": "欧洲百合",
          "english_name": "Lilium martagon"
        },
        "95": {
          "original_id": 241,
          "chinese_name": "金光菊（黑心菊）",
          "english_name": "Rudbeckia fulgida"
        },
        "96": {
          "original_id": 242,
          "chinese_name": "岩生脐草",
          "english_name": "Umbilicus rupestris"
        },
        "97": {
          "original_id": 243,
          "chinese_name": "猫儿菊",
          "english_name": "Hypochaeris radicata"
        },
        "98": {
          "original_id": 244,
          "chinese_name": "勋章菊",
          "english_name": "Gazania rigens"
        },
        "99": {
          "original_id": 245,
          "chinese_name": "广布野豌豆",
          "english_name": "Vicia cracca"
        }
      },
      "input_size": 448,
      "mean": [
        0.485,
        0.456,
        0.406
      ],
      "std": [
        0.229,
        0.224,
        0.225
      ]
    }
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 加载 TorchScript 模型（完全独立，不依赖 timm）
    print(f"正在加载 TorchScript 模型: {model_path}")
    
    try:
        # 使用 torch.jit.load 加载 TorchScript 模型
        model = torch.jit.load(model_path, map_location=device)
        model.eval()
        
        print("✓ TorchScript 模型加载成功")
        print(f"  - 模型类型: DINOv3-AFM (自适应融合模型)")
        print(f"  - 输入尺寸: {config['input_size']}×{config['input_size']}")
        print(f"  - 类别数: {config['num_classes']}")
        print(f"  - 设备: {device}")
        print(f"  - ✓ 完全独立，不依赖 timm 和其他外部库！")
        
    except Exception as e:
        print(f"✗ 加载 TorchScript 模型失败: {e}")
        print("\n尝试加载旧格式的模型（需要 timm）...")
        
        # 回退到旧的加载方式（如果用户还在使用旧的 .pth 文件）
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        
        if 'model' in checkpoint:
            model = checkpoint['model']
            print("✓ 旧格式模型加载成功（需要 timm）")
        else:
            raise ValueError("无法加载模型，请重新运行 export_standalone_model.py 导出模型")
        
        model.to(device)
        model.eval()
    
    return model, config, device

def predict_image(image_path, top_k=5, use_tta=True):
    """
    预测单张图片
    
    Args:
        image_path: 图片路径
        top_k: 返回 top k 个预测结果
        use_tta: 是否使用测试时增强（TTA），默认开启
    """
    model, config, device = load_model()
    
    # 预处理（使用 448×448 输入尺寸）
    transform = transforms.Compose([
        transforms.Resize(512),
        transforms.CenterCrop(448),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # 创建 TTA 增强器
    if use_tta:
        tta_augmenter = TestTimeAugmentation(
            use_hflip=True,   # 水平翻转
            use_vflip=True,   # 垂直翻转
            use_rotate=False  # 旋转增强
        )
    
    with torch.no_grad():
        # 使用 TTA 或普通预测
        if use_tta:
            outputs = tta_augmenter(model, image_tensor)
        else:
            # 模型返回 4 个输出，只使用 final_logits
            final_logits, _, _, _ = model(image_tensor)
            outputs = final_logits
        
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        topk_probs, topk_indices = torch.topk(probabilities, top_k)
        
        results = []
        for i in range(top_k):
            internal_id = topk_indices[i].item()
            confidence = topk_probs[i].item()
            
            if str(internal_id) in config['class_mapping']:
                class_info = config['class_mapping'][str(internal_id)]
                results.append({
                    'rank': i+1,
                    'class_id': class_info['original_id'],
                    'chinese_name': class_info['chinese_name'],
                    'english_name': class_info['english_name'],
                    'confidence': confidence
                })
        
        return results

def batch_predict(test_dir, output_path, use_tta=True):
    """
    批量预测
    
    Args:
        test_dir: 测试图片文件夹
        output_path: 输出 CSV 文件路径
        use_tta: 是否使用 TTA（默认开启，提升 1-2% 准确率）
    """
    model, config, device = load_model()
    
    # 创建 TTA 增强器
    if use_tta:
        tta_augmenter = TestTimeAugmentation(
            use_hflip=True,   # 水平翻转
            use_vflip=True,   # 垂直翻转
            use_rotate=False  # 旋转增强
        )
        print(f"✓ TTA 已启用 (增强数: {tta_augmenter.num_augments}x)")
    else:
        tta_augmenter = None
        print("✓ TTA 未启用")
    
    # 预处理（使用 448×448 输入尺寸）
    transform = transforms.Compose([
        transforms.Resize(512),
        transforms.CenterCrop(448),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    results = []
    image_files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg','.bmp', '.gif', '.webp'))]
    
    print(f"开始预测 {len(image_files)} 张图片...")
    
    for idx, image_file in enumerate(image_files, 1):
        image_path = os.path.join(test_dir, image_file)
        
        # 加载图片
        image = Image.open(image_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # 预测
        with torch.no_grad():
            if use_tta:
                outputs = tta_augmenter(model, image_tensor)
            else:
                # 模型返回 4 个输出，只使用 final_logits
                final_logits, _, _, _ = model(image_tensor)
                outputs = final_logits
            
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, predicted_class = torch.max(probabilities, 0)
            
            internal_id = predicted_class.item()
            if str(internal_id) in config['class_mapping']:
                class_info = config['class_mapping'][str(internal_id)]
                results.append({
                    'filename': image_file,
                    'category_id': class_info['original_id'],
                    'confidence': confidence.item()
                })
        
        # 显示进度
        if idx % 100 == 0:
            print(f"已完成: {idx}/{len(image_files)}")
    
    # 保存结果
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"✓ 预测完成！结果已保存到: {output_path}")
    print(f"✓ 平均置信度: {df['confidence'].mean():.4f}")
    return df

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("用法: python predict.py <测试集文件夹> <输出路径> [--no-tta]")
        print("示例: python predict.py ../test ../result.csv")
        print("      python predict.py ../test ../result.csv --no-tta  # 不使用 TTA")
        sys.exit(1)
    
    test_dir = sys.argv[1]
    output_path = sys.argv[2]
    
    # 检查是否禁用 TTA
    use_tta = True
    if len(sys.argv) > 3 and sys.argv[3] == '--no-tta':
        use_tta = False
    
    print("="*60)
    print("🌸 花卉分类预测系统")
    print("="*60)
    print(f"测试集路径: {test_dir}")
    print(f"输出路径: {output_path}")
    print(f"TTA 状态: {'启用' if use_tta else '禁用'}")
    print("="*60)
    
    batch_predict(test_dir, output_path, use_tta=use_tta)
