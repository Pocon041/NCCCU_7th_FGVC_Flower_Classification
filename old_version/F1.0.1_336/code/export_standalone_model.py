r"""
将 DINOv3-AFM (自适应融合模型) 导出为独立的 PyTorch 模型
导出后的模型不依赖 timm 库

适用于: d:/Final/F1.0/code 训练的模型

支持的架构特性:
- CBAM (Convolutional Block Attention Module) with ELA
- AttentionCropper (注意力引导的区域裁剪)
- CompactBilinearPooling (CBP)
- 三分支自适应融合 (全局 + 局部1 + 局部2)
- Weight MLP (每个样本动态计算融合权重)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

# ==================== 内嵌模型定义（不依赖外部文件）====================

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
    """极值局部通道注意力模块 (Extreme Local Channel Attention)"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.local_max_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        local_extreme_out = self.local_max_pool(x)
        extreme_stats = self.global_avg_pool(local_extreme_out)
        avg_stats = self.global_avg_pool(x)
        extreme_weight = self.fc(extreme_stats)
        avg_weight = self.fc(avg_stats)
        combined_weight = extreme_weight + avg_weight
        weight_map = self.sigmoid(combined_weight)
        return x * weight_map


class SpatialAttention(nn.Module):
    """CBAM 空间注意力模块（改进版）"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
        nn.init.xavier_uniform_(self.conv.weight, gain=0.1)
    
    def forward(self, x, return_attention_map=False, return_raw_logits=False):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        logits = self.conv(out)
        
        mean = logits.mean(dim=(2, 3), keepdim=True)
        std = logits.std(dim=(2, 3), keepdim=True) + 1e-6
        normalized_logits = (logits - mean) / std
        scaled_logits = normalized_logits * 2.0
        attention_map = self.sigmoid(scaled_logits)
        
        if return_attention_map:
            if return_raw_logits:
                return x * attention_map, attention_map, scaled_logits
            else:
                return x * attention_map, attention_map
        return x * attention_map


class CBAM(nn.Module):
    """卷积块注意力模块（Convolutional Block Attention Module）"""
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ExtremeLocalChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x, return_attention_map=False, return_raw_logits=False):
        x = self.channel_attention(x)
        if return_attention_map:
            if return_raw_logits:
                x, spatial_map, spatial_logits = self.spatial_attention(
                    x, return_attention_map=True, return_raw_logits=True
                )
                return x, spatial_map, spatial_logits
            else:
                x, spatial_map = self.spatial_attention(x, return_attention_map=True)
                return x, spatial_map
        x = self.spatial_attention(x)
        return x


class AttentionCropper(nn.Module):
    """注意力引导的区域裁剪模块（TorchScript 兼容版本）
    
    使用 grid_sample 实现可微分裁剪，避免坐标固化问题
    """
    def __init__(self, num_parts=2, crop_scale=0.6, img_size=336):
        super().__init__()
        self.num_parts = num_parts
        self.crop_scale = crop_scale
        self.img_size = img_size
        # 预定义不同 part 的裁剪尺度
        self.register_buffer('crop_scales', torch.tensor([0.6, 0.4]))
    
    def forward(self, images, attention_maps, crop_scales=None, attention_logits=None):
        B, C, H, W = images.shape
        
        attention_maps = attention_maps.detach()
        
        # 上采样注意力图到图像尺寸
        attention_upsampled = F.interpolate(
            attention_maps, 
            size=(H, W), 
            mode='bilinear', 
            align_corners=False
        )  # [B, 1, H, W]
        
        cropped_images = []
        
        for part_idx in range(self.num_parts):
            # 获取当前 part 的裁剪尺度
            if part_idx == 0:
                scale = 0.6
            else:
                scale = 0.4
            
            # 使用注意力加权计算中心点（纯张量操作）
            att = attention_upsampled[:, 0, :, :]  # [B, H, W]
            
            # 对于不同的 part，使用不同的注意力处理
            if part_idx == 0:
                # 第一个 part: 使用原始注意力
                att_weights = att
            else:
                # 第二个 part: 使用反转的注意力，关注次要区域
                att_weights = 1.0 - att + 0.1  # 避免全零
            
            # 归一化注意力权重
            att_weights = att_weights / (att_weights.sum(dim=(1, 2), keepdim=True) + 1e-8)
            
            # 创建坐标网格
            y_coords = torch.arange(H, device=images.device, dtype=images.dtype).view(1, H, 1).expand(B, H, W)
            x_coords = torch.arange(W, device=images.device, dtype=images.dtype).view(1, 1, W).expand(B, H, W)
            
            # 计算加权中心
            cy = (att_weights * y_coords).sum(dim=(1, 2))  # [B]
            cx = (att_weights * x_coords).sum(dim=(1, 2))  # [B]
            
            # 计算裁剪尺寸
            crop_h = H * scale
            crop_w = W * scale
            
            # 使用 grid_sample 进行裁剪
            # 将中心坐标归一化到 [-1, 1]
            cy_norm = (cy / (H - 1)) * 2 - 1  # [B]
            cx_norm = (cx / (W - 1)) * 2 - 1  # [B]
            
            # 创建采样网格
            # 目标网格大小
            out_h = self.img_size
            out_w = self.img_size
            
            # 计算采样范围
            half_h = scale
            half_w = scale
            
            # 创建标准网格 [-1, 1]
            theta = torch.zeros(B, 2, 3, device=images.device, dtype=images.dtype)
            theta[:, 0, 0] = half_w  # x 缩放
            theta[:, 1, 1] = half_h  # y 缩放
            theta[:, 0, 2] = cx_norm  # x 平移
            theta[:, 1, 2] = cy_norm  # y 平移
            
            # 生成采样网格
            grid = F.affine_grid(theta, [B, C, out_h, out_w], align_corners=False)
            
            # 采样
            cropped = F.grid_sample(images, grid, mode='bilinear', padding_mode='border', align_corners=False)
            
            cropped_images.append(cropped)
        
        return cropped_images


class CompactBilinearPooling(nn.Module):
    """紧凑双线性池化（Compact Bilinear Pooling）"""
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        self.proj1 = nn.Linear(input_dim, output_dim)
        self.proj2 = nn.Linear(input_dim, output_dim)
        
        self.bn = nn.BatchNorm1d(output_dim)
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        proj1 = self.proj1(x)
        proj2 = self.proj2(x)
        bilinear = proj1 * proj2
        bilinear = torch.sign(bilinear) * torch.sqrt(torch.abs(bilinear) + 1e-12)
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


class MVALClassifier(nn.Module):
    """自适应融合分类器 (Adaptive Fusion Classifier for MVAL)
    
    通过可学习的 MLP 对每个样本的全局和局部分支的 logits 进行自适应融合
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
        
        self.cbam_modules = nn.ModuleList([
            CBAM(dim, reduction=16) for dim in self.stage_dims
        ])
        
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, fusion_dim),
                nn.LayerNorm(fusion_dim),
                nn.GELU(),
                nn.Dropout(0.2)
            ) for dim in self.stage_dims
        ])

        total_dim = fusion_dim * self.num_stages
        cbp_output_dim = 1024
        self.global_cbp = CompactBilinearPooling(total_dim, cbp_output_dim)

        self.local_cbp_layers = nn.ModuleList([
            CompactBilinearPooling(total_dim, cbp_output_dim) 
            for _ in range(num_parts)
        ])
        
        self.global_classifier = nn.Linear(cbp_output_dim, num_classes)
        self.local1_classifier = nn.Linear(cbp_output_dim, num_classes)
        self.local2_classifier = nn.Linear(cbp_output_dim, num_classes)

        # Weight MLP: 根据样本特征动态计算融合权重
        self.weight_mlp = nn.Sequential(
            nn.Linear(cbp_output_dim * 3, cbp_output_dim // 2, bias=False),
            nn.LayerNorm(cbp_output_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(cbp_output_dim // 2, 3)
        )
    
    def forward(self, features_list, return_attention=False, return_raw_logits=False):
        projected_features = []
        spatial_map = None
        spatial_logits = None
        
        for i, feat in enumerate(features_list):
            if i == len(features_list) - 1 and return_attention:
                if return_raw_logits:
                    feat_cbam, spatial_map, spatial_logits = self.cbam_modules[i](
                        feat, return_attention_map=True, return_raw_logits=True
                    )
                else:
                    feat_cbam, spatial_map = self.cbam_modules[i](feat, return_attention_map=True)
            else:
                feat_cbam = self.cbam_modules[i](feat)
            
            pooled = F.adaptive_avg_pool2d(feat_cbam, 1).flatten(1)
            proj = self.projections[i](pooled)
            projected_features.append(proj)
        
        fused = torch.cat(projected_features, dim=1)
        
        if return_attention:
            if return_raw_logits:
                return fused, spatial_map, spatial_logits
            else:
                return fused, spatial_map
        return fused
    
    def forward_global(self, features_list):
        fused = self.forward(features_list, return_attention=False)
        global_features = self.global_cbp(fused)
        return global_features
    
    def forward_local(self, features_list, part_idx):
        fused = self.forward(features_list, return_attention=False)
        local_features = self.local_cbp_layers[part_idx](fused)
        return local_features
    
    def classify(self, global_features, local1_features, local2_features, return_features=False):
        logits_g = self.global_classifier(global_features)
        logits_l1 = self.local1_classifier(local1_features)
        logits_l2 = self.local2_classifier(local2_features)
        
        # 使用 Weight MLP 计算每个样本的融合权重
        fusion_vector = torch.cat([global_features, local1_features, local2_features], dim=1)
        weights_per_sample = F.softmax(self.weight_mlp(fusion_vector), dim=-1)
        
        logits_stack = torch.stack([logits_g, logits_l1, logits_l2], dim=1)
        final_logits = (weights_per_sample.unsqueeze(-1) * logits_stack).sum(dim=1)
        
        if return_features:
            weights_for_return = weights_per_sample.mean(dim=0)
            return final_logits, logits_g, logits_l1, logits_l2, (global_features, local1_features, local2_features, weights_for_return)
        return final_logits, logits_g, logits_l1, logits_l2


class MaxViTWithFPN(nn.Module):
    """DINOv3-AFM: 自适应融合模型 (Adaptive Fusion Model)"""
    def __init__(self, base_model, num_classes, fusion_dim=768, use_timm=True, 
                 stage_dims=None, num_parts=2, img_size=336, use_mval=True):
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
        
        if use_mval:
            self.mval_classifier = MVALClassifier(
                num_classes, 
                stage_dims=stage_dims, 
                fusion_dim=fusion_dim,
                num_parts=num_parts
            )
            self.attention_cropper = AttentionCropper(
                num_parts=num_parts,
                crop_scale=0.6,
                img_size=img_size
            )
    
    def _forward_backbone(self, x):
        if self.use_timm:
            all_features = self.backbone(x)
            features_list = all_features[-3:]
            return features_list
        else:
            return [x, x, x]
    
    def forward(self, x):
        if not self.use_mval:
            features_list = self._forward_backbone(x)
            return self.fpn_classifier(features_list)
        
        # === 多视图注意力学习 (MVAL) 模式 ===
        global_features_list = self._forward_backbone(x)
        
        # 推理时不需要 raw_logits
        _, spatial_map = self.mval_classifier.forward(
            global_features_list, 
            return_attention=True
        )
        
        global_features = self.mval_classifier.forward_global(global_features_list)
        all_features = [global_features]
        
        crop_scales = [0.6, 0.4]
        cropped_images = self.attention_cropper(x, spatial_map, crop_scales=crop_scales)
        
        for part_idx in range(self.num_parts):
            local_features_list = self._forward_backbone(cropped_images[part_idx])
            local_features = self.mval_classifier.forward_local(local_features_list, part_idx)
            all_features.append(local_features)
        
        global_features = all_features[0]
        local1_features = all_features[1]
        local2_features = all_features[2]
        
        final_logits, logits_g, logits_l1, logits_l2 = self.mval_classifier.classify(
            global_features, local1_features, local2_features
        )
        
        return final_logits, logits_g, logits_l1, logits_l2


# ==================== 模型定义结束 ====================

device = "cuda" if torch.cuda.is_available() else "cpu"


def export_model(checkpoint_path, output_path, num_classes=None, img_size=336, fusion_dim=768):
    """
    导出模型为独立版本
    
    Args:
        checkpoint_path: 训练好的模型检查点
        output_path: 导出路径
        num_classes: 类别数
        img_size: 输入图像尺寸
        fusion_dim: 融合维度
    """
    print("="*60)
    print("导出独立模型（不依赖 timm）")
    print("="*60)
    
    # 1. 检查 checkpoint 结构
    print("\n[1/5] 检查 checkpoint 结构...")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    if 'model_state_dict' in checkpoint:
        state_dict_for_check = checkpoint['model_state_dict']
        print("  Checkpoint 类型: 训练检查点 (包含 model_state_dict)")
    elif 'state_dict' in checkpoint:
        state_dict_for_check = checkpoint['state_dict']
        print("  Checkpoint 类型: 训练检查点 (包含 state_dict)")
    else:
        state_dict_for_check = checkpoint
        print("  Checkpoint 类型: 直接的 state_dict")
    
    all_keys = list(state_dict_for_check.keys())
    print(f"  模型参数总数: {len(all_keys)}")
    print(f"  前5个键: {all_keys[:5]}")
    print(f"  后5个键: {all_keys[-5:]}")
    
    # 自动检测类别数
    if num_classes is None:
        for key in ['mval_classifier.global_classifier.weight', 
                    'fpn_classifier.classifier.5.weight', 
                    'classifier.weight', 'fc.weight', 'head.weight']:
            if key in state_dict_for_check:
                num_classes = state_dict_for_check[key].shape[0]
                print(f"\n  自动检测到类别数: {num_classes} (从 {key} 推断)")
                break
        
        if num_classes is None:
            num_classes = 152
            print(f"\n  无法自动检测类别数，使用默认值: {num_classes}")
    else:
        print(f"\n使用指定的类别数: {num_classes}")
    
    # 2. 加载 timm backbone
    print("\n[2/5] 加载 timm backbone...")
    try:
        base_model = timm.create_model(
            'timm/vit_base_patch16_dinov3.lvd1689m',
            pretrained=False,
            features_only=True,
            img_size=img_size
        )
        stage_dims = [768, 768, 768]
        print(f"  使用 DINOv3-Base backbone (img_size={img_size})")
    except Exception as e:
        print(f"  DINOv3 加载失败: {e}")
        raise
    
    # 3. 创建完整模型
    print("[3/5] 创建完整模型 (DINOv3-AFM)...")
    model = MaxViTWithFPN(
        base_model, 
        num_classes, 
        fusion_dim=fusion_dim, 
        use_timm=True, 
        stage_dims=stage_dims,
        num_parts=2,
        img_size=img_size,
        use_mval=True
    )
    print("  启用 MVAL 模式 (三分支自适应融合 + Weight MLP)")
    
    # 4. 加载训练权重
    print("[4/5] 加载训练权重...")
    
    state_dict = None
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        print("  使用键: 'model_state_dict'")
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        print("  使用键: 'state_dict'")
    else:
        state_dict = checkpoint
    
    try:
        model.load_state_dict(state_dict)
        print("  权重加载成功")
    except Exception as e:
        print(f"  权重加载失败: {e}")
        print("\n尝试使用 strict=False 加载...")
        model.load_state_dict(state_dict, strict=False)
        print("  部分权重加载成功")
    
    model.eval()
    
    # 5. 导出 TorchScript 模型
    print("\n[5/5] 导出 TorchScript 模型（完全独立，不依赖 timm）...")
    
    import os
    
    model = model.to(device)
    example_input = torch.randn(1, 3, img_size, img_size).to(device)
    
    print("  正在 trace 模型...")
    print(f"  设备: {device}")
    model.eval()
    
    with torch.no_grad():
        traced_model = torch.jit.trace(model, example_input, strict=False)
    
    # 保存模型和配置
    traced_path = output_path.replace('.pth', '_traced.pt')
    torch.jit.save(traced_model, traced_path)
    
    config_path = output_path.replace('.pth', '_config.pth')
    torch.save({
        'num_classes': num_classes,
        'model_name': 'DINOv3-AFM (Adaptive Fusion Model)',
        'architecture': 'DINOv3-Base + MVAL + CBAM(ELA) + CBP + Weight MLP',
        'stage_dims': stage_dims,
        'fusion_dim': fusion_dim,
        'num_parts': 2,
        'img_size': img_size,
        'features': [
            '三分支自适应融合 (全局 + 局部1 + 局部2)',
            'Weight MLP 动态权重计算',
            'CBAM 注意力机制 (ELA)',
            '紧凑双线性池化 (CBP)',
            '注意力引导的区域裁剪'
        ]
    }, config_path)
    
    traced_size_mb = os.path.getsize(traced_path) / 1024 / 1024
    print(f"\n{'='*60}")
    print("模型导出成功!")
    print(f"{'='*60}")
    print(f"  TorchScript 模型: {traced_path}")
    print(f"  配置文件: {config_path}")
    print(f"  模型大小: {traced_size_mb:.2f} MB")
    print(f"  类别数: {num_classes}")
    print(f"  输入尺寸: {img_size}x{img_size}")
    print(f"\n导出的模型完全独立，不依赖 timm!")
    print(f"\nDINOv3-AFM 架构特性:")
    print(f"  - 三分支自适应融合 (全局 + 局部1 + 局部2)")
    print(f"  - Weight MLP 动态权重计算")
    print(f"  - CBAM 注意力机制 with ELA")
    print(f"  - 紧凑双线性池化 (CBP)")
    print(f"  - 注意力引导的区域裁剪")
    print(f"\n使用方法:")
    print(f"  model = torch.jit.load('{traced_path}')")
    print(f"  model.eval()")
    print(f"  # 模型返回 4 个输出 (final_logits, logits_g, logits_l1, logits_l2)")
    print(f"  # 推理时只使用 final_logits")
    print(f"{'='*60}\n")
    
    return model


if __name__ == '__main__':
    import os
    import sys
    
    # 默认配置
    checkpoint_path = '../model/F1.0.1_best_336_9759.pth'
    output_path = '../model/AFM_standalone_9759.pth'
    num_classes = None  # 自动检测
    img_size = 336
    fusion_dim = 768
    
    # 支持命令行参数
    if len(sys.argv) >= 2:
        checkpoint_path = sys.argv[1]
    if len(sys.argv) >= 3:
        output_path = sys.argv[2]
    if len(sys.argv) >= 4:
        num_classes = int(sys.argv[3])
    if len(sys.argv) >= 5:
        img_size = int(sys.argv[4])
    
    if not os.path.exists(checkpoint_path):
        print(f"错误: 找不到模型文件 {checkpoint_path}")
        print("请先训练模型!")
        print("\n用法:")
        print("  python export_standalone_model.py [checkpoint_path] [output_path] [num_classes] [img_size]")
        print("  示例: python export_standalone_model.py ../model/best_model.pth ../model/standalone.pth 152 336")
    else:
        export_model(checkpoint_path, output_path, num_classes=num_classes, img_size=img_size, fusion_dim=fusion_dim)
