"""
将 DINOv3-AFM (自适应融合模型) 导出为独立的 PyTorch 模型
导出后的模型不依赖 timm 库

支持的架构特性:
- CBAM (Convolutional Block Attention Module) with ELA
- AttentionCropper (注意力引导的区域裁剪)
- CompactBilinearPooling (CBP)
- 三分支自适应融合 (全局 + 局部1 + 局部2)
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
        """
        Args:
            x: 输入特征图 [B, C, H, W]
            return_attention_map: 是否返回空间注意力图
        Returns:
            out: 经过注意力增强的特征图 [B, C, H, W]
            (可选) attention_map: 空间注意力图 [B, 1, H, W]
        """
        # 先应用通道注意力
        x = self.channel_attention(x)
        
        # 再应用空间注意力
        if return_attention_map:
            x, attention_map = self.spatial_attention(x, return_attention_map=True)
            return x, attention_map
        else:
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
        
        # Feature-conditioned 动态权重预测网络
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
                 stage_dims=None, num_parts=2, img_size=224, use_mval=True):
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

device = "cuda" if torch.cuda.is_available() else "cpu"

def export_model(checkpoint_path, output_path, num_classes=None):
    """
    导出模型为独立版本
    
    Args:
        checkpoint_path: 训练好的模型检查点
        output_path: 导出路径
        num_classes: 类别数
    """
    print("="*60)
    print("导出独立模型（不依赖 timm）")
    print("="*60)
    
    # 1. 先检查 checkpoint 结构
    print("\n[1/5] 检查 checkpoint 结构...")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    # 判断 checkpoint 结构
    if 'model_state_dict' in checkpoint:
        state_dict_for_check = checkpoint['model_state_dict']
        print("  Checkpoint 类型: 训练检查点 (包含 model_state_dict)")
    elif 'state_dict' in checkpoint:
        state_dict_for_check = checkpoint['state_dict']
        print("  Checkpoint 类型: 训练检查点 (包含 state_dict)")
    else:
        state_dict_for_check = checkpoint
        print("  Checkpoint 类型: 直接的 state_dict")
    
    # 打印 state_dict 的键（只显示前5个和后5个）
    all_keys = list(state_dict_for_check.keys())
    print(f"  模型参数总数: {len(all_keys)}")
    print(f"  前5个键: {all_keys[:5]}")
    print(f"  后5个键: {all_keys[-5:]}")
    
    # 自动检测类别数（从最后一层的形状推断）
    if num_classes is None:
        # 查找分类器最后一层（AFM 模型有三个分类器）
        for key in ['mval_classifier.global_classifier.weight', 
                    'fpn_classifier.classifier.5.weight', 
                    'classifier.weight', 'fc.weight', 'head.weight']:
            if key in state_dict_for_check:
                num_classes = state_dict_for_check[key].shape[0]
                print(f"\n✓ 自动检测到类别数: {num_classes} (从 {key} 推断)")
                break
        
        if num_classes is None:
            num_classes = 102  # 默认值
            print(f"\n⚠ 无法自动检测类别数，使用默认值: {num_classes}")
    else:
        print(f"\n使用指定的类别数: {num_classes}")
    
    # 2. 加载 timm backbone（与 train8_4_2_5.py 保持一致）
    print("\n[2/5] 加载 timm backbone...")
    # 尝试使用 DINOv3-Base（与 train8_4_2_5.py 一致）
    try:
        base_model = timm.create_model(
            'timm/vit_base_patch16_dinov3.lvd1689m',  # 与 train8_4_2_5.py 完全一致
            pretrained=False,  # 不需要预训练权重，用 checkpoint
            features_only=True,
            img_size=448
        )
        stage_dims = [768, 768, 768]
        print("  ✓ 使用 DINOv3-Base backbone")
    except Exception as e:
        print(f"  ✗ DINOv3 加载失败: {e}")
        print("  尝试 ConvNeXt V2...")
        base_model = timm.create_model(
            'convnextv2_base.fcmae_ft_in22k_in1k',
            pretrained=False, 
            features_only=True
        )
        stage_dims = [256, 512, 1024]
        print("  使用 ConvNeXt V2-Base backbone")
    
    # 3. 创建完整模型 (DINOv3-AFM 架构)
    print("[3/5] 创建完整模型 (DINOv3-AFM)...")
    model = MaxViTWithFPN(
        base_model, 
        num_classes, 
        fusion_dim=768, 
        use_timm=True, 
        stage_dims=stage_dims,
        num_parts=2,        # 两个局部分支
        img_size=448,
        use_mval=True       # 启用 MVAL 模式
    )
    print("  ✓ 启用 MVAL 模式 (三分支自适应融合)")
    
    # 4. 加载训练权重（兼容不同的键名）
    print("[4/5] 加载训练权重...")
    
    # 尝试不同的键名
    state_dict = None
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        print("  使用键: 'model_state_dict'")
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        print("  使用键: 'state_dict'")
    elif 'model' in checkpoint:
        # 如果直接保存了模型对象
        print("  检测到完整模型对象")
        return checkpoint['model']
    else:
        # 可能直接就是 state_dict
        print("  假设 checkpoint 直接是 state_dict")
        state_dict = checkpoint
    
    # 检查关键权重是否存在
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state_dict.keys())
    
    # 检查是否是旧版模型（有 adaptive_weights 但没有 weight_mlp）
    has_old_weights = any('adaptive_weights' in k for k in ckpt_keys)
    has_new_weights = any('weight_mlp' in k for k in ckpt_keys)
    
    if has_old_weights and not has_new_weights:
        print("\n⚠️  警告：检测到旧版权重格式（adaptive_weights）！")
        print("  当前导出脚本使用新架构（weight_mlp），权重不兼容！")
        print("  请使用 code2 训练的新模型 checkpoint，或使用旧版导出脚本。")
        print("\n是否继续导出？(y/n): ", end='')
        import sys
        response = input().strip().lower()
        if response != 'y':
            print("导出已取消")
            sys.exit(0)
        print("⚠️  继续导出，但 weight_mlp 将保持随机初始化！\n")
    
    try:
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        
        if len(missing_keys) == 0 and len(unexpected_keys) == 0:
            print("  ✓ 权重加载成功（完全匹配）")
        else:
            print("  ⚠️  权重部分加载成功：")
            if missing_keys:
                print(f"    - 缺失的键（模型有但checkpoint没有）: {len(missing_keys)} 个")
                if len(missing_keys) <= 10:
                    for k in missing_keys:
                        print(f"      • {k}")
                else:
                    print(f"      前5个: {missing_keys[:5]}")
                    print(f"      ... (共 {len(missing_keys)} 个)")
            if unexpected_keys:
                print(f"    - 多余的键（checkpoint有但模型不需要）: {len(unexpected_keys)} 个")
                if len(unexpected_keys) <= 10:
                    for k in unexpected_keys:
                        print(f"      • {k}")
                else:
                    print(f"      前5个: {unexpected_keys[:5]}")
                    print(f"      ... (共 {len(unexpected_keys)} 个)")
    except Exception as e:
        print(f"  ✗ 权重加载失败: {e}")
        import sys
        sys.exit(1)
    
    model.eval()
    
    # 5. 导出模型（使用 TorchScript，完全独立）
    print("\n[5/5] 导出 TorchScript 模型（完全独立，不依赖 timm）...")
    
    import os
    
    # 确保模型在正确的设备上
    model = model.to(device)
    
    # 创建一个示例输入（用于 trace），确保与模型在同一设备
    example_input = torch.randn(1, 3, 448, 448).to(device)
    
    # 使用 torch.jit.trace 导出模型
    print("  正在 trace 模型...")
    print(f"  设备: {device}")
    model.eval()
    
    # 使用 strict=False 来处理一些动态操作
    with torch.no_grad():
        traced_model = torch.jit.trace(model, example_input, strict=False)
    
    # 保存 traced 模型和配置
    print("  正在保存模型...")
    
    # 保存两个文件：
    # 1. TorchScript 模型（完全独立）
    traced_path = output_path.replace('.pth', '_traced.pt')
    torch.jit.save(traced_model, traced_path)
    
    # 2. 配置文件（用于预测脚本）
    config_path = output_path.replace('.pth', '_config.pth')
    torch.save({
        'num_classes': num_classes,
        'model_name': 'DINOv3-AFM (Adaptive Fusion Model)',
        'architecture': 'DINOv3-Base + MVAL + CBAM(ELA) + CBP',
        'stage_dims': stage_dims,
        'fusion_dim': 768,
        'num_parts': 2,
        'img_size': 448,
        'features': [
            '三分支自适应融合 (全局 + 局部1 + 局部2)',
            'Feature-conditioned 动态权重预测 (每张图一组权重)',
            'CBAM 注意力机制 (ELA)',
            '紧凑双线性池化 (CBP)',
            '注意力引导的区域裁剪'
        ]
    }, config_path)
    
    traced_size_mb = os.path.getsize(traced_path) / 1024 / 1024
    print(f"\n{'='*60}")
    print("✓ 模型导出成功！")
    print(f"{'='*60}")
    print(f"  TorchScript 模型: {traced_path}")
    print(f"  配置文件: {config_path}")
    print(f"  模型大小: {traced_size_mb:.2f} MB")
    print(f"  类别数: {num_classes}")
    print(f"\n✓ 导出的模型完全独立，不依赖 timm！")
    print(f"\n📌 DINOv3-AFM 架构特性:")
    print(f"  - 三分支自适应融合 (全局 + 局部1 + 局部2)")
    print(f"  - Feature-conditioned 动态权重预测 (每张图一组权重)")
    print(f"  - CBAM 注意力机制 with ELA")
    print(f"  - 紧凑双线性池化 (CBP)")
    print(f"  - 注意力引导的区域裁剪")
    print(f"\n使用方法:")
    print(f"  model = torch.jit.load('{traced_path}')")
    print(f"  model.eval()")
    print(f"  # 注意：模型返回 4 个输出 (final_logits, logits_g, logits_l1, logits_l2)")
    print(f"  # 推理时只使用 final_logits")
    print(f"{'='*60}\n")
    
    return model

if __name__ == '__main__':
    import os
    import sys
    
    # 配置路径
    checkpoint_path = 'best_model_9793.pth'  # DINOv3-AFM 训练好的模型
    output_path = 'AFM_standalone.pth'  # 导出的独立模型
    
    # 可选：手动指定类别数（如果自动检测失败）
    # num_classes = 100  # 取消注释并修改这一行
    num_classes = None  # None 表示自动检测
    
    # 支持命令行参数
    if len(sys.argv) >= 2:
        checkpoint_path = sys.argv[1]
    if len(sys.argv) >= 3:
        output_path = sys.argv[2]
    if len(sys.argv) >= 4:
        num_classes = int(sys.argv[3])
    
    if not os.path.exists(checkpoint_path):
        print(f"❌ 错误: 找不到模型文件 {checkpoint_path}")
        print("请先训练模型！")
        print("\n用法:")
        print("  python export_standalone_model.py [checkpoint_path] [output_path] [num_classes]")
        print("  示例: python export_standalone_model.py model.pth output.pth 100")
    else:
        export_model(checkpoint_path, output_path, num_classes=num_classes)
