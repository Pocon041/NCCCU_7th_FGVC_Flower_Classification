"""
TransFG: Transformer for Fine-Grained Visual Classification
基于 DINOv2 backbone 的 TransFG 实现

核心组件:
1. Part Selection Module (PSM): 使用可学习的 Part Tokens 选择判别性 patches
2. Contrastive Feature Learning: 对比学习增强特征判别性
3. 多层特征融合: 融合不同 Transformer 层的特征
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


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


class PartSelectionModule(nn.Module):
    """
    Part Selection Module (PSM) - TransFG 核心组件
    
    使用可学习的 Part Tokens 通过 Cross-Attention 选择最具判别性的 patch tokens
    """
    def __init__(self, embed_dim=768, num_parts=4, num_heads=8, topk=12, dropout=0.1):
        super().__init__()
        self.num_parts = num_parts
        self.topk = topk
        self.embed_dim = embed_dim
        
        # 可学习的 Part Tokens
        self.part_tokens = nn.Parameter(torch.randn(1, num_parts, embed_dim) * 0.02)
        
        # Cross-Attention: Part tokens 查询 patch tokens
        self.cross_attn = nn.MultiheadAttention(
            embed_dim, 
            num_heads=num_heads, 
            dropout=dropout,
            batch_first=True
        )
        
        # Part token 增强
        self.part_norm = nn.LayerNorm(embed_dim)
        self.part_ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        self.ffn_norm = nn.LayerNorm(embed_dim)
        
    def forward(self, patch_tokens, return_attention=False):
        """
        Args:
            patch_tokens: [B, N, D] - 来自 ViT 的 patch tokens (不含 CLS)
            return_attention: 是否返回注意力权重
            
        Returns:
            part_features: [B, num_parts, D] - 每个 part 的聚合特征
            selected_indices: [B, num_parts, topk] - 每个 part 选择的 patch 索引
            attn_weights: [B, num_parts, N] - 注意力权重 (可选)
        """
        B, N, D = patch_tokens.shape
        
        # 扩展 part tokens 到 batch 维度
        part_tokens = self.part_tokens.expand(B, -1, -1)  # [B, num_parts, D]
        
        # Cross-Attention: Part tokens attend to patch tokens
        part_features, attn_weights = self.cross_attn(
            query=part_tokens,
            key=patch_tokens,
            value=patch_tokens,
            need_weights=True,
            average_attn_weights=True
        )
        # part_features: [B, num_parts, D]
        # attn_weights: [B, num_parts, N]
        
        # 残差连接 + FFN
        part_features = self.part_norm(part_features + part_tokens)
        part_features = self.ffn_norm(part_features + self.part_ffn(part_features))
        
        # 选择 top-k 最相关的 patches
        topk = min(self.topk, N)
        _, selected_indices = attn_weights.topk(topk, dim=-1)  # [B, num_parts, topk]
        
        if return_attention:
            return part_features, selected_indices, attn_weights
        return part_features, selected_indices


class ContrastiveHead(nn.Module):
    """
    对比学习头 - 用于 Contrastive Feature Learning
    
    将特征投影到对比学习空间，计算 InfoNCE loss
    """
    def __init__(self, embed_dim=768, proj_dim=256):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, proj_dim)
        )
        
    def forward(self, x):
        """
        Args:
            x: [B, D] 或 [B, N, D]
        Returns:
            projected: L2 normalized projection
        """
        proj = self.projector(x)
        return F.normalize(proj, dim=-1)


class MultiLayerFeatureFusion(nn.Module):
    """
    多层特征融合模块
    
    融合 ViT 不同层的特征，捕获不同粒度的信息
    """
    def __init__(self, embed_dim=768, num_layers=3, fusion_type='attention'):
        super().__init__()
        self.num_layers = num_layers
        self.fusion_type = fusion_type
        
        if fusion_type == 'attention':
            # 使用注意力机制融合多层特征
            self.layer_weights = nn.Parameter(torch.ones(num_layers) / num_layers)
            self.layer_norm = nn.LayerNorm(embed_dim)
        elif fusion_type == 'concat':
            # 拼接后投影
            self.fusion_proj = nn.Sequential(
                nn.Linear(embed_dim * num_layers, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU()
            )
        
    def forward(self, layer_features):
        """
        Args:
            layer_features: List of [B, N, D] - 多层的 patch tokens
        Returns:
            fused: [B, N, D] - 融合后的特征
        """
        if self.fusion_type == 'attention':
            # 加权平均融合
            weights = F.softmax(self.layer_weights, dim=0)
            stacked = torch.stack(layer_features, dim=0)  # [L, B, N, D]
            fused = (weights.view(-1, 1, 1, 1) * stacked).sum(dim=0)
            return self.layer_norm(fused)
        else:
            # 拼接融合
            concat = torch.cat(layer_features, dim=-1)  # [B, N, D*L]
            return self.fusion_proj(concat)


class TransFGClassifier(nn.Module):
    """
    TransFG 分类器
    
    结合 CLS token + Part tokens 进行分类
    """
    def __init__(self, embed_dim=768, num_classes=152, num_parts=4, dropout=0.2):
        super().__init__()
        self.num_parts = num_parts
        
        # CLS 分支
        self.cls_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes)
        )
        
        # Part 分支 - 每个 part 独立分类
        self.part_heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, num_classes)
            ) for _ in range(num_parts)
        ])
        
        # 融合分支 - 将 CLS + Parts 融合后分类
        fusion_dim = embed_dim * (1 + num_parts)
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes)
        )
        
        # 动态权重融合
        self.weight_predictor = nn.Sequential(
            nn.Linear(fusion_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 2 + num_parts)  # CLS + fusion + parts
        )
        
    def forward(self, cls_token, part_features, return_all=False):
        """
        Args:
            cls_token: [B, D] - CLS token 特征
            part_features: [B, num_parts, D] - Part token 特征
            return_all: 是否返回所有分支的输出
            
        Returns:
            final_logits: [B, num_classes]
            (可选) all_logits: dict of all branch outputs
        """
        B = cls_token.shape[0]
        
        # CLS 分支预测
        logits_cls = self.cls_head(cls_token)  # [B, num_classes]
        
        # Part 分支预测
        logits_parts = []
        for i in range(self.num_parts):
            logits_part = self.part_heads[i](part_features[:, i])  # [B, num_classes]
            logits_parts.append(logits_part)
        
        # 融合特征
        part_flat = part_features.view(B, -1)  # [B, num_parts * D]
        fusion_feat = torch.cat([cls_token, part_flat], dim=1)  # [B, (1+num_parts)*D]
        
        # 融合分支预测
        logits_fusion = self.fusion_head(fusion_feat)  # [B, num_classes]
        
        # 动态权重融合所有分支
        weights = F.softmax(self.weight_predictor(fusion_feat), dim=-1)  # [B, 2+num_parts]
        
        # 堆叠所有 logits: [CLS, Fusion, Part1, Part2, ...]
        all_logits_stack = torch.stack(
            [logits_cls, logits_fusion] + logits_parts, dim=1
        )  # [B, 2+num_parts, num_classes]
        
        # 加权融合
        final_logits = (weights.unsqueeze(-1) * all_logits_stack).sum(dim=1)
        
        if return_all:
            return final_logits, {
                'cls': logits_cls,
                'fusion': logits_fusion,
                'parts': logits_parts,
                'weights': weights.mean(dim=0)
            }
        return final_logits


class TransFG(nn.Module):
    """
    TransFG: Transformer for Fine-Grained Visual Classification
    
    基于 DINOv2 的 TransFG 实现，核心特点:
    1. Part Selection Module 选择判别性 patches
    2. 多层特征融合
    3. CLS + Part tokens 联合分类
    4. 对比学习增强
    """
    def __init__(
        self, 
        backbone,
        num_classes=152,
        embed_dim=768,
        num_parts=4,
        topk_patches=12,
        num_fusion_layers=3,
        use_contrastive=True,
        contrastive_dim=256,
        dropout=0.2
    ):
        super().__init__()
        self.backbone = backbone
        self.embed_dim = embed_dim
        self.num_parts = num_parts
        self.use_contrastive = use_contrastive
        
        # Part Selection Module
        self.psm = PartSelectionModule(
            embed_dim=embed_dim,
            num_parts=num_parts,
            num_heads=8,
            topk=topk_patches,
            dropout=dropout
        )
        
        # 多层特征融合
        self.feature_fusion = MultiLayerFeatureFusion(
            embed_dim=embed_dim,
            num_layers=num_fusion_layers,
            fusion_type='attention'
        )
        
        # TransFG 分类器
        self.classifier = TransFGClassifier(
            embed_dim=embed_dim,
            num_classes=num_classes,
            num_parts=num_parts,
            dropout=dropout
        )
        
        # 对比学习头 (可选)
        if use_contrastive:
            self.contrastive_head = ContrastiveHead(
                embed_dim=embed_dim,
                proj_dim=contrastive_dim
            )
        
        # CLS token 增强
        self.cls_enhance = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
    def forward_features(self, x):
        """
        提取 ViT 特征
        
        Returns:
            cls_token: [B, D]
            patch_tokens: [B, N, D]
            layer_features: List of [B, N, D] (用于多层融合)
        """
        # DINOv2 backbone 返回多层特征
        # 格式: list of [B, H, W, C] 或 [B, N, C]
        features = self.backbone(x)
        
        # 取最后几层用于融合
        if isinstance(features, (list, tuple)):
            # features_only=True 模式，返回多层特征图
            layer_features = []
            for feat in features[-3:]:  # 取最后3层
                if feat.dim() == 4:  # [B, C, H, W]
                    B, C, H, W = feat.shape
                    feat = feat.permute(0, 2, 3, 1).reshape(B, H*W, C)
                layer_features.append(feat)
            
            # 使用最后一层作为主特征
            patch_tokens = layer_features[-1]  # [B, N, D]
            
            # 构造 CLS token (使用全局平均池化)
            cls_token = patch_tokens.mean(dim=1)  # [B, D]
        else:
            # 标准 ViT 输出
            patch_tokens = features
            cls_token = patch_tokens.mean(dim=1)
            layer_features = [patch_tokens]
        
        return cls_token, patch_tokens, layer_features
    
    def forward(self, x, return_attention=False):
        """
        前向传播
        
        Args:
            x: [B, 3, H, W] 输入图像
            return_attention: 是否返回注意力图
            
        Returns:
            训练时:
                final_logits: [B, num_classes]
                all_outputs: dict containing all branch outputs and features
            推理时:
                final_logits: [B, num_classes]
        """
        # 1. 提取 backbone 特征
        cls_token, patch_tokens, layer_features = self.forward_features(x)
        
        # 2. 多层特征融合
        fused_patches = self.feature_fusion(layer_features)  # [B, N, D]
        
        # 3. Part Selection Module
        if return_attention:
            part_features, selected_indices, attn_weights = self.psm(
                fused_patches, return_attention=True
            )
        else:
            part_features, selected_indices = self.psm(fused_patches)
            attn_weights = None
        # part_features: [B, num_parts, D]
        
        # 4. 增强 CLS token
        cls_enhanced = self.cls_enhance(cls_token)  # [B, D]
        
        # 5. 分类
        if self.training:
            final_logits, all_branch_outputs = self.classifier(
                cls_enhanced, part_features, return_all=True
            )
            
            # 准备对比学习特征
            contrastive_features = None
            if self.use_contrastive:
                # 投影 part features 用于对比学习
                B, P, D = part_features.shape
                part_flat = part_features.view(B * P, D)
                contrastive_features = self.contrastive_head(part_flat)
                contrastive_features = contrastive_features.view(B, P, -1)
            
            outputs = {
                'final_logits': final_logits,
                'logits_cls': all_branch_outputs['cls'],
                'logits_fusion': all_branch_outputs['fusion'],
                'logits_parts': all_branch_outputs['parts'],
                'weights': all_branch_outputs['weights'],
                'part_features': part_features,
                'cls_features': cls_enhanced,
                'contrastive_features': contrastive_features,
                'selected_indices': selected_indices
            }
            
            if return_attention:
                outputs['attention_weights'] = attn_weights
                
            return final_logits, outputs
        else:
            final_logits = self.classifier(cls_enhanced, part_features)
            if return_attention:
                return final_logits, attn_weights
            return final_logits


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
            model: TransFG 模型
            images: 输入图像 [B, C, H, W]
            
        Returns:
            avg_logits: 平均后的预测 logits [B, num_classes]
        """
        batch_logits = []
        
        def get_logits(imgs):
            """统一处理模型输出"""
            output = model(imgs)
            if isinstance(output, tuple):
                return output[0]  # 训练模式返回 (logits, outputs_dict)
            return output  # 推理模式直接返回 logits
        
        # 1. 原始图像
        batch_logits.append(get_logits(images))
        
        # 2. 水平翻转
        if self.use_hflip:
            flipped = torch.flip(images, dims=[3])
            batch_logits.append(get_logits(flipped))
        
        # 3. 垂直翻转
        if self.use_vflip:
            flipped = torch.flip(images, dims=[2])
            batch_logits.append(get_logits(flipped))
        
        # 4. 旋转（可选）
        if self.use_rotate:
            for k in [1, 2, 3]:  # 90/180/270度
                rotated = torch.rot90(images, k=k, dims=[2, 3])
                batch_logits.append(get_logits(rotated))
        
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