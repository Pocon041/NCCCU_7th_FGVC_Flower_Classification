"""
分类头组件：

  - SubCenterArcFace: 每类 K 个子中心 + 角度 margin
  - BilinearPooling: BCNN 风格的二阶池化分支 + Cosine Classifier
  - CrossAttentionBlock: 标准 Pre-Norm Cross-Attention Block，可堆叠
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SubCenterArcFace(nn.Module):
    """
    SubCenter ArcFace: 每类 K 个子中心 + 角度边界
    引用: Deng et al. 2019 (ArcFace), Deng et al. 2020 (Sub-center)

    forward(features, labels):
        训练: 对 target class 加 margin，返回 cos*s
        推理 (labels=None): 直接返回 cos*s（不加 margin）
    """
    def __init__(self, in_features, num_classes, K=3, m=0.3, s=30.0,
                 easy_margin=False):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.K = K
        self.m = m
        self.s = s
        self.easy_margin = easy_margin

        # 每类 K 个子中心，所有 sub-center 拼成 (num_classes * K, in_features)
        self.weight = nn.Parameter(torch.empty(num_classes * K, in_features))
        nn.init.xavier_normal_(self.weight)

        # 预计算三角函数
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, features, labels=None):
        # features: (B, D)
        x_norm = F.normalize(features, dim=-1)
        w_norm = F.normalize(self.weight, dim=-1)
        cos_all = F.linear(x_norm, w_norm)  # (B, num_classes * K)
        cos_all = cos_all.view(-1, self.num_classes, self.K)  # (B, C, K)
        # 选最近的 sub-center（max over K）
        cos = cos_all.max(dim=-1).values  # (B, C)

        if labels is None:
            # 推理路径：不加 margin
            return cos * self.s

        # 训练路径：对 target class 加 margin
        # cos(θ + m) = cos(θ)cos(m) - sin(θ)sin(m)
        cos = cos.clamp(min=-1.0 + 1e-7, max=1.0 - 1e-7)
        sin = torch.sqrt(1.0 - cos.pow(2))
        cos_with_margin = cos * self.cos_m - sin * self.sin_m

        if self.easy_margin:
            cos_with_margin = torch.where(cos > 0, cos_with_margin, cos)
        else:
            # 标准: cos > th 才加 margin，否则用 cos - mm（保持单调）
            cos_with_margin = torch.where(cos > self.th, cos_with_margin, cos - self.mm)

        # 仅替换 target class 的 logit
        one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
        logits = one_hot * cos_with_margin + (1.0 - one_hot) * cos
        return logits * self.s


class BilinearPooling(nn.Module):
    """
    BCNN 风格的二阶池化分支 + Cosine Classifier。
    输入: slot_features (B, K, D')
    输出: logits (B, num_classes)，量级 ~ [-s, s]，跟 ArcFace 对齐

    步骤：
      1. einsum 算 K-slot 间的二阶统计 (B, D', D')
      2. signed sqrt + L2 normalize
      3. 展平后做 cosine classifier (cos * scale)
    """
    def __init__(self, in_dim, num_classes, dropout=0.3, scale=30.0):
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.scale = scale
        # 直接学每类 prototype（不用 nn.Linear，因为 cosine 不需要 bias）
        # 参数量 D'^2 * C ≈ 10M (D'=256, C=152)
        self.weight = nn.Parameter(torch.empty(num_classes, in_dim * in_dim))
        nn.init.xavier_normal_(self.weight)
        self.dropout = nn.Dropout(dropout)

    def forward(self, slot_features):
        # slot_features: (B, K, D')
        B, K, D = slot_features.shape
        # 二阶统计: (B, D', D')
        bilinear = torch.einsum('bkd,bke->bde', slot_features, slot_features) / max(K, 1)
        bilinear = bilinear.view(B, -1)
        # Signed square root
        bilinear = torch.sign(bilinear) * torch.sqrt(bilinear.abs() + 1e-8)
        # L2 normalize
        bilinear = F.normalize(bilinear, dim=-1)
        bilinear = self.dropout(bilinear)
        # Cosine classifier
        w_norm = F.normalize(self.weight, dim=-1)
        cos = F.linear(bilinear, w_norm)
        return cos * self.scale


class CrossAttentionBlock(nn.Module):
    """
    标准 Pre-Norm Cross-Attention Block：
        q ← q + CrossAttn(q, kv)
        q ← q + MLP(q)
    可堆叠多层让 query 反复 refine 来自 KV 的信息。
    """
    def __init__(self, dim, num_heads, mlp_ratio=4.0, attn_drop=0.1, proj_drop=0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads,
            dropout=attn_drop, batch_first=True, bias=True,
        )
        self.attn_proj_drop = nn.Dropout(proj_drop)

        self.norm_mlp = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(proj_drop),
            nn.Linear(hidden, dim),
            nn.Dropout(proj_drop),
        )

    def forward(self, q, kv, return_attn=False):
        # cross-attention（pre-norm + 残差）
        q_n = self.norm_q(q)
        kv_n = self.norm_kv(kv)
        attn_out, attn_w = self.attn(
            q_n, kv_n, kv_n,
            need_weights=return_attn,
            average_attn_weights=False if return_attn else True,
        )
        q = q + self.attn_proj_drop(attn_out)

        # FFN（pre-norm + 残差）
        q = q + self.mlp(self.norm_mlp(q))

        if return_attn:
            return q, attn_w
        return q


class PrototypeBank(nn.Module):
    """EMA class prototypes for prototype-based contrastive learning."""
    def __init__(self, num_classes, feat_dim, momentum=0.99):
        super().__init__()
        self.num_classes = int(num_classes)
        self.feat_dim = int(feat_dim)
        self.momentum = float(momentum)
        self.register_buffer('proto', torch.zeros(self.num_classes, self.feat_dim))
        self.register_buffer('initialized', torch.zeros(self.num_classes, dtype=torch.bool))

    @torch.no_grad()
    def update(self, features, labels):
        if features is None or labels is None:
            return
        if features.dim() == 3:
            features = features.mean(dim=1)
        features = features.detach().to(self.proto.device)
        labels = labels.detach().to(self.proto.device).long()
        features = F.normalize(features, dim=-1)

        for cls in labels.unique():
            cls_int = int(cls.item())
            if cls_int < 0 or cls_int >= self.num_classes:
                continue
            mask = labels == cls
            if not mask.any():
                continue
            batch_proto = features[mask].mean(dim=0)
            batch_proto = F.normalize(batch_proto, dim=0)
            if bool(self.initialized[cls_int]):
                self.proto[cls_int].mul_(self.momentum).add_(
                    batch_proto, alpha=1.0 - self.momentum,
                )
            else:
                self.proto[cls_int].copy_(batch_proto)
                self.initialized[cls_int] = True

    def get_proto(self, normalize=True):
        proto = self.proto
        if normalize:
            proto = F.normalize(proto, dim=-1)
        return proto
