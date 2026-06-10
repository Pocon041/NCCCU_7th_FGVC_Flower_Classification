"""
CR-CPL head: Contrastive Rationale-guided Complementary Part Learning.

Pipeline (train and inference share the same select_score formula):

    patch_list[-1] -> attention rollout -> cls_to_patches (B, N)
                                                 |
                                                 v
                       select_candidate_pool (M=32)
                                                 |
                                                 v
                              cand_tokens (B, M, D)
                                |             |
                                |             v
                                |     region_proj -> region_classifier
                                |             |
                                |     cand_logits (B, M, C) ----> L_region_mil
                                |             |                    (top-r MIL CE)
                                |             v
                                |     cand_gt_prob (B, M) detached
                                |             |
                                |             |  (used only as ranking target)
                                v             v
                       rationale_scorer    NTS pairwise hinge ----> L_rank
                              |                                  (rank rationale_score
                              |                                   to match cand_gt_prob)
                              v
                       rationale_score (B, M) label-free
                              |
        select_score = alpha * attn_norm + (1 - alpha) * rationale_norm
                              |
                              v
        crcpl_select_parts (spatial + feature peak suppression)
                              |
                              v
                   topk_idx (B, K) in patch index space
                              |
                              v
      neighborhood pool / region tokens / cross-attention / TransBCNet
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from classifiers import BilinearPooling, CrossAttentionBlock, SubCenterArcFace
from extractor import attention_rollout, select_candidate_pool


def gather_neighborhood_pool(pat, topk_idx, grid_size,
                             radius=1, mode='center_weighted', scores=None):
    """Per-anchor (2r+1)^2 neighborhood pool with boundary-safe mask.

    Returns (B, K, D).
    """
    B, N, D = pat.shape
    K = topk_idx.size(1)
    device = pat.device

    rows = topk_idx // grid_size
    cols = topk_idx % grid_size

    offsets = [(dr, dc)
               for dr in range(-radius, radius + 1)
               for dc in range(-radius, radius + 1)]
    M = len(offsets)

    neigh_idx_list, valid_list = [], []
    for dr, dc in offsets:
        nr = rows + dr
        nc = cols + dc
        v = (nr >= 0) & (nr < grid_size) & (nc >= 0) & (nc < grid_size)
        nr = nr.clamp(0, grid_size - 1)
        nc = nc.clamp(0, grid_size - 1)
        idx = nr * grid_size + nc
        neigh_idx_list.append(idx)
        valid_list.append(v)

    neigh_idx = torch.stack(neigh_idx_list, dim=2)            # (B, K, M)
    valid = torch.stack(valid_list, dim=2).float()            # (B, K, M)

    idx_expand = neigh_idx.unsqueeze(-1).expand(-1, -1, -1, D)
    pat_expand = pat.unsqueeze(1).expand(-1, K, -1, -1)
    neigh_feat = torch.gather(pat_expand, 2, idx_expand)       # (B, K, M, D)

    if mode == 'attn':
        assert scores is not None, "mode='attn' requires scores=(B, N)"
        score_expand = scores.unsqueeze(1).expand(-1, K, -1)
        neigh_score = torch.gather(score_expand, 2, neigh_idx)
        neigh_score = neigh_score.masked_fill(valid == 0, float('-inf'))
        w = torch.softmax(neigh_score, dim=2)
        return (neigh_feat * w.unsqueeze(-1)).sum(dim=2)

    if mode == 'center_weighted':
        weights = []
        for dr, dc in offsets:
            dist = abs(dr) + abs(dc)
            if dist == 0:
                weights.append(1.0)
            elif dist == 1:
                weights.append(0.5)
            else:
                weights.append(0.25)
        w_const = torch.tensor(weights, device=device).view(1, 1, M)
        w = w_const * valid
    elif mode == 'mean':
        w = valid
    else:
        raise ValueError(f"unknown mode: {mode}")

    w = w / w.sum(dim=2, keepdim=True).clamp_min(1e-6)
    return (neigh_feat * w.unsqueeze(-1)).sum(dim=2)


def gather_neighborhood_tokens(pat, topk_idx, grid_size, radius=1, inner_radius=-1):
    """Gather the raw tokens inside (2r+1)^2 neighborhood (optionally with a
    center hole defined by inner_radius). Used to feed Part BCNN.
    Returns neigh_feat (B, K, M, D) and valid (B, K, M).
    """
    B, N, D = pat.shape
    K = topk_idx.size(1)
    rows = topk_idx // grid_size
    cols = topk_idx % grid_size
    offsets = [(dr, dc)
               for dr in range(-radius, radius + 1)
               for dc in range(-radius, radius + 1)
               if max(abs(dr), abs(dc)) > inner_radius]
    neigh_idx_list, valid_list = [], []
    for dr, dc in offsets:
        nr = rows + dr
        nc = cols + dc
        valid = (nr >= 0) & (nr < grid_size) & (nc >= 0) & (nc < grid_size)
        nr = nr.clamp(0, grid_size - 1)
        nc = nc.clamp(0, grid_size - 1)
        neigh_idx_list.append(nr * grid_size + nc)
        valid_list.append(valid)
    neigh_idx = torch.stack(neigh_idx_list, dim=2)
    valid = torch.stack(valid_list, dim=2)
    idx_expand = neigh_idx.unsqueeze(-1).expand(-1, -1, -1, D)
    pat_expand = pat.unsqueeze(1).expand(-1, K, -1, -1)
    neigh_feat = torch.gather(pat_expand, 2, idx_expand)
    neigh_feat = neigh_feat * valid.unsqueeze(-1).to(neigh_feat.dtype)
    return neigh_feat, valid


def _minmax_norm_per_sample(scores):
    lo = scores.amin(dim=1, keepdim=True)
    hi = scores.amax(dim=1, keepdim=True)
    return (scores - lo) / (hi - lo).clamp_min(1e-6)


def crcpl_select_parts(select_score, cand_tokens, cand_positions, K,
                       use_feat_peak=True,
                       sim_threshold=0.80,
                       suppress_factor=0.5,
                       exclusion_radius=1):
    """Iterative CR-CPL selection inside the candidate pool.

    Args:
        select_score: (B, M) alpha-blended (attn, rationale) score.
        cand_tokens:  (B, M, D) deep patch tokens for the candidates.
        cand_positions: (B, M, 2) (row, col) coordinates.
        K:           number of parts to select.
        use_feat_peak: enable feature-level peak suppression.
        sim_threshold: cosine similarity threshold above which we suppress.
        suppress_factor: multiplicative score penalty when suppressed.
        exclusion_radius: spatial neighborhood radius to block after picking.

    Returns:
        selected: (B, K) indices in the candidate dim (NOT patch indices).
    """
    B, M = select_score.shape
    device = select_score.device
    K = min(max(int(K), 0), M)
    if K == 0:
        return torch.empty(B, 0, dtype=torch.long, device=device)

    work_score = torch.nan_to_num(select_score.clone(), nan=-1e4)
    selected = torch.zeros(B, K, dtype=torch.long, device=device)
    selected_mask = torch.zeros(B, M, dtype=torch.bool, device=device)
    blocked_mask = torch.zeros(B, M, dtype=torch.bool, device=device)
    rows = cand_positions[..., 0].to(device)
    cols = cand_positions[..., 1].to(device)
    cand_norm = F.normalize(cand_tokens, dim=-1)
    batch_idx = torch.arange(B, device=device)
    exclusion_radius = max(int(exclusion_radius), 0)
    suppress_factor = float(suppress_factor)

    for k in range(K):
        masked = work_score.masked_fill(blocked_mask, float('-inf'))
        # Fallback 1: if blocked_mask blocks everything, relax to "not yet selected".
        no_valid = ~torch.isfinite(masked).any(dim=1)
        if no_valid.any():
            relaxed = work_score[no_valid].masked_fill(
                selected_mask[no_valid], float('-inf'),
            )
            masked[no_valid] = relaxed
        # Fallback 2: if still empty (e.g. M < K), fall back to raw work_score.
        no_valid = ~torch.isfinite(masked).any(dim=1)
        if no_valid.any():
            masked[no_valid] = work_score[no_valid]

        idx = masked.argmax(dim=1)
        selected[:, k] = idx
        selected_mask[batch_idx, idx] = True
        blocked_mask[batch_idx, idx] = True
        if k == K - 1:
            break

        if exclusion_radius > 0:
            sel_r = rows[batch_idx, idx].unsqueeze(1)
            sel_c = cols[batch_idx, idx].unsqueeze(1)
            spatial_close = (
                (rows - sel_r).abs() <= exclusion_radius
            ) & (
                (cols - sel_c).abs() <= exclusion_radius
            )
            blocked_mask = blocked_mask | spatial_close
            blocked_mask = blocked_mask | selected_mask

        if use_feat_peak:
            anchor = cand_norm[batch_idx, idx].unsqueeze(1)         # (B, 1, D)
            sim = (cand_norm * anchor).sum(dim=-1)                  # (B, M)
            suppress = (sim >= float(sim_threshold)) & (~selected_mask)
            work_score = torch.where(
                suppress, work_score * suppress_factor, work_score,
            )

    return selected


class CRCPLHead(nn.Module):
    """CR-CPL head with TransBCNet five-branch fusion (no GLR local expert).

    Inputs:
        cls_list:    list[L] of (B, D)
        patch_list:  list[L] of (B, N, D)
        attns_list:  list[L] of (B, num_heads, M, M)  with M = num_prefix_tokens + N
        num_prefix_tokens: cls + reg total
        labels: (B,) for ArcFace training (and for cand_gt_prob computation)

    Returns:
        logits: (B, num_classes)
        aux: dict with cand_idx, cand_logits, cand_gt_prob, rationale_score,
             rationale_norm, select_score, topk_in_cand, topk_idx,
             cls_to_patches, part_positions, parts, attended, fused_cls,
             part_out, scl_features, logits_global/_part/_dense_bcnn/_part_bcnn.
    """
    def __init__(
        self,
        embed_dim=768,
        bottleneck_dim=384,
        num_parts=6,
        num_heads=6,
        num_classes=152,
        num_layers=3,
        num_cross_layers=3,
        mlp_ratio=4.0,
        proj_drop=0.1,
        attn_drop=0.1,
        cls_drop=0.3,
        # ArcFace
        use_arcface=True,
        arcface_k=1,
        arcface_m=0.4,
        arcface_s=30.0,
        # TransBCNet five-branch fusion (no GLR local expert here)
        use_transbcnet=True,
        use_dense_bcnn=True,
        use_part_bcnn=True,
        transbcnet_bcnn_dim=288,
        transbcnet_dense_layer=-2,
        transbcnet_share_bcnn=False,
        fusion_w_global=0.45,
        fusion_w_part=0.15,
        fusion_w_dense_bcnn=0.22,
        fusion_w_part_bcnn=0.18,
        # Part neighborhood pool / region tokens
        part_pool_alpha=0.4,
        part_pool_radius=1,
        part_pool_mode='attn',
        part_bcnn_use_region_tokens=True,
        part_bcnn_region_radius=1,
        part_bcnn_multiscale_region_tokens=False,
        part_bcnn_context_radius=2,
        part_bcnn_use_scale_embed=False,
        # Attention rollout
        rollout_head_fusion='mean',
        # CR-CPL selection
        crcpl_candidate_pool_M=32,
        crcpl_candidate_exclusion_radius=1,
        crcpl_select_alpha_start=1.0,
        crcpl_select_alpha_end=0.5,
        nms_exclusion_radius=1,
        use_feature_peak_suppression=True,
        feat_peak_sim_threshold=0.80,
        feat_peak_suppress_factor=0.5,
        region_classifier_dim=384,
        # Grad-CAM rationale placeholder (Phase 4, not instantiated)
        use_gradcam_rationale=False,
        lambda_gradcam_rationale=0.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.bottleneck_dim = bottleneck_dim
        self.num_parts = num_parts
        self.num_layers = num_layers
        self.num_cross_layers = num_cross_layers
        self.num_classes = num_classes
        self.use_arcface = use_arcface
        self.use_transbcnet = use_transbcnet
        self.use_dense_bcnn = use_dense_bcnn
        self.use_part_bcnn = use_part_bcnn
        self.transbcnet_dense_layer = transbcnet_dense_layer
        self.transbcnet_share_bcnn = transbcnet_share_bcnn
        self.fusion_w_global = fusion_w_global
        self.fusion_w_part = fusion_w_part
        self.fusion_w_dense_bcnn = fusion_w_dense_bcnn
        self.fusion_w_part_bcnn = fusion_w_part_bcnn
        self.part_pool_alpha = part_pool_alpha
        self.part_pool_radius = part_pool_radius
        self.part_pool_mode = part_pool_mode
        self.part_bcnn_use_region_tokens = part_bcnn_use_region_tokens
        self.part_bcnn_region_radius = part_bcnn_region_radius
        self.part_bcnn_multiscale_region_tokens = part_bcnn_multiscale_region_tokens
        self.part_bcnn_context_radius = part_bcnn_context_radius
        self.part_bcnn_use_scale_embed = part_bcnn_use_scale_embed
        self.rollout_head_fusion = rollout_head_fusion
        # CR-CPL
        self.crcpl_candidate_pool_M = int(crcpl_candidate_pool_M)
        self.crcpl_candidate_exclusion_radius = int(crcpl_candidate_exclusion_radius)
        self.crcpl_select_alpha_start = float(crcpl_select_alpha_start)
        self.crcpl_select_alpha_end = float(crcpl_select_alpha_end)
        self.nms_exclusion_radius = int(nms_exclusion_radius)
        self.use_feature_peak_suppression = bool(use_feature_peak_suppression)
        self.feat_peak_sim_threshold = float(feat_peak_sim_threshold)
        self.feat_peak_suppress_factor = float(feat_peak_suppress_factor)
        self.use_gradcam_rationale = bool(use_gradcam_rationale)
        self.lambda_gradcam_rationale = float(lambda_gradcam_rationale)

        # --- Cross-attention trunk ---
        self.cls_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, bottleneck_dim),
        )
        self.parts_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, bottleneck_dim),
        )
        self.cross_layer_alignment_mlp = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.cross_blocks = nn.ModuleList([
            CrossAttentionBlock(
                dim=bottleneck_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
            )
            for _ in range(num_cross_layers)
        ])
        self.up_proj = nn.Linear(bottleneck_dim, embed_dim)

        # --- Fallback gated fusion when TransBCNet disabled ---
        self.gate_proj = nn.Sequential(
            nn.LayerNorm(2 * embed_dim),
            nn.Linear(2 * embed_dim, embed_dim),
        )
        self.head_norm = nn.LayerNorm(embed_dim)
        self.head_drop = nn.Dropout(cls_drop)
        if use_arcface:
            self.classifier = SubCenterArcFace(
                in_features=embed_dim,
                num_classes=num_classes,
                K=arcface_k, m=arcface_m, s=arcface_s,
            )
        else:
            self.classifier = nn.Linear(embed_dim, num_classes)

        # --- TransBCNet branches ---
        if use_transbcnet:
            self.global_proj = nn.Sequential(
                nn.LayerNorm(2 * embed_dim),
                nn.Linear(2 * embed_dim, embed_dim),
                nn.GELU(),
                nn.Dropout(cls_drop),
            )
            self.global_head_norm = nn.LayerNorm(embed_dim)
            self.part_head_norm = nn.LayerNorm(embed_dim)
            if use_arcface:
                self.global_classifier = SubCenterArcFace(
                    in_features=embed_dim, num_classes=num_classes,
                    K=arcface_k, m=arcface_m, s=arcface_s,
                )
                self.part_classifier = SubCenterArcFace(
                    in_features=embed_dim, num_classes=num_classes,
                    K=arcface_k, m=arcface_m, s=arcface_s,
                )
            else:
                self.global_classifier = nn.Linear(embed_dim, num_classes)
                self.part_classifier = nn.Linear(embed_dim, num_classes)
            if use_dense_bcnn or use_part_bcnn:
                self.transbcnet_bcnn_proj = nn.Sequential(
                    nn.LayerNorm(embed_dim),
                    nn.Linear(embed_dim, transbcnet_bcnn_dim),
                )
            else:
                self.transbcnet_bcnn_proj = None
            self.dense_bcnn_branch = (
                BilinearPooling(
                    in_dim=transbcnet_bcnn_dim, num_classes=num_classes,
                    dropout=cls_drop, scale=arcface_s,
                )
                if use_dense_bcnn else None
            )
            if use_part_bcnn and transbcnet_share_bcnn and self.dense_bcnn_branch is not None:
                self.part_bcnn_branch = None
                self.part_bcnn_uses_dense = True
            elif use_part_bcnn:
                self.part_bcnn_branch = BilinearPooling(
                    in_dim=transbcnet_bcnn_dim, num_classes=num_classes,
                    dropout=cls_drop, scale=arcface_s,
                )
                self.part_bcnn_uses_dense = False
            else:
                self.part_bcnn_branch = None
                self.part_bcnn_uses_dense = False
            if use_part_bcnn and part_bcnn_multiscale_region_tokens and part_bcnn_use_scale_embed:
                self.part_bcnn_scale_embed = nn.Parameter(torch.zeros(2, embed_dim))
                nn.init.trunc_normal_(self.part_bcnn_scale_embed, std=0.02)
            else:
                self.part_bcnn_scale_embed = None
        else:
            self.global_proj = None
            self.global_classifier = None
            self.part_classifier = None
            self.transbcnet_bcnn_proj = None
            self.dense_bcnn_branch = None
            self.part_bcnn_branch = None
            self.part_bcnn_uses_dense = False
            self.part_bcnn_scale_embed = None

        # --- CR-CPL: rationale scorer (label-free) + region classifier (MIL) ---
        self.rationale_scorer = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 1),
        )
        self.region_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, int(region_classifier_dim)),
            nn.GELU(),
            nn.Dropout(cls_drop),
        )
        self.region_classifier = nn.Linear(int(region_classifier_dim), num_classes)

        # current_alpha is driven by engine.set_current_alpha(epoch) for the
        # rationale-vs-attention warmup schedule. Shared by train & eval.
        self.register_buffer(
            'current_alpha',
            torch.tensor(float(crcpl_select_alpha_start), dtype=torch.float32),
        )

    def set_current_alpha(self, alpha: float):
        alpha = max(0.0, min(1.0, float(alpha)))
        self.current_alpha.fill_(alpha)

    def forward(self, cls_list, patch_list, attns_list, num_prefix_tokens,
                labels=None):
        assert len(cls_list) == self.num_layers, \
            f"expected {self.num_layers} cls layers, got {len(cls_list)}"
        assert len(attns_list) == self.num_layers, \
            f"expected {self.num_layers} attention layers, got {len(attns_list)}"

        N_patches = patch_list[0].size(1)
        grid_size = int(round(N_patches ** 0.5))
        assert grid_size * grid_size == N_patches, \
            f"patch count {N_patches} is not a square grid"

        global_cls = cls_list[-1]
        q = self.cls_proj(global_cls).unsqueeze(1)

        # ===== 1. Attention rollout =====
        rollout = attention_rollout(attns_list, head_fusion=self.rollout_head_fusion)
        cls_to_patches = rollout[:, 0, num_prefix_tokens:].clamp_min(0.0)

        # ===== 2. CR-CPL candidate pool =====
        cand_idx = select_candidate_pool(
            cls_to_patches,
            K=self.crcpl_candidate_pool_M,
            grid_size=grid_size,
            exclusion_radius=self.crcpl_candidate_exclusion_radius,
        )                                                       # (B, M)
        B, M = cand_idx.shape
        D = patch_list[-1].size(-1)
        cand_tokens = torch.gather(
            patch_list[-1], 1,
            cand_idx.unsqueeze(-1).expand(-1, -1, D),
        )                                                       # (B, M, D)
        cand_attn = torch.gather(cls_to_patches, 1, cand_idx)   # (B, M)
        cand_rows = cand_idx // grid_size
        cand_cols = cand_idx % grid_size
        cand_positions = torch.stack([cand_rows, cand_cols], dim=-1)

        # ===== 3. Rationale + Region classifier =====
        rationale_score = self.rationale_scorer(cand_tokens).squeeze(-1)  # (B, M)
        region_feat = self.region_proj(cand_tokens)              # (B, M, D')
        cand_logits = self.region_classifier(region_feat)        # (B, M, C)
        if labels is not None:
            cand_gt_prob = torch.softmax(cand_logits, dim=-1).gather(
                2, labels.view(B, 1, 1).expand(-1, M, 1),
            ).squeeze(-1).detach()
        else:
            cand_gt_prob = None

        # ===== 4. Train/Inference-consistent select_score =====
        attn_norm = _minmax_norm_per_sample(cand_attn)
        rationale_norm = _minmax_norm_per_sample(rationale_score)
        alpha = self.current_alpha.to(device=attn_norm.device, dtype=attn_norm.dtype)
        alpha = alpha.clamp(0.0, 1.0)
        select_score = alpha * attn_norm + (1.0 - alpha) * rationale_norm

        # ===== 5. Iterative peak-suppressed selection =====
        topk_in_cand = crcpl_select_parts(
            select_score, cand_tokens, cand_positions,
            K=self.num_parts,
            use_feat_peak=self.use_feature_peak_suppression,
            sim_threshold=self.feat_peak_sim_threshold,
            suppress_factor=self.feat_peak_suppress_factor,
            exclusion_radius=self.nms_exclusion_radius,
        )                                                        # (B, K) in candidate dim
        topk_idx = torch.gather(cand_idx, 1, topk_in_cand)       # (B, K) patch idx

        # ===== 6. Multi-layer gather selected patches + neighborhood pool =====
        selected_per_layer = []
        region_tokens_per_layer = [] if self.part_bcnn_use_region_tokens else None
        for pat in patch_list:
            Bp, N, Dp = pat.shape
            idx_expand = topk_idx.unsqueeze(-1).expand(-1, -1, Dp)
            anchor = torch.gather(pat, 1, idx_expand)            # (B, K, D)
            if region_tokens_per_layer is not None:
                core_tokens, _ = gather_neighborhood_tokens(
                    pat, topk_idx, grid_size,
                    radius=self.part_bcnn_region_radius,
                )
                if (
                    self.part_bcnn_multiscale_region_tokens
                    and self.part_bcnn_context_radius > self.part_bcnn_region_radius
                ):
                    context_tokens, _ = gather_neighborhood_tokens(
                        pat, topk_idx, grid_size,
                        radius=self.part_bcnn_context_radius,
                        inner_radius=self.part_bcnn_region_radius,
                    )
                    if self.part_bcnn_scale_embed is not None:
                        core_tokens = core_tokens + self.part_bcnn_scale_embed[0].view(1, 1, 1, Dp)
                        context_tokens = context_tokens + self.part_bcnn_scale_embed[1].view(1, 1, 1, Dp)
                    region_tokens = torch.cat([core_tokens, context_tokens], dim=2)
                else:
                    region_tokens = core_tokens
                region_tokens_per_layer.append(region_tokens)
            if self.part_pool_alpha > 0.0:
                neigh = gather_neighborhood_pool(
                    pat, topk_idx, grid_size,
                    radius=self.part_pool_radius,
                    mode=self.part_pool_mode,
                    scores=cls_to_patches,
                )
                sel = anchor + self.part_pool_alpha * (neigh - anchor)
            else:
                sel = anchor
            selected_per_layer.append(sel)

        if len(selected_per_layer) >= 2:
            mid_parts_768 = selected_per_layer[min(1, len(selected_per_layer) - 1)]
            deep_parts_768 = selected_per_layer[-1]
            parts_768 = self.cross_layer_alignment_mlp(
                torch.cat([mid_parts_768, deep_parts_768], dim=-1)
            )
        else:
            parts_768 = selected_per_layer[-1]

        part_region_tokens_768 = None
        if region_tokens_per_layer is not None:
            part_region_tokens_768 = torch.stack(region_tokens_per_layer, dim=3).mean(dim=3)
            Bp, Kp, Mp, Dp = part_region_tokens_768.shape
            part_region_tokens_768 = part_region_tokens_768.reshape(Bp, Kp * Mp, Dp)

        # ===== 7. Cross-Attention CLS<-Parts =====
        parts = self.parts_proj(parts_768)
        attn_w_last = None
        for i, blk in enumerate(self.cross_blocks):
            if i == len(self.cross_blocks) - 1:
                q, attn_w_last = blk(q, parts, return_attn=True)
            else:
                q = blk(q, parts)
        attended = q.squeeze(1)
        up = self.up_proj(attended)

        rows = (topk_idx // grid_size).float()
        cols = (topk_idx % grid_size).float()
        part_positions = torch.stack([rows, cols], dim=-1)

        crcpl_aux = {
            'cand_idx': cand_idx,
            'cand_positions': cand_positions.float(),
            'cand_attn': cand_attn.detach(),
            'attn_norm': attn_norm.detach(),
            'rationale_score': rationale_score,
            'rationale_norm': rationale_norm.detach(),
            'select_score': select_score.detach(),
            'topk_in_cand': topk_in_cand,
            'cand_logits': cand_logits,
            'cand_gt_prob': cand_gt_prob,
            'selection_alpha': alpha.detach().reshape(()),
        }

        # ===== 8. TransBCNet five-branch fusion (no local expert) =====
        if self.use_transbcnet:
            mean_patch = patch_list[-1].mean(dim=1)
            global_feat = self.global_proj(torch.cat([global_cls, mean_patch], dim=-1))
            global_out = self.head_drop(self.global_head_norm(global_feat))
            part_out = self.head_drop(self.part_head_norm(up))

            if self.use_arcface:
                logits_global = self.global_classifier(global_out, labels=labels)
                logits_part = self.part_classifier(part_out, labels=labels)
            else:
                logits_global = self.global_classifier(global_out)
                logits_part = self.part_classifier(part_out)

            logits_dense_bcnn = None
            if self.dense_bcnn_branch is not None:
                dense_layer = self.transbcnet_dense_layer
                if dense_layer < 0:
                    dense_layer = len(patch_list) + dense_layer
                dense_layer = min(max(dense_layer, 0), len(patch_list) - 1)
                dense_tokens = self.transbcnet_bcnn_proj(patch_list[dense_layer])
                logits_dense_bcnn = self.dense_bcnn_branch(dense_tokens)

            logits_part_bcnn = None
            if self.use_part_bcnn and self.transbcnet_bcnn_proj is not None:
                part_bcnn_input = part_region_tokens_768 if part_region_tokens_768 is not None else parts_768
                part_tokens = self.transbcnet_bcnn_proj(part_bcnn_input)
                if self.part_bcnn_uses_dense:
                    logits_part_bcnn = self.dense_bcnn_branch(part_tokens)
                elif self.part_bcnn_branch is not None:
                    logits_part_bcnn = self.part_bcnn_branch(part_tokens)

            weighted_logits = [
                (logits_global, self.fusion_w_global),
                (logits_part, self.fusion_w_part),
                (logits_dense_bcnn, self.fusion_w_dense_bcnn),
                (logits_part_bcnn, self.fusion_w_part_bcnn),
            ]
            active = [(x, w) for x, w in weighted_logits if x is not None and w > 0]
            if active:
                total_w = sum(w for _, w in active)
                logits = sum(w * x for x, w in active) / max(total_w, 1e-6)
            else:
                logits = logits_global

            aux = {
                **crcpl_aux,
                'topk_idx': topk_idx,
                'cls_to_patches': cls_to_patches,
                'part_positions': part_positions,
                'parts': parts,
                'attended': attended,
                'fused_cls': global_feat,
                'proto_feat': part_out,
                'part_out': part_out,
                'scl_features': part_out,
                'attn_weights': attn_w_last,
                'logits_global': logits_global,
                'logits_part': logits_part,
                'logits_dense_bcnn': logits_dense_bcnn,
                'logits_part_bcnn': logits_part_bcnn,
            }
            return logits, aux

        # ===== 8b. Fallback: gated fusion only (no TransBCNet) =====
        gate = torch.sigmoid(self.gate_proj(torch.cat([global_cls, up], dim=-1)))
        fused_cls = gate * up + (1.0 - gate) * global_cls

        out = self.head_norm(fused_cls)
        out = self.head_drop(out)
        if self.use_arcface:
            logits = self.classifier(out, labels=labels)
        else:
            logits = self.classifier(out)

        aux = {
            **crcpl_aux,
            'topk_idx': topk_idx,
            'cls_to_patches': cls_to_patches,
            'part_positions': part_positions,
            'parts': parts,
            'attended': attended,
            'fused_cls': fused_cls,
            'proto_feat': fused_cls,
            'part_out': None,
            'scl_features': fused_cls,
            'gate': gate,
            'attn_weights': attn_w_last,
            'logits_global': None,
            'logits_part': None,
            'logits_dense_bcnn': None,
            'logits_part_bcnn': None,
        }
        return logits, aux
