"""
Flower CR-CPL model wrapper.

The head is always the CR-CPL head (Contrastive Rationale-guided Complementary
Part Learning). GLR Local Expert and other legacy paths are removed.
"""

import torch
import torch.nn as nn

from extractor import DINOv3MultiLayerExtractor
from heads import CRCPLHead


class FlowerSRAModel(nn.Module):
    """Backbone (DINOv3 ViT-B/16) + CRCPLHead.

    No GLR Local Expert; no legacy NMS/MMR head.
    """
    def __init__(
        self,
        backbone,
        num_classes,
        layer_indices=(5, 8, 11),
        embed_dim=768,
        bottleneck_dim=384,
        num_parts=6,
        num_heads=6,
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
        # TransBCNet five-branch fusion (no local expert)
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
        # CR-CPL
        crcpl_candidate_pool_M=32,
        crcpl_candidate_exclusion_radius=1,
        crcpl_select_alpha_start=1.0,
        crcpl_select_alpha_end=0.5,
        nms_exclusion_radius=1,
        use_feature_peak_suppression=True,
        feat_peak_sim_threshold=0.80,
        feat_peak_suppress_factor=0.5,
        region_classifier_dim=384,
        rollout_head_fusion='mean',
        # Phase 4 placeholder (not instantiated)
        use_gradcam_rationale=False,
        lambda_gradcam_rationale=0.0,
    ):
        super().__init__()
        self.layer_indices = tuple(layer_indices)

        self.extractor = DINOv3MultiLayerExtractor(
            backbone,
            layer_indices,
            enable_attn_cache=True,
        )
        self.head = CRCPLHead(
            embed_dim=embed_dim,
            bottleneck_dim=bottleneck_dim,
            num_parts=num_parts,
            num_heads=num_heads,
            num_classes=num_classes,
            num_layers=len(layer_indices),
            num_cross_layers=num_cross_layers,
            mlp_ratio=mlp_ratio,
            proj_drop=proj_drop,
            attn_drop=attn_drop,
            cls_drop=cls_drop,
            use_arcface=use_arcface,
            arcface_k=arcface_k,
            arcface_m=arcface_m,
            arcface_s=arcface_s,
            use_transbcnet=use_transbcnet,
            use_dense_bcnn=use_dense_bcnn,
            use_part_bcnn=use_part_bcnn,
            transbcnet_bcnn_dim=transbcnet_bcnn_dim,
            transbcnet_dense_layer=transbcnet_dense_layer,
            transbcnet_share_bcnn=transbcnet_share_bcnn,
            fusion_w_global=fusion_w_global,
            fusion_w_part=fusion_w_part,
            fusion_w_dense_bcnn=fusion_w_dense_bcnn,
            fusion_w_part_bcnn=fusion_w_part_bcnn,
            part_pool_alpha=part_pool_alpha,
            part_pool_radius=part_pool_radius,
            part_pool_mode=part_pool_mode,
            part_bcnn_use_region_tokens=part_bcnn_use_region_tokens,
            part_bcnn_region_radius=part_bcnn_region_radius,
            part_bcnn_multiscale_region_tokens=part_bcnn_multiscale_region_tokens,
            part_bcnn_context_radius=part_bcnn_context_radius,
            part_bcnn_use_scale_embed=part_bcnn_use_scale_embed,
            rollout_head_fusion=rollout_head_fusion,
            crcpl_candidate_pool_M=crcpl_candidate_pool_M,
            crcpl_candidate_exclusion_radius=crcpl_candidate_exclusion_radius,
            crcpl_select_alpha_start=crcpl_select_alpha_start,
            crcpl_select_alpha_end=crcpl_select_alpha_end,
            nms_exclusion_radius=nms_exclusion_radius,
            use_feature_peak_suppression=use_feature_peak_suppression,
            feat_peak_sim_threshold=feat_peak_sim_threshold,
            feat_peak_suppress_factor=feat_peak_suppress_factor,
            region_classifier_dim=region_classifier_dim,
            use_gradcam_rationale=use_gradcam_rationale,
            lambda_gradcam_rationale=lambda_gradcam_rationale,
        )

    def set_current_alpha(self, value: float):
        """Drive CR-CPL alpha schedule from the training loop (per epoch)."""
        if hasattr(self.head, 'set_current_alpha'):
            self.head.set_current_alpha(value)

    def freeze_backbone(self, unfreeze_last_n=0):
        b = self.extractor.backbone
        for p in b.parameters():
            p.requires_grad = False
        if unfreeze_last_n > 0:
            n_blocks = len(b.blocks)
            for i in range(n_blocks - unfreeze_last_n, n_blocks):
                for p in b.blocks[i].parameters():
                    p.requires_grad = True
            if hasattr(b, 'norm'):
                for p in b.norm.parameters():
                    p.requires_grad = True
        self._backbone_fully_frozen = (unfreeze_last_n == 0)

    def train(self, mode=True):
        super().train(mode)
        if getattr(self, '_backbone_fully_frozen', False):
            self.extractor.backbone.eval()
        return self

    def forward(self, x, labels=None, return_aux=False):
        backbone_frozen = getattr(self, '_backbone_fully_frozen', False)
        if backbone_frozen:
            with torch.no_grad():
                layer_tokens, layer_attns = self.extractor(x, return_attns=True)
        else:
            layer_tokens, layer_attns = self.extractor(x, return_attns=True)

        cls_list, patch_list = [], []
        for tok in layer_tokens:
            cls_i, pat_i = self.extractor.split_cls_patch(tok)
            cls_list.append(cls_i)
            patch_list.append(pat_i)

        num_prefix_tokens = 1 + self.extractor.num_reg_tokens
        logits, aux = self.head(
            cls_list,
            patch_list,
            layer_attns,
            num_prefix_tokens=num_prefix_tokens,
            labels=labels,
        )

        if return_aux:
            return logits, aux
        return logits


class EMA:
    """Standard EMA with apply_shadow / restore semantics."""
    def __init__(self, model, decay=0.9995):
        self.decay = decay
        self.shadow = {}
        self.original = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                if name not in self.shadow:
                    self.shadow[name] = param.data.clone()
                    continue
                if self.shadow[name].device != param.device:
                    self.shadow[name] = self.shadow[name].to(param.device)
                new_avg = self.decay * self.shadow[name] + (1.0 - self.decay) * param.data
                self.shadow[name] = new_avg.clone()

    def to(self, device):
        for k in list(self.shadow.keys()):
            self.shadow[k] = self.shadow[k].to(device)
        for k in list(self.original.keys()):
            self.original[k] = self.original[k].to(device)
        return self

    def apply_shadow(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.original[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.original:
                param.data = self.original[name]
        self.original = {}


class TestTimeAugmentation:
    def __init__(self, use_hflip=True, use_vflip=True, use_rotate=False):
        self.use_hflip = use_hflip
        self.use_vflip = use_vflip
        self.use_rotate = use_rotate
        self.num_augments = 1
        if use_hflip:
            self.num_augments += 1
        if use_vflip:
            self.num_augments += 1
        if use_rotate:
            self.num_augments += 3

    def __call__(self, model, images):
        logits_list = [model(images)]
        if self.use_hflip:
            logits_list.append(model(torch.flip(images, dims=[3])))
        if self.use_vflip:
            logits_list.append(model(torch.flip(images, dims=[2])))
        if self.use_rotate:
            for k in (1, 2, 3):
                logits_list.append(model(torch.rot90(images, k=k, dims=[2, 3])))
        return torch.stack(logits_list).mean(dim=0)
