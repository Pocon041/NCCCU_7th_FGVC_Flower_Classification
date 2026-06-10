"""
CR-CPL training config.

Usage:
  1. Write a Python file under configs/ that constructs a Config instance and
     binds it to a top-level name `cfg`.
  2. Run:  python train.py --config configs/v9_crcpl_full.py
  3. Only path-related fields can be overridden from the CLI; tune all
     hyperparameters in the config file itself.
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass, fields
from typing import Optional, Tuple


@dataclass
class Config:
    # ------ Data ------
    train_csv: str = '~/autodl-tmp/train_labels_NVRxqj47y8.csv'
    train_img_dir: str = '~/autodl-tmp/train'
    img_size: int = 448
    batch_size: int = 64
    num_workers: int = 8
    prefetch_factor: int = 4 # 每个 worker 提前加载的 batch 数
    cache_in_memory: bool = True
    val_split: float = 0.2
    seed: int = 42

    # ------ Augmentations (single-view path) ------
    rrc_scale: Tuple[float, float] = (0.5, 1.0)
    rotate_degrees: float = 180.0
    rotate90_p: float = 0.0
    random_hflip_p: float = 0.5
    random_vflip_p: float = 0.0
    use_randaug: bool = False
    randaug_n: int = 2
    randaug_m: int = 7
    random_erasing_p: float = 0.0
    random_erasing_scale: Tuple[float, float] = (0.02, 0.33)
    random_erasing_ratio: Tuple[float, float] = (0.3, 3.3)
    use_flower_preserving_crop: bool = False
    flower_crop_center_jitter: float = 0.25
    flower_color_jitter_p: float = 0.0
    flower_brightness: float = 0.2
    flower_contrast: float = 0.2
    flower_saturation: float = 0.15
    flower_hue: float = 0.03
    use_flower_background_aug: bool = False
    flower_background_p: float = 0.0
    flower_background_blur: Tuple[float, float] = (1.0, 4.0)
    flower_background_desat: float = 0.75
    flower_background_darken: Tuple[float, float] = (0.75, 0.95)
    flower_background_fg_scale: float = 0.78
    augment_prob: float = 0.3
    mixup_alpha: float = 0.4
    cutmix_alpha: float = 0.4
    use_crcpl_snapmix: bool = False
    mix_aug_off_last_ratio: float = 0.0
    aug_off_last_epochs: int = 0

    # ------ Model architecture ------
    layer_indices: Tuple[int, ...] = (5, 8, 11)
    num_parts: int = 6
    bottleneck_dim: int = 384
    num_heads: int = 6
    num_cross_layers: int = 3
    mlp_ratio: float = 4.0

    # ArcFace
    use_arcface: bool = True
    arcface_k: int = 1
    arcface_m: float = 0.4
    arcface_s: float = 30.0

    # TransBCNet five-branch fusion (no GLR local expert)
    use_transbcnet: bool = True
    use_dense_bcnn: bool = True
    use_part_bcnn: bool = True
    transbcnet_bcnn_dim: int = 288
    transbcnet_dense_layer: int = -2
    transbcnet_share_bcnn: bool = False
    fusion_w_global: float = 0.45
    fusion_w_part: float = 0.15
    fusion_w_dense_bcnn: float = 0.22
    fusion_w_part_bcnn: float = 0.18
    part_bcnn_use_region_tokens: bool = True
    part_bcnn_region_radius: int = 1
    part_bcnn_multiscale_region_tokens: bool = False
    part_bcnn_context_radius: int = 2
    part_bcnn_use_scale_embed: bool = False

    # Part neighborhood pool
    part_pool_alpha: float = 0.4
    part_pool_radius: int = 1
    part_pool_mode: str = 'attn'             # mean / center_weighted / attn

    # Selection / attention rollout
    nms_exclusion_radius: int = 1
    rollout_head_fusion: str = 'mean'        # mean / max

    # ------ CR-CPL ------
    use_crcpl: bool = True
    crcpl_candidate_pool_M: int = 32
    crcpl_candidate_exclusion_radius: int = 1
    crcpl_select_alpha_start: float = 1.0
    crcpl_select_alpha_end: float = 0.5
    crcpl_alpha_warmup_epochs: int = 5
    region_classifier_dim: int = 384
    region_mil_top_r: int = 4
    lambda_region_mil: float = 0.03
    lambda_nts_rank: float = 0.05
    lambda_nts_rank_warmup_epochs: int = 5   # linear warmup for lambda_nts_rank
    nts_rank_margin: float = 0.05
    nts_rank_delta: float = 0.03
    use_feature_peak_suppression: bool = True
    feat_peak_sim_threshold: float = 0.80
    feat_peak_suppress_factor: float = 0.5
    # Legacy prototype SupCon is kept for old config compatibility but is no
    # longer used by the active training path.
    use_prototype_supcon: bool = False
    proto_momentum: float = 0.99
    proto_temperature: float = 0.1
    proto_hard_topk: int = 10
    proto_easy_weight: float = 0.1
    lambda_proto_supcon: float = 0.0
    proto_warmup_epochs: int = 5
    use_part_supcon: bool = False
    lambda_part_supcon: float = 0.0
    part_supcon_temperature: float = 0.1
    part_supcon_warmup_epochs: int = 5
    lambda_decision_rank: float = 0.0
    decision_rank_warmup_epochs: int = 5
    decision_rank_margin: float = 0.05
    decision_rank_delta: float = 0.03
    decision_rank_hard_topk: int = 5
    use_gradcam_rationale: bool = False      # placeholder (Phase 4)
    lambda_gradcam_rationale: float = 0.0

    # ------ Optimizer / schedule ------
    epochs: int = 70
    warmup_epochs: int = 5
    head_lr: float = 1.5e-4
    backbone_lr: float = 3e-6
    weight_decay: float = 0.05
    unfreeze_last_n: int = 4
    llrd_decay: float = 0.75
    grad_accum_steps: int = 1
    progressive_stage_epochs: Tuple[int, ...] = ()
    progressive_img_sizes: Tuple[int, ...] = ()
    progressive_batch_sizes: Tuple[int, ...] = ()
    progressive_unfreeze_last_n: Tuple[int, ...] = ()
    progressive_head_lrs: Tuple[float, ...] = ()
    progressive_backbone_lrs: Tuple[float, ...] = ()
    progressive_warmup_epochs: Tuple[int, ...] = ()
    progressive_grad_accum_steps: Tuple[int, ...] = ()
    progressive_augment_probs: Tuple[float, ...] = ()
    progressive_mixup_alphas: Tuple[float, ...] = ()
    progressive_cutmix_alphas: Tuple[float, ...] = ()
    progressive_aug_off_last_epochs: Tuple[int, ...] = ()
    use_pmrt: bool = False
    pmrt_resolutions: Tuple[int, ...] = ()
    pmrt_probs_by_epoch: Tuple[Tuple[float, ...], ...] = ()
    pmrt_val_sizes: Tuple[int, ...] = ()
    pmrt_steps_per_epoch: int = 0
    grad_clip: float = 1.0
    use_sam: bool = False
    sam_rho: float = 0.05
    use_ema: bool = True
    ema_decay: float = 0.9995

    # ------ Loss aux weights ------
    label_smoothing: float = 0.1
    lambda_global_branch: float = 0.0
    lambda_part_branch: float = 0.0
    lambda_dense_bcnn_branch: float = 0.0
    lambda_part_bcnn_branch: float = 0.0

    # ------ Paths / ckpt ------
    checkpoint_path: str = '~/autodl-tmp/model/v6_checkpoint.pth'
    best_model_path: str = '~/autodl-tmp/model/v6_best.pth'
    swa_ckpt_dir: str = '~/autodl-tmp/model/v6_swa'
    swa_last_n: int = 5
    init_from: Optional[str] = None
    from_scratch: bool = False

    # ------ Runtime ------
    use_tta: bool = False
    compile: bool = False
    no_tf32: bool = False

    # -------- Methods --------
    def expand_paths(self) -> 'Config':
        """Apply expanduser to all path fields."""
        path_fields = [
            'train_csv', 'train_img_dir',
            'checkpoint_path', 'best_model_path', 'swa_ckpt_dir',
        ]
        for name in path_fields:
            v = getattr(self, name)
            if v:
                setattr(self, name, os.path.expanduser(v))
        if self.init_from:
            self.init_from = os.path.expanduser(self.init_from)
        return self

    def summary(self) -> str:
        lines = ['Config:']
        for f in fields(self):
            v = getattr(self, f.name)
            lines.append(f'  {f.name:<32s} = {v}')
        return '\n'.join(lines)


def load_config(path: str) -> Config:
    """Load a Config instance from a Python file (must define top-level `cfg`)."""
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f'config file not found: {path}')

    spec = importlib.util.spec_from_file_location('user_config', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load config: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, 'cfg'):
        raise AttributeError(
            f"config file {path} must define a top-level `cfg = Config(...)`"
        )
    cfg = module.cfg
    if not isinstance(cfg, Config):
        raise TypeError(f'cfg must be Config instance, got {type(cfg)}')
    return cfg
