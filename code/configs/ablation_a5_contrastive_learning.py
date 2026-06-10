from dataclasses import replace

from configs.v9_crcpl_5090_noarc import cfg as _base_cfg


cfg = replace(_base_cfg)

# A5: A4 plus part-level supervised contrastive learning and decision ranking.
# BCNN stays disabled.
cfg.use_dense_bcnn = False
cfg.use_part_bcnn = False
cfg.part_bcnn_use_region_tokens = False
cfg.part_bcnn_multiscale_region_tokens = False
cfg.fusion_w_dense_bcnn = 0.0
cfg.fusion_w_part_bcnn = 0.0
cfg.lambda_dense_bcnn_branch = 0.0
cfg.lambda_part_bcnn_branch = 0.0

cfg.crcpl_select_alpha_start = 1.0
cfg.crcpl_select_alpha_end = 0.5
cfg.crcpl_alpha_warmup_epochs = 5
cfg.use_feature_peak_suppression = False
cfg.nms_exclusion_radius = 0

cfg.lambda_region_mil = 0.03
cfg.lambda_nts_rank = 0.05
cfg.lambda_nts_rank_warmup_epochs = 5
cfg.use_prototype_supcon = False
cfg.lambda_proto_supcon = 0.0
cfg.use_part_supcon = True
cfg.lambda_part_supcon = 0.01
cfg.part_supcon_temperature = 0.10
cfg.part_supcon_warmup_epochs = 3
cfg.lambda_decision_rank = 0.02
cfg.decision_rank_warmup_epochs = 5
cfg.decision_rank_margin = 0.05
cfg.decision_rank_delta = 0.03
cfg.decision_rank_hard_topk = 5

cfg.unfreeze_last_n = 0
cfg.backbone_lr = 0.0
cfg.progressive_unfreeze_last_n = ()
cfg.progressive_backbone_lrs = ()

cfg.checkpoint_path = '~/autodl-tmp/model/ablation_a5_part_scl_decision_rank_checkpoint.pth'
cfg.best_model_path = '~/autodl-tmp/model/ablation_a5_part_scl_decision_rank_best.pth'
cfg.swa_ckpt_dir = '~/autodl-tmp/model/ablation_a5_part_scl_decision_rank_swa'
