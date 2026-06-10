from dataclasses import replace

from configs.v9_crcpl_5090_noarc import cfg as _base_cfg


cfg = replace(_base_cfg)

# A3: saliency region fusion only.
# Use attention top-k from the candidate pool. Do not use discriminative
# region scoring or contrastive learning.
cfg.use_dense_bcnn = False
cfg.use_part_bcnn = False
cfg.part_bcnn_use_region_tokens = False
cfg.part_bcnn_multiscale_region_tokens = False
cfg.fusion_w_dense_bcnn = 0.0
cfg.fusion_w_part_bcnn = 0.0
cfg.lambda_dense_bcnn_branch = 0.0
cfg.lambda_part_bcnn_branch = 0.0

cfg.crcpl_select_alpha_start = 1.0
cfg.crcpl_select_alpha_end = 1.0
cfg.crcpl_alpha_warmup_epochs = 0
cfg.use_feature_peak_suppression = False
cfg.nms_exclusion_radius = 0

cfg.lambda_region_mil = 0.0
cfg.lambda_nts_rank = 0.0
cfg.lambda_nts_rank_warmup_epochs = 0
cfg.use_prototype_supcon = False
cfg.lambda_proto_supcon = 0.0
cfg.proto_warmup_epochs = 0
cfg.use_part_supcon = False
cfg.lambda_part_supcon = 0.0
cfg.part_supcon_warmup_epochs = 0
cfg.lambda_decision_rank = 0.0
cfg.decision_rank_warmup_epochs = 0

cfg.unfreeze_last_n = 0
cfg.backbone_lr = 0.0
cfg.progressive_unfreeze_last_n = ()
cfg.progressive_backbone_lrs = ()

cfg.checkpoint_path = '~/autodl-tmp/model/ablation_a3_saliency_region_fusion_checkpoint.pth'
cfg.best_model_path = '~/autodl-tmp/model/ablation_a3_saliency_region_fusion_best.pth'
cfg.swa_ckpt_dir = '~/autodl-tmp/model/ablation_a3_saliency_region_fusion_swa'
