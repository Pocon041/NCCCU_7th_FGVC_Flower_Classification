from configs.v9_crcpl_5090 import cfg


cfg.use_arcface = False
cfg.arcface_k = 1
cfg.arcface_m = 0.0
cfg.arcface_s = 16.0

cfg.rrc_scale = (0.70, 1.0)
cfg.rotate_degrees = 60
cfg.rotate90_p = 0.2
cfg.use_randaug = True
cfg.randaug_n = 2
cfg.randaug_m = 4
cfg.random_erasing_p = 0.05
cfg.random_erasing_scale = (0.02, 0.08)
cfg.augment_prob = 0.18
cfg.mixup_alpha = 0.0
cfg.cutmix_alpha = 0.30
cfg.use_crcpl_snapmix = True

cfg.fusion_w_global = 0.45
cfg.fusion_w_part = 0.20
cfg.fusion_w_dense_bcnn = 0.15
cfg.fusion_w_part_bcnn = 0.20

cfg.lambda_proto_supcon = 0.05
cfg.proto_warmup_epochs = 3
cfg.proto_temperature = 0.12
cfg.proto_hard_topk = 10
cfg.proto_easy_weight = 0.1

cfg.head_lr = 1.8e-4
cfg.backbone_lr = 3e-6
cfg.label_smoothing = 0.08
cfg.aug_off_last_epochs = 0

cfg.checkpoint_path = '~/autodl-tmp/model/v9_crcpl_5090_noarc_checkpoint.pth'
cfg.best_model_path = '~/autodl-tmp/model/v9_crcpl_5090_noarc_best.pth'
cfg.swa_ckpt_dir = '~/autodl-tmp/model/v9_crcpl_5090_noarc_swa'
