"""
v8 GLR-TransBCNet：在 v7.4 RegionPart 基础上新增 GLR Local Expert + SupCon InfoNCE。

设计动机
  - 旧 code 版本用三视图 (global + 2 local crop) + SupCon 在该数据上得到了
    比当前 v7.4/v7.5 更高的 ACC，提示 "局部 crop 重新过 backbone" 是有效信号。
  - 但旧版用 CBAM crop 不稳、loss 项过多。我们继承"全局+局部多 view + InfoNCE"
    的核心思路，把 cropper 换成 DINO attention rollout + NMS top-M，并去掉 SA/CP/FCL。
  - 把 local CLS 接入 TransBCNet 作为 Local Detail Expert，logits 参与融合，
    并对 (global, local) 双 view 做 SupCon InfoNCE。

新加项
  - use_local_expert=True，num_local_recrops=2
  - 第二次 backbone forward 在 224x224 crop 上跑（成本约原图的 1/4）
  - SCL 改成 'infonce' 模式，温度 0.07，权重小（0.05）
  - ArcFace 暂保留，先做最小变量改动；如果不显著，下一版再切到 cosine CE

注意
  - 显存：M=2 + 224 crop 比 v7.4 多约 +0.5x backbone 算力 → batch_size 减到 48 保守起步
  - lambda_local_branch=0.20 让 local 分支独立 CE 监督（与 fusion_w_local 解耦）
"""
from config import Config


cfg = Config(
    img_size=448,
    batch_size=48,
    num_workers=8,

    rrc_scale=(0.70, 1.0),
    rotate90_p=0.5,
    rotate_degrees=15,
    random_hflip_p=0.5,
    random_vflip_p=0.5,
    use_flower_preserving_crop=True,
    flower_crop_center_jitter=0.22,
    use_randaug=True,
    randaug_n=2,
    randaug_m=5,
    flower_color_jitter_p=0.45,
    flower_brightness=0.20,
    flower_contrast=0.20,
    flower_saturation=0.15,
    flower_hue=0.025,
    use_flower_background_aug=True,
    flower_background_p=0.35,
    flower_background_blur=(1.0, 4.0),
    flower_background_desat=0.70,
    flower_background_darken=(0.75, 0.95),
    flower_background_fg_scale=0.78,
    random_erasing_p=0.12,
    random_erasing_scale=(0.01, 0.08),
    random_erasing_ratio=(0.4, 2.5),
    augment_prob=0.18,
    mixup_alpha=0.0,
    cutmix_alpha=0.35,

    layer_indices=(5, 8, 11),
    num_parts=6,
    bottleneck_dim=384,
    num_heads=6,
    num_cross_layers=3,
    mlp_ratio=4.0,

    use_arcface=True,
    arcface_k=1,
    arcface_m=0.4,
    arcface_s=30.0,

    use_attn_part_selection=True,
    nms_exclusion_radius=3,
    rollout_head_fusion='mean',
    use_mmr=False,
    part_pool_alpha=0.6,
    part_pool_radius=1,
    part_pool_mode='attn',
    use_part_aux=False,
    lambda_part_aux=0.0,
    lambda_part_div=0.0,

    use_bilinear=False,
    use_transbcnet=True,
    use_dense_bcnn=True,
    use_part_bcnn=True,
    transbcnet_bcnn_dim=288,
    transbcnet_dense_layer=-2,
    transbcnet_share_bcnn=False,
    fusion_w_global=0.40,
    fusion_w_part=0.13,
    fusion_w_dense_bcnn=0.20,
    fusion_w_part_bcnn=0.15,
    part_bcnn_use_region_tokens=True,
    part_bcnn_region_radius=1,

    # v8 GLR Local Expert
    use_local_expert=True,
    num_local_recrops=2,
    local_recrop_size_px=224,
    local_recrop_scale=0.35,
    fusion_w_local=0.12,

    label_smoothing=0.1,
    lambda_orth=0.0,
    lambda_scl=0.05,                  # SupCon InfoNCE 小权重起步
    lambda_usage=0.0,
    lambda_global_branch=0.20,
    lambda_part_branch=0.10,
    lambda_dense_bcnn_branch=0.25,
    lambda_part_bcnn_branch=0.18,
    lambda_local_branch=0.20,
    scl_margin=0.1,
    scl_temperature=0.07,
    scl_mode='infonce',

    epochs=70,
    warmup_epochs=5,
    head_lr=3e-4,
    backbone_lr=1e-5,
    weight_decay=0.05,
    unfreeze_last_n=4,
    llrd_decay=0.75,
    grad_clip=1.0,
    use_ema=True,
    ema_decay=0.9995,

    use_tta=False,
    swa_last_n=0,

    checkpoint_path='~/autodl-tmp/model/v8_glr_transbcnet_ckpt.pth',
    best_model_path='~/autodl-tmp/model/v8_glr_transbcnet_best.pth',
    swa_ckpt_dir='~/autodl-tmp/model/v8_glr_transbcnet_swa',
)
