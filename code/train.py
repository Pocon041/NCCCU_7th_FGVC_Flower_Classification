"""
CR-CPL 训练入口。
"""
import os

_omp = os.environ.get('OMP_NUM_THREADS', '')
if not _omp.isdigit() or int(_omp) <= 0:
    os.environ['OMP_NUM_THREADS'] = '4'

import argparse
from dataclasses import asdict
from timeit import default_timer as timer

import numpy as np
import timm
import torch
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

from config import Config, load_config
from data import CSVImageDataset, FlowerPreservingRandomResizedCrop, RandomFlowerBackgroundAug, RandomRotate90
from engine import save_checkpoint, train_step, val_step
from model import EMA, FlowerSRAModel, TestTimeAugmentation


class TransformedSubset(Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform is not None:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.subset)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def make_train_transform(cfg: Config):
    tf_list = []

    if cfg.rotate90_p > 0:
        tf_list.append(RandomRotate90(p=cfg.rotate90_p))
        print(f'  RandomRotate90: p={cfg.rotate90_p}')

    if cfg.rotate_degrees > 0:
        tf_list.append(transforms.RandomRotation(cfg.rotate_degrees, fill=128))
        print(f'  RandomRotation: ±{cfg.rotate_degrees}°, fill=128')

    if cfg.use_flower_preserving_crop:
        tf_list.append(FlowerPreservingRandomResizedCrop(
            cfg.img_size,
            scale=tuple(cfg.rrc_scale),
            center_jitter=cfg.flower_crop_center_jitter,
        ))
        print(f'  FlowerPreservingRandomResizedCrop scale={tuple(cfg.rrc_scale)}, '
              f'center_jitter={cfg.flower_crop_center_jitter}')
    else:
        tf_list.append(transforms.RandomResizedCrop(cfg.img_size, scale=tuple(cfg.rrc_scale)))
        print(f'  RandomResizedCrop scale={tuple(cfg.rrc_scale)}')

    tf_list.append(transforms.RandomHorizontalFlip(p=cfg.random_hflip_p))
    if cfg.random_vflip_p > 0:
        tf_list.append(transforms.RandomVerticalFlip(p=cfg.random_vflip_p))
    print(f'  Flip: h={cfg.random_hflip_p}, v={cfg.random_vflip_p}')

    if cfg.use_randaug:
        tf_list.append(transforms.RandAugment(num_ops=cfg.randaug_n, magnitude=cfg.randaug_m))
        print(f'  RandAugment: N={cfg.randaug_n}, M={cfg.randaug_m}')
    else:
        tf_list += [
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        ]

    if cfg.flower_color_jitter_p > 0:
        tf_list.append(transforms.RandomApply([
            transforms.ColorJitter(
                brightness=cfg.flower_brightness,
                contrast=cfg.flower_contrast,
                saturation=cfg.flower_saturation,
                hue=cfg.flower_hue,
            )
        ], p=cfg.flower_color_jitter_p))
        print(f'  FlowerColorJitter: p={cfg.flower_color_jitter_p}, '
              f'b={cfg.flower_brightness}, c={cfg.flower_contrast}, '
              f's={cfg.flower_saturation}, h={cfg.flower_hue}')

    if cfg.use_flower_background_aug:
        tf_list.append(RandomFlowerBackgroundAug(
            p=cfg.flower_background_p,
            blur_radius=tuple(cfg.flower_background_blur),
            desat_strength=cfg.flower_background_desat,
            darken_factor=tuple(cfg.flower_background_darken),
            fg_scale=cfg.flower_background_fg_scale,
        ))
        print(f'  FlowerBackgroundAug: p={cfg.flower_background_p}, '
              f'fg_scale={cfg.flower_background_fg_scale}')

    tf_list += [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]

    if cfg.random_erasing_p > 0:
        tf_list.append(transforms.RandomErasing(
            p=cfg.random_erasing_p,
            scale=tuple(cfg.random_erasing_scale),
            ratio=tuple(cfg.random_erasing_ratio),
            value=0,
        ))
        print(f'  RandomErasing: p={cfg.random_erasing_p}, '
              f'scale={tuple(cfg.random_erasing_scale)}, ratio={tuple(cfg.random_erasing_ratio)}')

    return transforms.Compose(tf_list)


def make_val_transform(cfg: Config):
    return transforms.Compose([
        transforms.Resize(int(cfg.img_size * 1.15)),
        transforms.CenterCrop(cfg.img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def make_train_transform_for_size(cfg: Config, img_size: int):
    old_img_size = cfg.img_size
    cfg.img_size = int(img_size)
    try:
        return make_train_transform(cfg)
    finally:
        cfg.img_size = old_img_size


def make_val_transform_for_size(cfg: Config, img_size: int):
    old_img_size = cfg.img_size
    cfg.img_size = int(img_size)
    try:
        return make_val_transform(cfg)
    finally:
        cfg.img_size = old_img_size


def _loader_kwargs(cfg: Config):
    kwargs = dict(
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=(cfg.num_workers > 0 and not cfg.use_pmrt),
    )
    if cfg.num_workers > 0:
        kwargs['prefetch_factor'] = cfg.prefetch_factor
    return kwargs


def make_loaders(cfg: Config):
    full = CSVImageDataset(
        csv_file=cfg.train_csv,
        img_dir=cfg.train_img_dir,
        transform=None,
        cache_in_memory=cfg.cache_in_memory,
    )
    num_classes = len(full.classes)
    print(f'类别数: {num_classes}, 样本总数: {len(full)}')

    generator = torch.Generator().manual_seed(cfg.seed)
    n_val = int(cfg.val_split * len(full))
    n_train = len(full) - n_val
    train_sub, val_sub = random_split(full, [n_train, n_val], generator=generator)

    train_ds = TransformedSubset(train_sub, make_train_transform(cfg))
    val_ds = TransformedSubset(val_sub, make_val_transform(cfg))

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
        **_loader_kwargs(cfg),
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False,
        **_loader_kwargs(cfg),
    )
    return train_loader, val_loader, num_classes


def rebuild_loaders_for_stage(cfg: Config, train_loader, val_loader,
                              img_size: int, batch_size: int):
    cfg.img_size = int(img_size)
    cfg.batch_size = int(batch_size)
    train_loader.dataset.transform = make_train_transform(cfg)
    val_loader.dataset.transform = make_val_transform(cfg)
    kwargs = _loader_kwargs(cfg)
    train_loader = DataLoader(
        train_loader.dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
        **kwargs,
    )
    val_loader = DataLoader(
        val_loader.dataset, batch_size=cfg.batch_size, shuffle=False, drop_last=False,
        **kwargs,
    )
    return train_loader, val_loader


class PMRTBatchLoader:
    def __init__(self, loaders_by_size, probs, steps_per_epoch):
        self.loaders_by_size = dict(loaders_by_size)
        self.resolutions = tuple(self.loaders_by_size.keys())
        probs = np.asarray(probs, dtype=np.float64)
        if probs.size != len(self.resolutions):
            raise ValueError(f'PMRT probs length {probs.size} != resolutions {self.resolutions}')
        if probs.sum() <= 0:
            probs = np.zeros_like(probs)
            probs[-1] = 1.0
        self.probs = probs / probs.sum()
        self.steps_per_epoch = int(steps_per_epoch)

    def __len__(self):
        return self.steps_per_epoch

    def __iter__(self):
        iters = {size: iter(loader) for size, loader in self.loaders_by_size.items()}
        for _ in range(self.steps_per_epoch):
            size = int(np.random.choice(self.resolutions, p=self.probs))
            try:
                batch = next(iters[size])
            except StopIteration:
                iters[size] = iter(self.loaders_by_size[size])
                batch = next(iters[size])
            yield batch


def _make_loader_from_subset(cfg: Config, subset, transform, batch_size: int,
                             shuffle: bool, drop_last: bool):
    ds = TransformedSubset(subset, transform)
    return DataLoader(
        ds, batch_size=int(batch_size), shuffle=shuffle, drop_last=drop_last,
        **_loader_kwargs(cfg),
    )


def build_pmrt_train_loaders(cfg: Config, train_loader):
    resolutions = tuple(int(x) for x in cfg.pmrt_resolutions)
    if not resolutions:
        raise ValueError('use_pmrt=True requires cfg.pmrt_resolutions')
    train_subset = train_loader.dataset.subset
    loaders = {}
    for size in resolutions:
        print(f'  PMRT train transform: img={size}')
        tf = make_train_transform_for_size(cfg, size)
        loaders[size] = _make_loader_from_subset(
            cfg, train_subset, tf, cfg.batch_size, shuffle=True, drop_last=True,
        )
    return loaders


def build_pmrt_val_loaders(cfg: Config, val_loader):
    val_sizes = tuple(int(x) for x in (cfg.pmrt_val_sizes or cfg.pmrt_resolutions))
    if not val_sizes:
        val_sizes = (int(cfg.img_size),)
    val_subset = val_loader.dataset.subset
    loaders = {}
    for size in val_sizes:
        tf = make_val_transform_for_size(cfg, size)
        loaders[size] = _make_loader_from_subset(
            cfg, val_subset, tf, cfg.batch_size, shuffle=False, drop_last=False,
        )
    return loaders


def pmrt_probs_for_epoch(cfg: Config, epoch: int):
    schedule = tuple(cfg.pmrt_probs_by_epoch)
    if not schedule:
        probs = np.ones(len(cfg.pmrt_resolutions), dtype=np.float64)
    else:
        probs = np.asarray(schedule[min(epoch, len(schedule) - 1)], dtype=np.float64)
    if probs.sum() <= 0:
        probs = np.zeros_like(probs)
        probs[-1] = 1.0
    probs = probs / probs.sum()
    return tuple(float(x) for x in probs)


def format_pmrt_probs(resolutions, probs):
    return ', '.join(f'p{int(size)}={prob:.2f}' for size, prob in zip(resolutions, probs))


def pmrt_steps_per_epoch(cfg: Config, loaders_by_size):
    if cfg.pmrt_steps_per_epoch and cfg.pmrt_steps_per_epoch > 0:
        return int(cfg.pmrt_steps_per_epoch)
    primary_size = max(loaders_by_size.keys())
    return len(loaders_by_size[primary_size])


def _unwrap_model(model):
    return getattr(model, '_orig_mod', model)


def _sync_ema_from_model(ema, model, decay):
    if ema is None:
        return None
    return EMA(_unwrap_model(model), decay=decay)


def set_model_current_alpha(model, alpha: float):
    core = _unwrap_model(model)
    if hasattr(core, 'set_current_alpha'):
        core.set_current_alpha(alpha)


def crcpl_alpha_for_epoch(cfg: Config, epoch: int):
    warmup = max(int(cfg.crcpl_alpha_warmup_epochs), 1)
    progress = min(max(epoch / warmup, 0.0), 1.0)
    return float(
        cfg.crcpl_select_alpha_start
        + (cfg.crcpl_select_alpha_end - cfg.crcpl_select_alpha_start) * progress
    )


def nts_lambda_for_epoch(cfg: Config, epoch: int):
    warmup = int(cfg.lambda_nts_rank_warmup_epochs)
    if warmup <= 0:
        return float(cfg.lambda_nts_rank)
    return float(cfg.lambda_nts_rank) * min((epoch + 1) / warmup, 1.0)


def part_supcon_lambda_for_epoch(cfg: Config, epoch: int):
    if not bool(cfg.use_part_supcon):
        return 0.0
    if int(cfg.part_supcon_warmup_epochs) > 0 and epoch < int(cfg.part_supcon_warmup_epochs):
        return 0.0
    return float(cfg.lambda_part_supcon)


def decision_rank_lambda_for_epoch(cfg: Config, epoch: int):
    warmup = int(cfg.decision_rank_warmup_epochs)
    if warmup <= 0:
        return float(cfg.lambda_decision_rank)
    return float(cfg.lambda_decision_rank) * min((epoch + 1) / warmup, 1.0)


def make_model(cfg: Config, num_classes: int) -> FlowerSRAModel:
    print(f'加载 DINOv3-Base (img_size={cfg.img_size}) ...')
    create_kwargs = dict(pretrained=True, num_classes=0, img_size=cfg.img_size)
    if cfg.progressive_img_sizes or cfg.use_pmrt:
        create_kwargs['dynamic_img_size'] = True
    try:
        base = timm.create_model('timm/vit_base_patch16_dinov3.lvd1689m', **create_kwargs)
    except TypeError:
        create_kwargs.pop('dynamic_img_size', None)
        base = timm.create_model('timm/vit_base_patch16_dinov3.lvd1689m', **create_kwargs)

    n_blocks = len(base.blocks)
    print(f'ViT blocks 数: {n_blocks}')
    for idx in cfg.layer_indices:
        assert 0 <= idx < n_blocks, f'layer_indices 中 {idx} 越界（共 {n_blocks} 层）'

    model = FlowerSRAModel(
        backbone=base,
        num_classes=num_classes,
        layer_indices=tuple(cfg.layer_indices),
        embed_dim=768,
        bottleneck_dim=cfg.bottleneck_dim,
        num_parts=cfg.num_parts,
        num_heads=cfg.num_heads,
        num_cross_layers=cfg.num_cross_layers,
        mlp_ratio=cfg.mlp_ratio,
        use_arcface=cfg.use_arcface,
        arcface_k=cfg.arcface_k,
        arcface_m=cfg.arcface_m,
        arcface_s=cfg.arcface_s,
        use_transbcnet=cfg.use_transbcnet,
        use_dense_bcnn=cfg.use_dense_bcnn,
        use_part_bcnn=cfg.use_part_bcnn,
        transbcnet_bcnn_dim=cfg.transbcnet_bcnn_dim,
        transbcnet_dense_layer=cfg.transbcnet_dense_layer,
        transbcnet_share_bcnn=cfg.transbcnet_share_bcnn,
        fusion_w_global=cfg.fusion_w_global,
        fusion_w_part=cfg.fusion_w_part,
        fusion_w_dense_bcnn=cfg.fusion_w_dense_bcnn,
        fusion_w_part_bcnn=cfg.fusion_w_part_bcnn,
        part_pool_alpha=cfg.part_pool_alpha,
        part_pool_radius=cfg.part_pool_radius,
        part_pool_mode=cfg.part_pool_mode,
        part_bcnn_use_region_tokens=cfg.part_bcnn_use_region_tokens,
        part_bcnn_region_radius=cfg.part_bcnn_region_radius,
        part_bcnn_multiscale_region_tokens=cfg.part_bcnn_multiscale_region_tokens,
        part_bcnn_context_radius=cfg.part_bcnn_context_radius,
        part_bcnn_use_scale_embed=cfg.part_bcnn_use_scale_embed,
        rollout_head_fusion=cfg.rollout_head_fusion,
        crcpl_candidate_pool_M=cfg.crcpl_candidate_pool_M,
        crcpl_candidate_exclusion_radius=cfg.crcpl_candidate_exclusion_radius,
        crcpl_select_alpha_start=cfg.crcpl_select_alpha_start,
        crcpl_select_alpha_end=cfg.crcpl_select_alpha_end,
        nms_exclusion_radius=cfg.nms_exclusion_radius,
        use_feature_peak_suppression=cfg.use_feature_peak_suppression,
        feat_peak_sim_threshold=cfg.feat_peak_sim_threshold,
        feat_peak_suppress_factor=cfg.feat_peak_suppress_factor,
        region_classifier_dim=cfg.region_classifier_dim,
        use_gradcam_rationale=cfg.use_gradcam_rationale,
        lambda_gradcam_rationale=cfg.lambda_gradcam_rationale,
    )

    if cfg.use_arcface:
        print(f'  ArcFace: SubCenter K={cfg.arcface_k}, m={cfg.arcface_m}, s={cfg.arcface_s}')
    print(f'  CRCPLHead: K={cfg.num_parts}, M={cfg.crcpl_candidate_pool_M}, '
          f'alpha={cfg.crcpl_select_alpha_start}->{cfg.crcpl_select_alpha_end}, '
          f'alpha_warmup={cfg.crcpl_alpha_warmup_epochs}')
    print(f'  Candidate exclusion={cfg.crcpl_candidate_exclusion_radius}, '
          f'selection exclusion={cfg.nms_exclusion_radius}, '
          f'feature_peak={cfg.use_feature_peak_suppression}')
    print(f'  TransBCNet: dense_bcnn={cfg.use_dense_bcnn}, part_bcnn={cfg.use_part_bcnn}, '
          f'bcnn_dim={cfg.transbcnet_bcnn_dim}, dense_layer={cfg.transbcnet_dense_layer}')
    print(f'  TransBCNet fusion: global={cfg.fusion_w_global}, part={cfg.fusion_w_part}, '
          f'dense_bcnn={cfg.fusion_w_dense_bcnn}, part_bcnn={cfg.fusion_w_part_bcnn}')
    if cfg.part_bcnn_use_region_tokens:
        print(f'  PartBCNN region tokens: radius={cfg.part_bcnn_region_radius}')
    if cfg.part_bcnn_multiscale_region_tokens:
        print(f'  PartBCNN multiscale context: radius={cfg.part_bcnn_context_radius}, '
              f'scale_embed={cfg.part_bcnn_use_scale_embed}')
    if cfg.part_pool_alpha > 0.0:
        print(f'  Part neighborhood pool: alpha={cfg.part_pool_alpha}, '
              f'radius={cfg.part_pool_radius}, mode={cfg.part_pool_mode}')
    print(f'  CR-CPL losses: region_mil={cfg.lambda_region_mil}, '
          f'nts_rank={cfg.lambda_nts_rank} warmup={cfg.lambda_nts_rank_warmup_epochs}, '
          f'part_supcon={cfg.lambda_part_supcon} warmup={cfg.part_supcon_warmup_epochs}, '
          f'decision_rank={cfg.lambda_decision_rank} warmup={cfg.decision_rank_warmup_epochs}')

    model.freeze_backbone(unfreeze_last_n=cfg.unfreeze_last_n)
    return model


def build_param_groups(model, head_lr, backbone_lr, weight_decay, llrd_decay=1.0):
    head_params = []
    block_params = {}
    backbone_other = []

    for name, param in _unwrap_model(model).named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith('extractor.backbone.blocks.'):
            try:
                block_idx = int(name.split('.')[3])
            except (IndexError, ValueError):
                backbone_other.append(param)
                continue
            block_params.setdefault(block_idx, []).append(param)
        elif name.startswith('extractor.backbone'):
            backbone_other.append(param)
        else:
            head_params.append(param)

    groups = []
    if block_params:
        last_idx = max(block_params.keys())
        if llrd_decay >= 1.0 - 1e-8:
            all_block_p = []
            for idx in sorted(block_params.keys()):
                all_block_p.extend(block_params[idx])
            groups.append({'params': all_block_p, 'lr': backbone_lr,
                           'weight_decay': weight_decay, 'name': 'backbone'})
        else:
            for idx in sorted(block_params.keys()):
                distance = last_idx - idx
                lr = backbone_lr * (llrd_decay ** distance)
                groups.append({'params': block_params[idx], 'lr': lr,
                               'weight_decay': weight_decay, 'name': f'backbone_blk{idx}'})

    if backbone_other:
        groups.append({'params': backbone_other, 'lr': backbone_lr,
                       'weight_decay': weight_decay, 'name': 'backbone_other'})
    if head_params:
        groups.append({'params': head_params, 'lr': head_lr,
                       'weight_decay': weight_decay, 'name': 'head'})
    return groups


def make_optimizer(cfg: Config, model, total_epochs=None, warmup_epochs=None):
    groups = build_param_groups(
        model, cfg.head_lr, cfg.backbone_lr, cfg.weight_decay,
        llrd_decay=cfg.llrd_decay,
    )

    if cfg.llrd_decay < 1.0 - 1e-8:
        print(f'  LLRD 启用 (decay={cfg.llrd_decay}), 共 {len(groups)} 个 param groups:')
        for g in groups:
            n_p = sum(p.numel() for p in g['params'])
            print(f"    {g['name']:<20s} lr={g['lr']:.2e}  params={n_p:,}")
    else:
        for g in groups:
            n_p = sum(p.numel() for p in g['params'])
            print(f"  参数组 {g['name']}: lr={g['lr']:.2e}, params={n_p:,}")

    if cfg.use_sam:
        from optim_utils import SAM
        optimizer = SAM(groups, base_optimizer=AdamW,
                        rho=cfg.sam_rho, weight_decay=cfg.weight_decay)
        print(f'优化器: SAM(AdamW), rho={cfg.sam_rho}')
    else:
        optimizer = AdamW(groups, weight_decay=cfg.weight_decay, betas=(0.9, 0.999))
        print('优化器: AdamW')

    sched_epochs = int(total_epochs) if total_epochs is not None else cfg.epochs
    sched_warmup = int(warmup_epochs) if warmup_epochs is not None else cfg.warmup_epochs
    sched_warmup = min(max(sched_warmup, 1), max(sched_epochs - 1, 1))
    warmup = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=sched_warmup)
    cosine = CosineAnnealingLR(
        optimizer, T_max=max(sched_epochs - sched_warmup, 1), eta_min=1e-7,
    )
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[sched_warmup])
    return optimizer, scheduler


def load_init_weights(model, ema, init_from_path: str, ema_decay: float, device):
    print(f'[init_from] 加载初始化权重: {init_from_path}')
    ckpt = torch.load(init_from_path, map_location='cpu', weights_only=False)
    sd = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    cur_model = _unwrap_model(model)
    cur_sd = cur_model.state_dict()
    filtered = {}
    skipped = []
    for k, v in sd.items():
        kk = k.removeprefix('_orig_mod.')
        if kk in cur_sd and cur_sd[kk].shape == v.shape:
            filtered[kk] = v
        elif kk in cur_sd:
            skipped.append((kk, tuple(v.shape), tuple(cur_sd[kk].shape)))
    missing, unexpected = cur_model.load_state_dict(filtered, strict=False)
    print(f'  loaded: {len(filtered)} | missing: {len(missing)} | '
          f'unexpected: {len(unexpected)} | shape_mismatch: {len(skipped)}')
    if skipped:
        print('  shape mismatch (跳过，使用新模型初始化):')
        for k, old, new in skipped[:8]:
            print(f'    {k}: ckpt={old} -> model={new}')
    if ema is not None:
        ema = EMA(cur_model, decay=ema_decay)
        ema.to(device)
    return ema


def resume_from_checkpoint(model, optimizer, scheduler, ema, ckpt_path: str, device, prototype_bank=None):
    print(f'加载 checkpoint: {ckpt_path}')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cur_model = _unwrap_model(model)
    try:
        state = {k.removeprefix('_orig_mod.'): v for k, v in ckpt['model_state_dict'].items()}
        cur_model.load_state_dict(state)
    except RuntimeError as e:
        err_lines = str(e).split('\n')[:8]
        print('\n[ERROR] checkpoint 架构跟当前 model 不一致：')
        for line in err_lines:
            print(f'  {line}')
        print('\n建议：加 --from_scratch，或改 checkpoint_path，或用 --init_from 仅加载可兼容权重。')
        raise SystemExit(1)

    if hasattr(optimizer, 'base_optimizer'):
        optimizer.base_optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    else:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])

    if ckpt.get('scheduler_state_dict') is not None:
        try:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        except Exception as e:
            print(f'  scheduler 状态恢复失败 (忽略): {e}')

    start_epoch = int(ckpt['epoch'])
    best_val_acc = float(ckpt['best_val_acc'])
    results = ckpt['results']

    if ema is not None and 'ema_shadow' in ckpt:
        ema.shadow = {k.removeprefix('_orig_mod.'): v for k, v in ckpt['ema_shadow'].items()}
        ema.to(device)
    if prototype_bank is not None and 'prototype_bank_state_dict' in ckpt:
        prototype_bank.load_state_dict(ckpt['prototype_bank_state_dict'])
        print('  PrototypeBank 已恢复')

    print(f'从 epoch {start_epoch} 继续训练，当前最佳 acc={best_val_acc:.2f}')
    return start_epoch, best_val_acc, results, ema


def state_dict_to_cpu(state_dict):
    return {k: v.detach().cpu().clone() if torch.is_tensor(v) else v
            for k, v in state_dict.items()}


def _stage_value(values, stage_idx, fallback):
    if values and stage_idx < len(values):
        return values[stage_idx]
    return fallback


def progressive_stage_for_epoch(cfg: Config, epoch: int):
    starts = tuple(cfg.progressive_stage_epochs)
    if not starts or not cfg.progressive_img_sizes:
        return None
    stage_idx = 0
    for i, start in enumerate(starts):
        if epoch >= int(start):
            stage_idx = i
    return min(stage_idx, len(cfg.progressive_img_sizes) - 1)


def progressive_stage_bounds(cfg: Config, stage_idx: int):
    starts = tuple(int(x) for x in cfg.progressive_stage_epochs)
    if not starts:
        return 0, cfg.epochs
    stage_start = starts[stage_idx] if stage_idx < len(starts) else 0
    stage_end = starts[stage_idx + 1] if stage_idx + 1 < len(starts) else cfg.epochs
    return stage_start, stage_end


def set_model_input_size(model, img_size: int):
    core_model = _unwrap_model(model)
    backbone = core_model.extractor.backbone
    size_tuple = (int(img_size), int(img_size))
    if hasattr(backbone, 'dynamic_img_size'):
        backbone.dynamic_img_size = True
    patch_embed = getattr(backbone, 'patch_embed', None)
    if patch_embed is not None:
        if hasattr(patch_embed, 'strict_img_size'):
            patch_embed.strict_img_size = False
        if hasattr(patch_embed, 'img_size'):
            patch_embed.img_size = size_tuple
        patch_size = getattr(patch_embed, 'patch_size', 16)
        patch_h = patch_size[0] if isinstance(patch_size, tuple) else int(patch_size)
        patch_w = patch_size[1] if isinstance(patch_size, tuple) else int(patch_size)
        if hasattr(patch_embed, 'grid_size') and patch_h > 0 and patch_w > 0:
            patch_embed.grid_size = (size_tuple[0] // patch_h, size_tuple[1] // patch_w)
        if hasattr(patch_embed, 'num_patches') and hasattr(patch_embed, 'grid_size'):
            patch_embed.num_patches = patch_embed.grid_size[0] * patch_embed.grid_size[1]
    if hasattr(backbone, 'img_size'):
        backbone.img_size = size_tuple


def apply_progressive_stage(cfg: Config, model, train_loader, val_loader,
                            stage_idx: int, device: str):
    img_size = int(_stage_value(cfg.progressive_img_sizes, stage_idx, cfg.img_size))
    batch_size = int(_stage_value(cfg.progressive_batch_sizes, stage_idx, cfg.batch_size))
    cfg.unfreeze_last_n = int(_stage_value(
        cfg.progressive_unfreeze_last_n, stage_idx, cfg.unfreeze_last_n,
    ))
    cfg.head_lr = float(_stage_value(cfg.progressive_head_lrs, stage_idx, cfg.head_lr))
    cfg.backbone_lr = float(_stage_value(
        cfg.progressive_backbone_lrs, stage_idx, cfg.backbone_lr,
    ))
    cfg.grad_accum_steps = int(_stage_value(
        cfg.progressive_grad_accum_steps, stage_idx, cfg.grad_accum_steps,
    ))

    core_model = _unwrap_model(model)
    set_model_input_size(model, img_size)
    core_model.freeze_backbone(unfreeze_last_n=cfg.unfreeze_last_n)
    train_loader, val_loader = rebuild_loaders_for_stage(
        cfg, train_loader, val_loader, img_size=img_size, batch_size=batch_size,
    )
    stage_start, stage_end = progressive_stage_bounds(cfg, stage_idx)
    stage_epochs = max(stage_end - stage_start, 1)
    stage_warmup = int(_stage_value(
        cfg.progressive_warmup_epochs, stage_idx, cfg.warmup_epochs,
    ))
    optimizer, scheduler = make_optimizer(
        cfg, model, total_epochs=stage_epochs, warmup_epochs=stage_warmup,
    )
    model.to(device)
    print(f'  Progressive stage {stage_idx + 1}: img={cfg.img_size}, '
          f'batch={cfg.batch_size}, accum={cfg.grad_accum_steps}, '
          f'unfreeze_last_n={cfg.unfreeze_last_n}, '
          f'head_lr={cfg.head_lr:.2e}, backbone_lr={cfg.backbone_lr:.2e}, '
          f'warmup={stage_warmup}')
    return train_loader, val_loader, optimizer, scheduler


def epoch_mix_params(cfg: Config, epoch: int):
    stage_idx = progressive_stage_for_epoch(cfg, epoch)
    if stage_idx is not None and cfg.progressive_augment_probs:
        augment_prob = float(_stage_value(cfg.progressive_augment_probs, stage_idx, cfg.augment_prob))
        mixup_alpha = float(_stage_value(cfg.progressive_mixup_alphas, stage_idx, cfg.mixup_alpha))
        cutmix_alpha = float(_stage_value(cfg.progressive_cutmix_alphas, stage_idx, cfg.cutmix_alpha))
        off_last = int(_stage_value(cfg.progressive_aug_off_last_epochs, stage_idx, 0))
        if off_last > 0:
            _, stage_end = progressive_stage_bounds(cfg, stage_idx)
            if epoch >= max(stage_end - off_last, 0):
                return 0.0, 0.0, 0.0
        return augment_prob, mixup_alpha, cutmix_alpha

    if cfg.aug_off_last_epochs > 0 and epoch >= max(cfg.epochs - int(cfg.aug_off_last_epochs), 0):
        return 0.0, 0.0, 0.0
    if cfg.mix_aug_off_last_ratio > 0:
        cutoff = int(cfg.epochs * (1.0 - cfg.mix_aug_off_last_ratio))
        if epoch >= cutoff:
            return 0.0, 0.0, 0.0
    return cfg.augment_prob, cfg.mixup_alpha, cfg.cutmix_alpha


def _pmrt_epoch_mix_params(cfg: Config, epoch: int):
    if cfg.aug_off_last_epochs > 0 and epoch >= max(cfg.epochs - int(cfg.aug_off_last_epochs), 0):
        return 0.0, 0.0, 0.0
    if cfg.mix_aug_off_last_ratio > 0:
        cutoff = int(cfg.epochs * (1.0 - cfg.mix_aug_off_last_ratio))
        if epoch >= cutoff:
            return 0.0, 0.0, 0.0
    return cfg.augment_prob, cfg.mixup_alpha, cfg.cutmix_alpha


def _lr_summary(optimizer):
    if len(optimizer.param_groups) <= 3:
        lrs = ', '.join([f"{g['lr']:.2e}" for g in optimizer.param_groups])
        return f'lr=[{lrs}]'
    head_lrs = [g['lr'] for g in optimizer.param_groups if g.get('name') == 'head']
    bb_lrs = [g['lr'] for g in optimizer.param_groups if g.get('name') != 'head']
    head_lr = head_lrs[0] if head_lrs else 0.0
    if not bb_lrs:
        return f'lr=[head={head_lr:.2e}]'
    return f'lr=[head={head_lr:.2e}, bb_max={max(bb_lrs):.2e}, bb_min={min(bb_lrs):.2e}]'


def _save_best_model(cfg, model, ema, cfg_dict, val_acc, epoch, extra=None):
    core_model = _unwrap_model(model)
    if ema is not None:
        ema.apply_shadow(core_model)
        model_state = state_dict_to_cpu(core_model.state_dict())
        ema.restore(core_model)
    else:
        model_state = state_dict_to_cpu(core_model.state_dict())
    payload = {
        'model_state_dict': model_state,
        'cfg': cfg_dict,
        'best_val_acc': val_acc,
        'epoch': epoch + 1,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, cfg.best_model_path)
    del payload, model_state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _save_swa_model(cfg, model, ema, epoch):
    core_model = _unwrap_model(model)
    swa_path = os.path.join(cfg.swa_ckpt_dir, f'swa_epoch_{epoch + 1}.pth')
    if ema is not None:
        ema.apply_shadow(core_model)
        sd = state_dict_to_cpu(core_model.state_dict())
        ema.restore(core_model)
    else:
        sd = state_dict_to_cpu(core_model.state_dict())
    torch.save({'model_state_dict': sd, 'epoch': epoch + 1}, swa_path)
    del sd
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _train_one_epoch_with_cfg(cfg, model, loader, criterion, optimizer, ema,
                              sam_instance, prototype_bank, device, epoch,
                              augment_params):
    aug_prob_now, mixup_alpha_now, cutmix_alpha_now = augment_params
    lambda_nts_rank_now = nts_lambda_for_epoch(cfg, epoch)
    lambda_part_supcon_now = part_supcon_lambda_for_epoch(cfg, epoch)
    lambda_decision_rank_now = decision_rank_lambda_for_epoch(cfg, epoch)
    return train_step(
        model, loader, criterion,
        optimiser=None if sam_instance is not None else optimizer,
        device=device,
        augment_prob=aug_prob_now,
        mixup_alpha=mixup_alpha_now,
        cutmix_alpha=cutmix_alpha_now,
        use_crcpl_snapmix=cfg.use_crcpl_snapmix,
        ema=ema,
        sam=sam_instance,
        lambda_global_branch=cfg.lambda_global_branch,
        lambda_part_branch=cfg.lambda_part_branch,
        lambda_dense_bcnn_branch=cfg.lambda_dense_bcnn_branch,
        lambda_part_bcnn_branch=cfg.lambda_part_bcnn_branch,
        lambda_region_mil=cfg.lambda_region_mil,
        lambda_nts_rank=lambda_nts_rank_now,
        nts_rank_margin=cfg.nts_rank_margin,
        nts_rank_delta=cfg.nts_rank_delta,
        region_mil_top_r=cfg.region_mil_top_r,
        lambda_part_supcon=lambda_part_supcon_now,
        part_supcon_temperature=cfg.part_supcon_temperature,
        lambda_decision_rank=lambda_decision_rank_now,
        decision_rank_margin=cfg.decision_rank_margin,
        decision_rank_delta=cfg.decision_rank_delta,
        decision_rank_hard_topk=cfg.decision_rank_hard_topk,
        grad_clip=cfg.grad_clip,
        grad_accum_steps=cfg.grad_accum_steps,
        use_arcface=cfg.use_arcface,
    )


def fit_pmrt(cfg: Config, model, train_loader, val_loader,
             optimizer, scheduler, ema, tta_aug, criterion,
             start_epoch: int, best_val_acc: float, results: dict,
             prototype_bank, device: str):
    sam_instance = optimizer if cfg.use_sam else None
    resolutions = tuple(int(x) for x in cfg.pmrt_resolutions)
    val_sizes = tuple(int(x) for x in (cfg.pmrt_val_sizes or cfg.pmrt_resolutions))
    primary_val_size = max(val_sizes) if val_sizes else int(cfg.img_size)

    print('\n' + '=' * 60)
    print('开始 PMRT-lite 训练 CR-CPL')
    print('=' * 60)
    print(f'  PMRT resolutions={resolutions}, val_sizes={val_sizes}, primary_val={primary_val_size}')

    set_model_input_size(model, max(resolutions))
    pmrt_train_loaders = build_pmrt_train_loaders(cfg, train_loader)
    pmrt_val_loaders = build_pmrt_val_loaders(cfg, val_loader)
    steps = pmrt_steps_per_epoch(cfg, pmrt_train_loaders)
    print(f'  PMRT steps_per_epoch={steps}, batch={cfg.batch_size}, accum={cfg.grad_accum_steps}')

    t0 = timer()
    for epoch in range(start_epoch, cfg.epochs):
        probs = pmrt_probs_for_epoch(cfg, epoch)
        pmrt_loader = PMRTBatchLoader(pmrt_train_loaders, probs, steps)
        alpha_now = crcpl_alpha_for_epoch(cfg, epoch)
        set_model_current_alpha(model, alpha_now)
        aug_params = _pmrt_epoch_mix_params(cfg, epoch)
        lambda_nts_rank_now = nts_lambda_for_epoch(cfg, epoch)
        lambda_part_supcon_now = part_supcon_lambda_for_epoch(cfg, epoch)
        lambda_decision_rank_now = decision_rank_lambda_for_epoch(cfg, epoch)
        print(f'\nEpoch {epoch + 1}/{cfg.epochs} | alpha={alpha_now:.3f} '
              f'| nts_w={lambda_nts_rank_now:.4f} | scl_w={lambda_part_supcon_now:.4f} '
              f'| drank_w={lambda_decision_rank_now:.4f} '
              f'| PMRT {format_pmrt_probs(resolutions, probs)} '
              f'| aug_p={aug_params[0]:.2f} | accum={cfg.grad_accum_steps}')

        train_loss, train_acc = _train_one_epoch_with_cfg(
            cfg, model, pmrt_loader, criterion, optimizer, ema,
            sam_instance, prototype_bank, device, epoch, aug_params,
        )

        val_metrics = {}
        for size, loader in pmrt_val_loaders.items():
            set_model_input_size(model, size)
            val_metrics[size] = val_step(
                model, loader, criterion, device,
                use_tta=cfg.use_tta, tta_augmenter=tta_aug,
                use_ema=cfg.use_ema, ema=ema,
            )
        set_model_input_size(model, max(resolutions))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        scheduler.step()
        val_loss, val_acc = val_metrics[primary_val_size]
        val_avg_acc = float(np.mean([acc for _, acc in val_metrics.values()]))
        val_parts = '  |  '.join(
            f'val@{size} loss={loss:.4f} acc={acc:.2f}'
            for size, (loss, acc) in sorted(val_metrics.items())
        )
        print(f'训练 loss={train_loss:.4f} acc={train_acc:.2f} | '
              f'{val_parts} | avg_acc={val_avg_acc:.2f} | {_lr_summary(optimizer)}')

        results.setdefault('train_loss', []).append(train_loss)
        results.setdefault('train_acc', []).append(train_acc)
        results.setdefault('val_loss', []).append(val_loss)
        results.setdefault('val_acc', []).append(val_acc)
        results.setdefault('pmrt_val_avg_acc', []).append(val_avg_acc)
        for size, (loss, acc) in val_metrics.items():
            results.setdefault(f'val{size}_loss', []).append(loss)
            results.setdefault(f'val{size}_acc', []).append(acc)

        cfg_dict = asdict(cfg)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            _save_best_model(
                cfg, model, ema, cfg_dict, val_acc, epoch,
                extra={
                    'best_val_size': primary_val_size,
                    'pmrt_val_metrics': {
                        str(size): {'loss': loss, 'acc': acc}
                        for size, (loss, acc) in val_metrics.items()
                    },
                },
            )
            print(f'  保存新最佳模型 val@{primary_val_size} acc={val_acc:.2f}')

        save_checkpoint(epoch + 1, _unwrap_model(model), optimizer, scheduler,
                        best_val_acc, results, ema, cfg.checkpoint_path,
                        cfg_dict=cfg_dict, prototype_bank=prototype_bank)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if epoch >= cfg.epochs - cfg.swa_last_n:
            _save_swa_model(cfg, model, ema, epoch)

    print(f'\nPMRT-lite 训练完成，耗时 {timer() - t0:.1f}s，最佳 val@{primary_val_size} acc={best_val_acc:.2f}')


def fit(cfg: Config, model, train_loader, val_loader,
        optimizer, scheduler, ema, tta_aug, criterion,
        start_epoch: int, best_val_acc: float, results: dict,
        prototype_bank, device: str):
    if cfg.use_pmrt:
        return fit_pmrt(
            cfg, model, train_loader, val_loader,
            optimizer, scheduler, ema, tta_aug, criterion,
            start_epoch, best_val_acc, results, prototype_bank, device,
        )

    sam_instance = optimizer if cfg.use_sam else None
    print('\n' + '=' * 60)
    print('开始训练 CR-CPL')
    print('=' * 60)
    t0 = timer()
    active_stage = None

    for epoch in range(start_epoch, cfg.epochs):
        stage_idx = progressive_stage_for_epoch(cfg, epoch)
        if stage_idx is not None and stage_idx != active_stage:
            train_loader, val_loader, optimizer, scheduler = apply_progressive_stage(
                cfg, model, train_loader, val_loader, stage_idx, device,
            )
            sam_instance = optimizer if cfg.use_sam else None
            active_stage = stage_idx

        alpha_now = crcpl_alpha_for_epoch(cfg, epoch)
        set_model_current_alpha(model, alpha_now)
        aug_params = epoch_mix_params(cfg, epoch)
        lambda_nts_rank_now = nts_lambda_for_epoch(cfg, epoch)
        lambda_part_supcon_now = part_supcon_lambda_for_epoch(cfg, epoch)
        lambda_decision_rank_now = decision_rank_lambda_for_epoch(cfg, epoch)
        print(f'\nEpoch {epoch + 1}/{cfg.epochs} | alpha={alpha_now:.3f} '
              f'| nts_w={lambda_nts_rank_now:.4f} | scl_w={lambda_part_supcon_now:.4f} '
              f'| drank_w={lambda_decision_rank_now:.4f} '
              f'| img={cfg.img_size} | aug_p={aug_params[0]:.2f} | accum={cfg.grad_accum_steps}')

        train_loss, train_acc = _train_one_epoch_with_cfg(
            cfg, model, train_loader, criterion, optimizer, ema,
            sam_instance, prototype_bank, device, epoch, aug_params,
        )

        val_loss, val_acc = val_step(
            model, val_loader, criterion, device,
            use_tta=cfg.use_tta, tta_augmenter=tta_aug,
            use_ema=cfg.use_ema, ema=ema,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        scheduler.step()
        print(f'训练 loss={train_loss:.4f} acc={train_acc:.2f} | '
              f'验证 loss={val_loss:.4f} acc={val_acc:.2f} | {_lr_summary(optimizer)}')

        results.setdefault('train_loss', []).append(train_loss)
        results.setdefault('train_acc', []).append(train_acc)
        results.setdefault('val_loss', []).append(val_loss)
        results.setdefault('val_acc', []).append(val_acc)

        cfg_dict = asdict(cfg)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            _save_best_model(cfg, model, ema, cfg_dict, val_acc, epoch)
            print(f'  保存新最佳模型 acc={val_acc:.2f}')

        save_checkpoint(epoch + 1, _unwrap_model(model), optimizer, scheduler,
                        best_val_acc, results, ema, cfg.checkpoint_path,
                        cfg_dict=cfg_dict, prototype_bank=prototype_bank)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if epoch >= cfg.epochs - cfg.swa_last_n:
            _save_swa_model(cfg, model, ema, epoch)

    print(f'\n训练完成，耗时 {timer() - t0:.1f}s，最佳 acc={best_val_acc:.2f}')


def parse_cli():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, required=True,
                   help='configs/*.py 的路径，文件内必须定义 cfg = Config(...)')
    p.add_argument('--checkpoint_path', type=str, default=None,
                   help='覆盖 cfg.checkpoint_path')
    p.add_argument('--best_model_path', type=str, default=None,
                   help='覆盖 cfg.best_model_path')
    p.add_argument('--init_from', type=str, default=None,
                   help='覆盖 cfg.init_from')
    p.add_argument('--from_scratch', action='store_true', default=False,
                   help='覆盖 cfg.from_scratch=True，强制忽略已有 checkpoint')
    return p.parse_args()


def setup_runtime(cfg: Config) -> str:
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    np.random.seed(cfg.seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'设备: {device}')

    if device == 'cuda':
        torch.backends.cudnn.benchmark = True
        if not cfg.no_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print('  TF32: on (matmul + cudnn)')
        try:
            torch.set_float32_matmul_precision('high')
        except Exception:
            pass
        print('  cudnn.benchmark: on')
        print(f'  CUDA: {torch.version.cuda} | device: {torch.cuda.get_device_name(0)}')
    return device


def main():
    cli = parse_cli()
    cfg = load_config(cli.config)

    if cli.checkpoint_path is not None:
        cfg.checkpoint_path = cli.checkpoint_path
    if cli.best_model_path is not None:
        cfg.best_model_path = cli.best_model_path
    if cli.init_from is not None:
        cfg.init_from = cli.init_from
    if cli.from_scratch:
        cfg.from_scratch = True

    cfg.expand_paths()

    print(f'使用 config: {cli.config}')
    print(f'训练 CSV: {cfg.train_csv}')
    print(f'训练图片: {cfg.train_img_dir}')
    print(f'checkpoint: {cfg.checkpoint_path}')
    print(f'best model: {cfg.best_model_path}')
    print(f'SWA dir: {cfg.swa_ckpt_dir}')

    device = setup_runtime(cfg)
    train_loader, val_loader, num_classes = make_loaders(cfg)
    model = make_model(cfg, num_classes)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    n_total = n_train + n_frozen
    print(f'可训练 {n_train:,} / 冻结 {n_frozen:,} / 总 {n_total:,}')
    print(f'可训练占比: {n_train / n_total * 100:.2f}%')

    model = model.to(device)
    if cfg.compile and hasattr(torch, 'compile'):
        print('  torch.compile: on')
        try:
            model = torch.compile(model, mode='reduce-overhead')
        except Exception as e:
            print(f'  compile 失败已回退: {e}')

    prototype_bank = None

    criterion = CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer, scheduler = make_optimizer(cfg, model)
    ema = EMA(_unwrap_model(model), decay=cfg.ema_decay) if cfg.use_ema else None
    tta_aug = TestTimeAugmentation(use_hflip=True, use_vflip=True, use_rotate=False) if cfg.use_tta else None

    start_epoch = 0
    best_val_acc = 0.0
    results = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    if cfg.init_from is not None:
        ema = load_init_weights(model, ema, cfg.init_from, cfg.ema_decay, device)
        print('[init_from] 从 epoch 0 开始训练，optimizer/scheduler 重置')
    elif cfg.from_scratch:
        print(f'[from_scratch] 强制从头训练，忽略已有 checkpoint: {cfg.checkpoint_path}')
    elif os.path.exists(cfg.checkpoint_path):
        start_epoch, best_val_acc, results, ema = resume_from_checkpoint(
            model, optimizer, scheduler, ema, cfg.checkpoint_path, device,
            prototype_bank=prototype_bank,
        )

    os.makedirs(os.path.dirname(cfg.checkpoint_path) or '.', exist_ok=True)
    os.makedirs(os.path.dirname(cfg.best_model_path) or '.', exist_ok=True)
    os.makedirs(cfg.swa_ckpt_dir, exist_ok=True)

    fit(cfg, model, train_loader, val_loader,
        optimizer, scheduler, ema, tta_aug, criterion,
        start_epoch, best_val_acc, results, prototype_bank, device)


if __name__ == '__main__':
    main()
