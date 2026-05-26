"""
CR-CPL training engine.

  - accuracy_fn / rand_bbox: utility helpers.
  - train_step:  one CR-CPL training epoch (no multicrop, no SCL, no GLR).
  - val_step:    sample-weighted validation.
  - save_checkpoint.
"""
import numpy as np
import torch
from tqdm.auto import tqdm

from losses import compute_loss, compute_loss_mixed


def _unwrap_model(model):
    return getattr(model, '_orig_mod', model)


# ===========================================================================
# Utilities
# ===========================================================================
def accuracy_fn(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    if y_pred.size(0) != y_true.size(0):
        raise ValueError("prediction and label length mismatch")
    correct = torch.eq(y_pred, y_true).sum().item()
    return (correct / len(y_true)) * 100


def rand_bbox(size, lam):
    """CutMix bbox: lam decides the crop ratio."""
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2


def _semantic_grid_from_aux(aux):
    if aux is None:
        return None
    cls_to_patches = aux.get('cls_to_patches')
    if cls_to_patches is None or cls_to_patches.dim() != 2:
        return None
    B, N = cls_to_patches.shape
    grid_size = int(round(N ** 0.5))
    if grid_size * grid_size != N:
        return None
    sem = cls_to_patches.float().clamp_min(0.0)
    cand_idx = aux.get('cand_idx')
    select_score = aux.get('select_score')
    if cand_idx is not None and select_score is not None:
        cand_map = torch.zeros_like(sem)
        cand_map.scatter_add_(1, cand_idx.long(), select_score.float().clamp_min(0.0))
        sem = sem + cand_map
    denom = sem.sum(dim=1, keepdim=True)
    uniform = torch.full_like(sem, 1.0 / max(N, 1))
    sem = torch.where(denom > 1e-8, sem / denom.clamp_min(1e-8), uniform)
    return sem.view(B, grid_size, grid_size)


def _box_semantic_mass(sem, bbx1, bby1, bbx2, bby2, height, width):
    _, gh, gw = sem.shape
    r1 = int(np.floor(float(bbx1) * gh / max(int(height), 1)))
    r2 = int(np.ceil(float(bbx2) * gh / max(int(height), 1)))
    c1 = int(np.floor(float(bby1) * gw / max(int(width), 1)))
    c2 = int(np.ceil(float(bby2) * gw / max(int(width), 1)))
    r1 = max(min(r1, gh - 1), 0)
    c1 = max(min(c1, gw - 1), 0)
    r2 = max(min(r2, gh), r1 + 1)
    c2 = max(min(c2, gw), c1 + 1)
    return sem[:, r1:r2, c1:c2].sum(dim=(1, 2)).clamp(0.0, 1.0)


def _crcpl_snapmix_weights(model, X, idx, bbx1, bby1, bbx2, bby2):
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            _, aux = model(X, return_aux=True)
    finally:
        if was_training:
            model.train()
    sem = _semantic_grid_from_aux(aux)
    if sem is None:
        return None
    mass = _box_semantic_mass(sem, bbx1, bby1, bbx2, bby2, X.size(2), X.size(3))
    wa = (1.0 - mass).clamp(0.0, 1.0)
    wb = mass[idx].clamp(0.0, 1.0)
    total = (wa + wb).clamp_min(1e-6)
    return wa / total, wb / total


# ===========================================================================
# Training step (single CR-CPL path)
# ===========================================================================
def train_step(model, loader, criterion, optimiser, device,
               augment_prob=0.3, mixup_alpha=0.4, cutmix_alpha=0.4,
               use_crcpl_snapmix=False,
               ema=None, sam=None,
               # TransBCNet per-branch CE
               lambda_global_branch=0.0,
               lambda_part_branch=0.0,
               lambda_dense_bcnn_branch=0.0,
               lambda_part_bcnn_branch=0.0,
               # CR-CPL aux losses
               lambda_region_mil=0.0,
               lambda_nts_rank=0.0,
               nts_rank_margin=0.05,
               nts_rank_delta=0.03,
               region_mil_top_r=4,
               lambda_proto_supcon=0.0,
               prototype_bank=None,
               proto_temperature=0.1,
               proto_hard_topk=10,
               proto_easy_weight=0.1,
               # Optimization
               grad_clip=None, use_arcface=True,
               grad_accum_steps=1):
    """Run one CR-CPL training epoch.

    Notes:
      - mixed batches (Mixup / CutMix) skip CR-CPL aux losses by design
        (cand_gt_prob is undefined when the GT label is mixed).
      - prototype bank is updated only on clean batches with fused_cls.
      - use_arcface only affects whether labels are forwarded into the head
        on clean batches (ArcFace adds margin to GT class logit). Mixed
        batches always run inference path (labels=None), then compute mixed
        CE against (y_a, y_b, lam).
    """
    model.train()
    grad_accum_steps = max(int(grad_accum_steps), 1)
    if sam is not None:
        grad_accum_steps = 1
    if sam is None and optimiser is not None:
        optimiser.zero_grad()

    sum_loss, sum_acc, nb = 0.0, 0.0, 0
    sum_ce = 0.0
    sum_global_branch = sum_part_branch = 0.0
    sum_dense_bcnn_branch = sum_part_bcnn_branch = 0.0
    sum_region_mil = sum_nts_rank = sum_proto_supcon = 0.0

    pbar = tqdm(loader, desc='train')

    for step, (X, y) in enumerate(pbar):
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)

        can_cutmix = cutmix_alpha > 0
        can_mixup = mixup_alpha > 0
        use_aug = (can_cutmix or can_mixup) and (np.random.rand() < augment_prob)

        if use_aug:
            if can_cutmix and can_mixup:
                use_cutmix = np.random.rand() < 0.5
            else:
                use_cutmix = can_cutmix
            if use_cutmix:
                lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
                idx = torch.randperm(X.size(0), device=device)
                y_a, y_b = y, y[idx]
                bbx1, bby1, bbx2, bby2 = rand_bbox(X.size(), lam)
                semantic_lam = (
                    _crcpl_snapmix_weights(model, X, idx, bbx1, bby1, bbx2, bby2)
                    if use_crcpl_snapmix else None
                )
                X[:, :, bbx1:bbx2, bby1:bby2] = X[idx, :, bbx1:bbx2, bby1:bby2]
                if semantic_lam is not None:
                    lam = semantic_lam
                else:
                    lam = 1.0 - ((bbx2 - bbx1) * (bby2 - bby1) / (X.size(-1) * X.size(-2)))
            else:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                idx = torch.randperm(X.size(0), device=device)
                y_a, y_b = y, y[idx]
                X = lam * X + (1.0 - lam) * X[idx]

            def closure():
                # mixed batch: do not pass labels (no ArcFace margin); CR-CPL
                # auxiliary losses are zeroed inside compute_loss_mixed.
                logits, aux = model(X, return_aux=True)
                loss, parts = compute_loss_mixed(
                    logits, y_a, y_b, lam, aux, criterion,
                    lambda_global_branch=lambda_global_branch,
                    lambda_part_branch=lambda_part_branch,
                    lambda_dense_bcnn_branch=lambda_dense_bcnn_branch,
                    lambda_part_bcnn_branch=lambda_part_bcnn_branch,
                )
                return loss, parts, logits, aux
        else:
            def closure():
                logits, aux = model(X, labels=y, return_aux=True)
                loss, parts = compute_loss(
                    logits, y, aux, criterion,
                    lambda_global_branch=lambda_global_branch,
                    lambda_part_branch=lambda_part_branch,
                    lambda_dense_bcnn_branch=lambda_dense_bcnn_branch,
                    lambda_part_bcnn_branch=lambda_part_bcnn_branch,
                    lambda_region_mil=lambda_region_mil,
                    lambda_nts_rank=lambda_nts_rank,
                    nts_rank_margin=nts_rank_margin,
                    nts_rank_delta=nts_rank_delta,
                    region_mil_top_r=region_mil_top_r,
                    lambda_proto_supcon=lambda_proto_supcon,
                    prototype_bank=prototype_bank,
                    proto_temperature=proto_temperature,
                    proto_hard_topk=proto_hard_topk,
                    proto_easy_weight=proto_easy_weight,
                )
                return loss, parts, logits, aux

        did_step = False
        if sam is not None:
            loss, parts, logits, aux = closure()
            loss.backward()
            sam.first_step(zero_grad=True)
            loss2, _, _, _ = closure()
            loss2.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            sam.second_step(zero_grad=True)
            did_step = True
        else:
            loss, parts, logits, aux = closure()
            (loss / grad_accum_steps).backward()
            should_step = ((step + 1) % grad_accum_steps == 0) or ((step + 1) == len(loader))
            if should_step:
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimiser.step()
                optimiser.zero_grad()
                did_step = True

        if did_step and ema is not None:
            ema.update(_unwrap_model(model))

        # Prototype update only on clean batches (mixed batches have ambiguous labels).
        if did_step and prototype_bank is not None and (not use_aug):
            fused_proto = aux.get('proto_feat', aux.get('fused_cls')) if aux is not None else None
            if fused_proto is not None:
                prototype_bank.update(fused_proto, y)

        preds = logits.argmax(dim=1)
        acc = accuracy_fn(preds, y)
        sum_loss += parts['total']
        sum_acc += acc
        sum_ce += parts['ce']
        sum_global_branch += parts.get('global_branch', 0.0)
        sum_part_branch += parts.get('part_branch', 0.0)
        sum_dense_bcnn_branch += parts.get('dense_bcnn_branch', 0.0)
        sum_part_bcnn_branch += parts.get('part_bcnn_branch', 0.0)
        sum_region_mil += parts.get('region_mil', 0.0)
        sum_nts_rank += parts.get('nts_rank', 0.0)
        sum_proto_supcon += parts.get('proto_supcon', 0.0)
        nb += 1

        denom = max(nb, 1)
        pbar.set_postfix({
            'loss': f"{sum_loss / denom:.3f}",
            'ce': f"{sum_ce / denom:.3f}",
            'g': f"{sum_global_branch / denom:.3f}",
            'db': f"{sum_dense_bcnn_branch / denom:.3f}",
            'pb': f"{sum_part_bcnn_branch / denom:.3f}",
            'mil': f"{sum_region_mil / denom:.3f}",
            'nts': f"{sum_nts_rank / denom:.3f}",
            'pcon': f"{sum_proto_supcon / denom:.3f}",
            'acc': f"{sum_acc / denom:.2f}",
        })

    return sum_loss / max(nb, 1), sum_acc / max(nb, 1)


# ===========================================================================
# Validation
# ===========================================================================
@torch.no_grad()
def val_step(model, loader, criterion, device,
             use_tta=True, tta_augmenter=None,
             use_ema=True, ema=None):
    """Sample-weighted validation (val loader often has drop_last=False)."""
    model.eval()
    sum_loss = 0.0
    correct = 0
    n_samples = 0

    if use_ema and ema is not None:
        ema.apply_shadow(_unwrap_model(model))

    try:
        for X, y in tqdm(loader, desc='val'):
            X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
            bs = X.size(0)

            if use_tta and tta_augmenter is not None:
                logits = tta_augmenter(model, X)
            else:
                logits = model(X)

            loss = criterion(logits, y)
            sum_loss += loss.item() * bs
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            n_samples += bs
    finally:
        if use_ema and ema is not None:
            ema.restore(_unwrap_model(model))

    if n_samples == 0:
        return 0.0, 0.0
    return sum_loss / n_samples, correct / n_samples * 100.0


# ===========================================================================
# Checkpoint
# ===========================================================================
def save_checkpoint(epoch, model, optimizer, scheduler, best_val_acc, results, ema, path,
                    cfg_dict=None, prototype_bank=None):
    """Save training checkpoint. cfg_dict (dataclasses.asdict(cfg)) is bundled
    so reload knows the exact training hyperparameters."""
    ckpt = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
        'best_val_acc': best_val_acc,
        'results': results,
    }
    if cfg_dict is not None:
        ckpt['cfg'] = cfg_dict
    if ema is not None:
        ckpt['ema_shadow'] = ema.shadow
    if prototype_bank is not None:
        ckpt['prototype_bank_state_dict'] = prototype_bank.state_dict()
    torch.save(ckpt, path)
