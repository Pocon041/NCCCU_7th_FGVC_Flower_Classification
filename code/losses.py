"""
CR-CPL losses.

  - region_mil_ce_loss:        train the candidate region classifier with
                                top-r MIL CE so that cand_gt_prob is reliable.
  - nts_pairwise_ranking_loss: NTS-style pairwise hinge that aligns
                                rationale_score's ranking with cand_gt_prob's.
  - supervised_contrastive_loss:
                                batch SupCon over selected part features.
  - decision_guided_selection_ranking_loss:
                                ranks rationale_score by region classifier
                                decision margins.
  - branch_ce_loss(_mixed):    TransBCNet per-branch CE supervision.
  - compute_loss(_mixed):      total loss composition.
"""
import torch
import torch.nn.functional as F


# ===========================================================================
# CR-CPL losses
# ===========================================================================
def region_mil_ce_loss(cand_logits, labels, criterion, top_r=4):
    """MIL CE over the top-r candidate regions for the ground-truth class.

    cand_logits: (B, M, C); labels: (B,).
    """
    if cand_logits is None or labels is None:
        if cand_logits is not None:
            device = cand_logits.device
        elif labels is not None:
            device = labels.device
        else:
            device = 'cpu'
        return torch.zeros([], device=device)
    if cand_logits.dim() != 3:
        raise ValueError(f"cand_logits must be (B, M, C), got {tuple(cand_logits.shape)}")
    B, M, C = cand_logits.shape
    if M == 0:
        return torch.zeros([], device=cand_logits.device)
    labels = labels.to(cand_logits.device).long()
    top_r = min(max(int(top_r), 1), M)
    gt_logits = cand_logits.gather(
        2, labels.view(B, 1, 1).expand(-1, M, 1),
    ).squeeze(-1)
    top_idx = gt_logits.detach().topk(top_r, dim=1).indices
    top_logits = cand_logits.gather(
        1, top_idx.unsqueeze(-1).expand(-1, -1, C),
    ).mean(dim=1)
    return criterion(top_logits, labels)


def nts_pairwise_ranking_loss(rationale_score, cand_gt_prob_detached,
                              margin=0.05, rank_delta=0.03):
    """NTS-style pairwise hinge: rationale_score must order the same way as
    cand_gt_prob (i.e. higher GT probability ranked higher).

    rationale_score: (B, M); cand_gt_prob_detached: (B, M) (already .detach()ed
    by the head, but we re-detach for safety).
    """
    if rationale_score is None or cand_gt_prob_detached is None:
        if rationale_score is not None:
            device = rationale_score.device
        elif cand_gt_prob_detached is not None:
            device = cand_gt_prob_detached.device
        else:
            device = 'cpu'
        return torch.zeros([], device=device)
    score = rationale_score
    target = cand_gt_prob_detached.detach()
    if score.dim() != 2 or target.dim() != 2:
        raise ValueError("rationale_score and cand_gt_prob must be (B, M)")
    score_diff = score.unsqueeze(2) - score.unsqueeze(1)
    target_diff = target.unsqueeze(2) - target.unsqueeze(1)
    valid = target_diff > float(rank_delta)
    if not valid.any():
        return torch.zeros([], device=score.device)
    loss = F.relu(float(margin) - score_diff)
    return loss[valid].mean()


def supervised_contrastive_loss(features, labels, temperature=0.1):
    """Standard supervised contrastive loss over batch features.

    features: (B, D) or (B, V, D), reduced to (B, D) by view mean.
    labels:   (B,). Anchors without same-class positives are skipped.
    """
    if features is None or labels is None:
        if features is not None:
            device = features.device
        elif labels is not None:
            device = labels.device
        else:
            device = 'cpu'
        return torch.zeros([], device=device)
    if features.dim() == 3:
        features = features.mean(dim=1)
    if features.dim() != 2:
        raise ValueError(f"features must be (B, D) or (B, V, D), got {tuple(features.shape)}")
    B = features.size(0)
    if B <= 1:
        return features.sum() * 0.0

    labels = labels.to(features.device).long().view(-1)
    if labels.numel() != B:
        raise ValueError("labels length must match feature batch size")
    features = F.normalize(features, dim=-1)
    logits = features @ features.t()
    logits = logits / max(float(temperature), 1e-6)

    eye = torch.eye(B, dtype=torch.bool, device=features.device)
    same = labels.view(B, 1).eq(labels.view(1, B))
    pos_mask = same & ~eye
    valid_anchor = pos_mask.any(dim=1)
    if not valid_anchor.any():
        return features.sum() * 0.0

    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    exp_logits = torch.exp(logits).masked_fill(eye, 0.0)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-8))
    pos_log_prob = (log_prob * pos_mask.float()).sum(dim=1) / pos_mask.sum(dim=1).clamp_min(1)
    return -pos_log_prob[valid_anchor].mean()


def decision_guided_selection_ranking_loss(rationale_score, cand_logits, labels,
                                           margin=0.05, rank_delta=0.03,
                                           hard_topk=5):
    """Rank rationale_score by region classifier decision margins.

    For each candidate region m:
        D_m = logit_y - logsumexp(top-q non-y logits)
    D is detached and used as the teacher ordering. The loss trains the
    rationale scorer to rank higher-margin regions ahead of lower-margin ones.
    """
    if rationale_score is None or cand_logits is None or labels is None:
        if rationale_score is not None:
            device = rationale_score.device
        elif cand_logits is not None:
            device = cand_logits.device
        elif labels is not None:
            device = labels.device
        else:
            device = 'cpu'
        return torch.zeros([], device=device)
    if rationale_score.dim() != 2 or cand_logits.dim() != 3:
        raise ValueError("rationale_score must be (B, M), cand_logits must be (B, M, C)")
    B, M = rationale_score.shape
    if cand_logits.size(0) != B or cand_logits.size(1) != M:
        raise ValueError("rationale_score and cand_logits batch/candidate dims must match")
    C = cand_logits.size(2)
    if C <= 1 or M <= 1:
        return rationale_score.sum() * 0.0

    labels = labels.to(cand_logits.device).long().view(-1)
    if labels.numel() != B:
        raise ValueError("labels length must match candidate batch size")
    gt = cand_logits.gather(
        2, labels.view(B, 1, 1).expand(-1, M, 1),
    ).squeeze(-1)
    wrong_logits = cand_logits.clone()
    wrong_logits.scatter_(
        2,
        labels.view(B, 1, 1).expand(-1, M, 1),
        float('-inf'),
    )
    q = min(max(int(hard_topk), 1), C - 1)
    hard_wrong = wrong_logits.topk(q, dim=2).values
    decision_margin = (gt - torch.logsumexp(hard_wrong, dim=2)).detach()

    score_diff = rationale_score.unsqueeze(2) - rationale_score.unsqueeze(1)
    target_diff = decision_margin.unsqueeze(2) - decision_margin.unsqueeze(1)
    valid = target_diff > float(rank_delta)
    if not valid.any():
        return rationale_score.sum() * 0.0
    loss = F.relu(float(margin) - score_diff)
    return loss[valid].mean()


def prototype_confusion_supcon_loss(features, labels, bank, temperature=0.1,
                                    hard_topk=10, easy_weight=0.1):
    """Prototype-based InfoNCE with hard-negative weighting.

      - Positive: same-class prototype (skipped if uninitialized).
      - Negatives: initialized prototypes from other classes.
        Top-k most similar negatives get full weight, the rest get easy_weight.

    features: (B, D) or (B, V, D)  -> reduced to (B, D) via view mean.
    labels:   (B,)
    bank:     PrototypeBank with .proto, .initialized, .get_proto()
    """
    if features is None or labels is None or bank is None:
        if features is not None:
            device = features.device
        elif labels is not None:
            device = labels.device
        else:
            device = 'cpu'
        return torch.zeros([], device=device)
    if features.dim() == 3:
        features = features.mean(dim=1)
    features = F.normalize(features, dim=-1)
    labels = labels.to(features.device).long()

    proto = bank.get_proto(normalize=True).to(features.device)
    initialized = bank.initialized.to(features.device).bool()
    if initialized.sum() <= 1:
        return torch.zeros([], device=features.device)

    # Skip samples whose positive class is not yet initialized.
    valid_pos = initialized[labels]
    if not valid_pos.any():
        return torch.zeros([], device=features.device)
    features = features[valid_pos]
    labels = labels[valid_pos]

    logits = features @ proto.t()
    logits = logits / max(float(temperature), 1e-6)
    B, C = logits.shape
    arange = torch.arange(B, device=features.device)
    pos_logits = logits[arange, labels]

    # Negatives: all initialized classes except the positive class.
    neg_mask = initialized.view(1, C).expand(B, C).clone()
    neg_mask[arange, labels] = False
    valid_neg = neg_mask.any(dim=1)
    if not valid_neg.any():
        return torch.zeros([], device=features.device)
    logits = logits[valid_neg]
    labels = labels[valid_neg]
    neg_mask = neg_mask[valid_neg]
    pos_logits = pos_logits[valid_neg]
    B = logits.size(0)

    # Hard negative weighting.
    neg_weights = torch.full_like(logits, float(easy_weight))
    neg_weights = neg_weights * neg_mask.float()
    n_init = max(int(initialized.sum().item()) - 1, 0)
    k = min(max(int(hard_topk), 0), n_init)
    if k > 0:
        hard_logits = logits.masked_fill(~neg_mask, float('-inf'))
        hard_idx = hard_logits.topk(k, dim=1).indices
        neg_weights.scatter_(1, hard_idx, 1.0)
        neg_weights = neg_weights * neg_mask.float()

    pos_exp = torch.exp(pos_logits)
    neg_exp = torch.exp(logits) * neg_weights
    denom = pos_exp + neg_exp.sum(dim=1)
    loss = -torch.log(pos_exp / denom.clamp_min(1e-8))
    return loss.mean()


# ===========================================================================
# TransBCNet per-branch CE helpers
# ===========================================================================
def branch_ce_loss(branch_logits, labels, criterion, device):
    if branch_logits is None:
        return torch.zeros([], device=device)
    return criterion(branch_logits, labels)


def _ce_per_sample(logits, labels, criterion):
    weight = getattr(criterion, 'weight', None)
    ignore_index = getattr(criterion, 'ignore_index', -100)
    label_smoothing = float(getattr(criterion, 'label_smoothing', 0.0))
    return F.cross_entropy(
        logits, labels,
        weight=weight,
        ignore_index=ignore_index,
        reduction='none',
        label_smoothing=label_smoothing,
    )


def _split_mix_weights(lam, device):
    if isinstance(lam, (tuple, list)):
        wa, wb = lam
        wa = torch.as_tensor(wa, device=device, dtype=torch.float32)
        wb = torch.as_tensor(wb, device=device, dtype=torch.float32)
        return wa, wb
    if torch.is_tensor(lam):
        wa = lam.to(device=device, dtype=torch.float32)
        return wa, 1.0 - wa
    wa = torch.tensor(float(lam), device=device)
    return wa, 1.0 - wa


def mixed_ce_loss(logits, y_a, y_b, lam, criterion):
    wa, wb = _split_mix_weights(lam, logits.device)
    if wa.dim() == 0 and (not torch.is_tensor(wb) or wb.dim() == 0):
        return wa * criterion(logits, y_a) + wb * criterion(logits, y_b)
    wa = wa.view(-1)
    wb = wb.view(-1)
    loss_a = _ce_per_sample(logits, y_a, criterion)
    loss_b = _ce_per_sample(logits, y_b, criterion)
    return (wa * loss_a + wb * loss_b).mean()


def branch_ce_loss_mixed(branch_logits, y_a, y_b, lam, criterion, device):
    if branch_logits is None:
        return torch.zeros([], device=device)
    return mixed_ce_loss(branch_logits, y_a, y_b, lam, criterion)


# ===========================================================================
# Total loss composition
# ===========================================================================
def compute_loss(logits, labels, aux, criterion,
                 # TransBCNet per-branch CE
                 lambda_global_branch=0.0,
                 lambda_part_branch=0.0,
                 lambda_dense_bcnn_branch=0.0,
                 lambda_part_bcnn_branch=0.0,
                 # CR-CPL auxiliary losses
                 lambda_region_mil=0.0,
                 lambda_nts_rank=0.0,
                 nts_rank_margin=0.05,
                 nts_rank_delta=0.03,
                 region_mil_top_r=4,
                 lambda_part_supcon=0.0,
                 part_supcon_temperature=0.1,
                 lambda_decision_rank=0.0,
                 decision_rank_margin=0.05,
                 decision_rank_delta=0.03,
                 decision_rank_hard_topk=5):
    """Total loss for non-mixed batches (CR-CPL aux losses are enabled here)."""
    loss_ce = criterion(logits, labels)

    loss_global_branch = branch_ce_loss(
        aux.get('logits_global'), labels, criterion, logits.device,
    ) if lambda_global_branch > 0 else torch.zeros([], device=logits.device)
    loss_part_branch = branch_ce_loss(
        aux.get('logits_part'), labels, criterion, logits.device,
    ) if lambda_part_branch > 0 else torch.zeros([], device=logits.device)
    loss_dense_bcnn_branch = branch_ce_loss(
        aux.get('logits_dense_bcnn'), labels, criterion, logits.device,
    ) if lambda_dense_bcnn_branch > 0 else torch.zeros([], device=logits.device)
    loss_part_bcnn_branch = branch_ce_loss(
        aux.get('logits_part_bcnn'), labels, criterion, logits.device,
    ) if lambda_part_bcnn_branch > 0 else torch.zeros([], device=logits.device)

    loss_region_mil = region_mil_ce_loss(
        aux.get('cand_logits'), labels, criterion, top_r=region_mil_top_r,
    ) if lambda_region_mil > 0 else torch.zeros([], device=logits.device)
    loss_nts_rank = nts_pairwise_ranking_loss(
        aux.get('rationale_score'), aux.get('cand_gt_prob'),
        margin=nts_rank_margin,
        rank_delta=nts_rank_delta,
    ) if lambda_nts_rank > 0 else torch.zeros([], device=logits.device)

    loss_part_supcon = supervised_contrastive_loss(
        aux.get('part_out'), labels,
        temperature=part_supcon_temperature,
    ) if lambda_part_supcon > 0 else torch.zeros([], device=logits.device)

    loss_decision_rank = decision_guided_selection_ranking_loss(
        aux.get('rationale_score'), aux.get('cand_logits'), labels,
        margin=decision_rank_margin,
        rank_delta=decision_rank_delta,
        hard_topk=decision_rank_hard_topk,
    ) if lambda_decision_rank > 0 else torch.zeros([], device=logits.device)

    loss = (loss_ce
            + lambda_global_branch * loss_global_branch
            + lambda_part_branch * loss_part_branch
            + lambda_dense_bcnn_branch * loss_dense_bcnn_branch
            + lambda_part_bcnn_branch * loss_part_bcnn_branch
            + lambda_region_mil * loss_region_mil
            + lambda_nts_rank * loss_nts_rank
            + lambda_part_supcon * loss_part_supcon
            + lambda_decision_rank * loss_decision_rank)

    parts = {
        'ce': loss_ce.item(),
        'global_branch': loss_global_branch.item(),
        'part_branch': loss_part_branch.item(),
        'dense_bcnn_branch': loss_dense_bcnn_branch.item(),
        'part_bcnn_branch': loss_part_bcnn_branch.item(),
        'region_mil': loss_region_mil.item(),
        'nts_rank': loss_nts_rank.item(),
        'part_supcon': loss_part_supcon.item(),
        'decision_rank': loss_decision_rank.item(),
        'total': loss.item(),
    }
    return loss, parts


def compute_loss_mixed(logits, y_a, y_b, lam, aux, criterion,
                       lambda_global_branch=0.0,
                       lambda_part_branch=0.0,
                       lambda_dense_bcnn_branch=0.0,
                       lambda_part_bcnn_branch=0.0):
    """Total loss for mixed batches (Mixup / CutMix).

    NOTE: CR-CPL aux losses (region_mil / nts_rank / part_supcon /
    decision_rank) are NOT
    computed on mixed batches because the GT label is ambiguous. They get
    zeroed and only resume on clean batches.
    """
    loss_ce = mixed_ce_loss(logits, y_a, y_b, lam, criterion)

    loss_global_branch = branch_ce_loss_mixed(
        aux.get('logits_global'), y_a, y_b, lam, criterion, logits.device,
    ) if lambda_global_branch > 0 else torch.zeros([], device=logits.device)
    loss_part_branch = branch_ce_loss_mixed(
        aux.get('logits_part'), y_a, y_b, lam, criterion, logits.device,
    ) if lambda_part_branch > 0 else torch.zeros([], device=logits.device)
    loss_dense_bcnn_branch = branch_ce_loss_mixed(
        aux.get('logits_dense_bcnn'), y_a, y_b, lam, criterion, logits.device,
    ) if lambda_dense_bcnn_branch > 0 else torch.zeros([], device=logits.device)
    loss_part_bcnn_branch = branch_ce_loss_mixed(
        aux.get('logits_part_bcnn'), y_a, y_b, lam, criterion, logits.device,
    ) if lambda_part_bcnn_branch > 0 else torch.zeros([], device=logits.device)

    zero = torch.zeros([], device=logits.device)
    loss = (loss_ce
            + lambda_global_branch * loss_global_branch
            + lambda_part_branch * loss_part_branch
            + lambda_dense_bcnn_branch * loss_dense_bcnn_branch
            + lambda_part_bcnn_branch * loss_part_bcnn_branch)

    parts = {
        'ce': loss_ce.item(),
        'global_branch': loss_global_branch.item(),
        'part_branch': loss_part_branch.item(),
        'dense_bcnn_branch': loss_dense_bcnn_branch.item(),
        'part_bcnn_branch': loss_part_bcnn_branch.item(),
        'region_mil': zero.item(),
        'nts_rank': zero.item(),
        'part_supcon': zero.item(),
        'decision_rank': zero.item(),
        'total': loss.item(),
    }
    return loss, parts
