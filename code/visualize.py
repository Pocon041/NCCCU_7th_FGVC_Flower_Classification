"""
CR-CPL 可视化分析脚本。

功能：
  1. 复现训练时 val_split，在验证集上前向推理
  2. 输出 per-class accuracy、branch agreement、混淆矩阵、错误样本
  3. 可视化 CR-CPL candidate pool / selected parts / attention rollout
  4. 从 checkpoint 中绘制训练曲线
"""
import argparse
import json
import os
from collections import Counter

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm.auto import tqdm

from data import CSVImageDataset
from model import FlowerSRAModel


DEFAULT_DATA_ROOT = os.path.expanduser('~/autodl-tmp')
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_plot_style():
    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'axes.grid': True,
        'grid.alpha': 0.25,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'font.size': 10,
    })


class SubsetWrapper(torch.utils.data.Dataset):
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', type=str, default=os.path.join(DEFAULT_DATA_ROOT, 'model/v9_crcpl_full_best.pth'))
    p.add_argument('--train_csv', type=str, default=os.path.join(DEFAULT_DATA_ROOT, 'train_labels_NVRxqj47y8.csv'))
    p.add_argument('--train_img_dir', type=str, default=os.path.join(DEFAULT_DATA_ROOT, 'train'))
    p.add_argument('--output_dir', type=str, default=os.path.join(DEFAULT_DATA_ROOT, 'viz_v9_crcpl'))
    p.add_argument('--img_size', type=int, default=None)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num_part_vis', type=int, default=16)
    p.add_argument('--top_n_confusion', type=int, default=20)
    p.add_argument('--use_tta', action='store_true', default=False)
    return p.parse_args()


def _load_ckpt(ckpt_path):
    ckpt_path = os.path.expanduser(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if isinstance(ckpt, dict):
        cfg = ckpt.get('cfg', {}) if isinstance(ckpt.get('cfg'), dict) else {}
        sd = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    else:
        cfg, sd = {}, ckpt
    sd = {k.removeprefix('_orig_mod.'): v for k, v in sd.items()}
    return ckpt, cfg, sd


def _cfg_get(cfg, key, default):
    return cfg[key] if key in cfg else default


def make_val_loader(args):
    full = CSVImageDataset(
        csv_file=os.path.expanduser(args.train_csv),
        img_dir=os.path.expanduser(args.train_img_dir),
        transform=None,
        cache_in_memory=False,
    )
    generator = torch.Generator().manual_seed(args.seed)
    n_val = int(0.2 * len(full))
    n_train = len(full) - n_val
    _, val_sub = random_split(full, [n_train, n_val], generator=generator)
    transform = transforms.Compose([
        transforms.Resize(int(args.img_size * 1.15)),
        transforms.CenterCrop(args.img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    loader = DataLoader(
        SubsetWrapper(val_sub, transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    return loader, full.classes


def detect_crcpl_ckpt(sd):
    has_crcpl = any(
        k.startswith('head.rationale_scorer')
        or k.startswith('head.region_proj')
        or k.startswith('head.region_classifier')
        for k in sd.keys()
    )
    if not has_crcpl:
        raise RuntimeError('当前 visualize.py 只支持 code_v6 CR-CPL checkpoint')


def infer_arcface_k(sd, num_classes, cfg):
    candidates = [
        sd.get('head.global_classifier.weight'),
        sd.get('head.classifier.weight'),
    ]
    for w in candidates:
        if w is not None and w.dim() == 2 and w.shape[0] % num_classes == 0:
            return int(w.shape[0] // num_classes)
    return int(_cfg_get(cfg, 'arcface_k', 1))


def build_model_and_load_ckpt(args, num_classes, device):
    ckpt, cfg, sd = _load_ckpt(args.ckpt)
    detect_crcpl_ckpt(sd)
    if args.img_size is None:
        args.img_size = int(_cfg_get(cfg, 'img_size', 448))

    arcface_k = infer_arcface_k(sd, num_classes, cfg)
    bcnn_proj_w = sd.get('head.transbcnet_bcnn_proj.1.weight')
    transbcnet_bcnn_dim = int(bcnn_proj_w.shape[0]) if bcnn_proj_w is not None else int(_cfg_get(cfg, 'transbcnet_bcnn_dim', 288))

    base = timm.create_model(
        'timm/vit_base_patch16_dinov3.lvd1689m',
        pretrained=False,
        num_classes=0,
        img_size=args.img_size,
    )
    model = FlowerSRAModel(
        backbone=base,
        num_classes=num_classes,
        layer_indices=tuple(_cfg_get(cfg, 'layer_indices', (5, 8, 11))),
        embed_dim=768,
        bottleneck_dim=int(_cfg_get(cfg, 'bottleneck_dim', 384)),
        num_parts=int(_cfg_get(cfg, 'num_parts', 6)),
        num_heads=int(_cfg_get(cfg, 'num_heads', 6)),
        num_cross_layers=int(_cfg_get(cfg, 'num_cross_layers', 3)),
        mlp_ratio=float(_cfg_get(cfg, 'mlp_ratio', 4.0)),
        use_arcface=bool(_cfg_get(cfg, 'use_arcface', True)),
        arcface_k=arcface_k,
        arcface_m=float(_cfg_get(cfg, 'arcface_m', 0.4)),
        arcface_s=float(_cfg_get(cfg, 'arcface_s', 30.0)),
        use_transbcnet=bool(_cfg_get(cfg, 'use_transbcnet', True)),
        use_dense_bcnn=bool(_cfg_get(cfg, 'use_dense_bcnn', True)),
        use_part_bcnn=bool(_cfg_get(cfg, 'use_part_bcnn', True)),
        transbcnet_bcnn_dim=transbcnet_bcnn_dim,
        transbcnet_dense_layer=int(_cfg_get(cfg, 'transbcnet_dense_layer', -2)),
        transbcnet_share_bcnn=bool(_cfg_get(cfg, 'transbcnet_share_bcnn', False)),
        fusion_w_global=float(_cfg_get(cfg, 'fusion_w_global', 0.45)),
        fusion_w_part=float(_cfg_get(cfg, 'fusion_w_part', 0.15)),
        fusion_w_dense_bcnn=float(_cfg_get(cfg, 'fusion_w_dense_bcnn', 0.22)),
        fusion_w_part_bcnn=float(_cfg_get(cfg, 'fusion_w_part_bcnn', 0.18)),
        part_pool_alpha=float(_cfg_get(cfg, 'part_pool_alpha', 0.4)),
        part_pool_radius=int(_cfg_get(cfg, 'part_pool_radius', 1)),
        part_pool_mode=str(_cfg_get(cfg, 'part_pool_mode', 'attn')),
        part_bcnn_use_region_tokens=bool(_cfg_get(cfg, 'part_bcnn_use_region_tokens', True)),
        part_bcnn_region_radius=int(_cfg_get(cfg, 'part_bcnn_region_radius', 1)),
        part_bcnn_multiscale_region_tokens=bool(_cfg_get(cfg, 'part_bcnn_multiscale_region_tokens', False)),
        part_bcnn_context_radius=int(_cfg_get(cfg, 'part_bcnn_context_radius', 2)),
        part_bcnn_use_scale_embed=bool(_cfg_get(cfg, 'part_bcnn_use_scale_embed', False)),
        rollout_head_fusion=str(_cfg_get(cfg, 'rollout_head_fusion', 'mean')),
        crcpl_candidate_pool_M=int(_cfg_get(cfg, 'crcpl_candidate_pool_M', 32)),
        crcpl_candidate_exclusion_radius=int(_cfg_get(cfg, 'crcpl_candidate_exclusion_radius', 1)),
        crcpl_select_alpha_start=float(_cfg_get(cfg, 'crcpl_select_alpha_start', 1.0)),
        crcpl_select_alpha_end=float(_cfg_get(cfg, 'crcpl_select_alpha_end', 0.5)),
        nms_exclusion_radius=int(_cfg_get(cfg, 'nms_exclusion_radius', 1)),
        use_feature_peak_suppression=bool(_cfg_get(cfg, 'use_feature_peak_suppression', True)),
        feat_peak_sim_threshold=float(_cfg_get(cfg, 'feat_peak_sim_threshold', 0.80)),
        feat_peak_suppress_factor=float(_cfg_get(cfg, 'feat_peak_suppress_factor', 0.5)),
        region_classifier_dim=int(_cfg_get(cfg, 'region_classifier_dim', 384)),
        use_gradcam_rationale=bool(_cfg_get(cfg, 'use_gradcam_rationale', False)),
        lambda_gradcam_rationale=float(_cfg_get(cfg, 'lambda_gradcam_rationale', 0.0)),
    )
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f'loaded ckpt: missing={len(missing)}, unexpected={len(unexpected)}')
    if missing:
        print(f'  missing[:8]: {missing[:8]}')
    if unexpected:
        print(f'  unexpected[:8]: {unexpected[:8]}')
    if isinstance(ckpt, dict) and 'best_val_acc' in ckpt:
        print(f"checkpoint best_val_acc={ckpt['best_val_acc']}")
    model.to(device).eval()
    return model, cfg, ckpt


def denorm_img(tensor_chw):
    x = tensor_chw.detach().cpu().clone()
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    x = (x * std + mean).clamp(0, 1)
    return x.permute(1, 2, 0).numpy()


@torch.no_grad()
def forward_val(model, val_loader, device, num_classes):
    rows = []
    images = []
    labels_all = []
    logits_all = []
    aux_cache = []

    for X, y in tqdm(val_loader, desc='val inference'):
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits, aux = model(X, return_aux=True)
        prob = F.softmax(logits, dim=-1)
        pred = logits.argmax(dim=1)

        branch_preds = {}
        for name in ('global', 'part', 'dense_bcnn', 'part_bcnn'):
            key = f'logits_{name}'
            if aux.get(key) is not None:
                branch_preds[name] = aux[key].argmax(dim=1).detach().cpu()

        for i in range(X.size(0)):
            row = {
                'label': int(y[i].item()),
                'pred': int(pred[i].item()),
                'correct': bool(pred[i].item() == y[i].item()),
                'confidence': float(prob[i, pred[i]].item()),
                'selection_alpha': float(aux.get('selection_alpha', torch.tensor(float('nan'))).item()),
            }
            for name, p in branch_preds.items():
                row[f'pred_{name}'] = int(p[i].item())
            rows.append(row)
            images.append(X[i].detach().cpu())
            labels_all.append(int(y[i].item()))
            logits_all.append(logits[i].detach().cpu())
            aux_cache.append({
                'topk_idx': aux['topk_idx'][i].detach().cpu(),
                'cand_idx': aux['cand_idx'][i].detach().cpu(),
                'select_score': aux['select_score'][i].detach().cpu(),
                'rationale_norm': aux['rationale_norm'][i].detach().cpu(),
                'cand_attn': aux['cand_attn'][i].detach().cpu(),
                'cls_to_patches': aux['cls_to_patches'][i].detach().cpu(),
                'part_positions': aux['part_positions'][i].detach().cpu(),
            })

    return {
        'df': pd.DataFrame(rows),
        'images': images,
        'labels': torch.tensor(labels_all),
        'logits': torch.stack(logits_all) if logits_all else torch.empty(0, num_classes),
        'aux': aux_cache,
    }


def analyze_per_class_acc(data, classes, output_dir):
    df = data['df']
    records = []
    for cls_idx, sub in df.groupby('label'):
        records.append({
            'class_id': int(cls_idx),
            'class_name': classes[int(cls_idx)] if int(cls_idx) < len(classes) else str(cls_idx),
            'n': int(len(sub)),
            'acc': float(sub['correct'].mean()),
        })
    out = pd.DataFrame(records).sort_values('acc')
    out.to_csv(os.path.join(output_dir, '01_per_class_acc.csv'), index=False)

    plot_df = out.head(min(30, len(out)))
    plt.figure(figsize=(10, max(5, 0.28 * len(plot_df))))
    plt.barh(plot_df['class_name'], plot_df['acc'] * 100)
    plt.xlabel('Accuracy (%)')
    plt.title('Lowest per-class accuracy')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '01_per_class_acc_bottom.png'), dpi=180)
    plt.close()
    return out


def analyze_branch_agreement(data, output_dir):
    df = data['df']
    branch_cols = [c for c in df.columns if c.startswith('pred_')]
    records = []
    for col in branch_cols:
        records.append({
            'branch': col.replace('pred_', ''),
            'acc': float((df[col] == df['label']).mean()),
            'agree_with_fused': float((df[col] == df['pred']).mean()),
        })
    out = pd.DataFrame(records)
    out.to_csv(os.path.join(output_dir, '02_branch_agreement.csv'), index=False)
    if len(out) > 0:
        x = np.arange(len(out))
        width = 0.35
        plt.figure(figsize=(8, 4))
        plt.bar(x - width / 2, out['acc'] * 100, width, label='branch acc')
        plt.bar(x + width / 2, out['agree_with_fused'] * 100, width, label='agree with fused')
        plt.xticks(x, out['branch'], rotation=20)
        plt.ylabel('%')
        plt.title('Branch diagnostics')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, '02_branch_agreement.png'), dpi=180)
        plt.close()
    return out


def _draw_grid_points(ax, idxs, grid_size, img_size, color, marker, label, s=70):
    if idxs is None or len(idxs) == 0:
        return
    patch = img_size / grid_size
    xs = ((idxs % grid_size).float() + 0.5) * patch
    ys = ((idxs // grid_size).float() + 0.5) * patch
    ax.scatter(xs.numpy(), ys.numpy(), c=color, marker=marker, s=s,
               edgecolors='black', linewidths=0.6, label=label)


def analyze_crcpl_selection(data, classes, output_dir, img_size, num_to_save=16):
    df = data['df']
    aux_cache = data['aux']
    images = data['images']
    part_dir = os.path.join(output_dir, '03_crcpl_parts')
    os.makedirs(part_dir, exist_ok=True)

    correct_idx = df.index[df['correct']].tolist()
    wrong_idx = df.index[~df['correct']].tolist()
    chosen = wrong_idx[:num_to_save // 2] + correct_idx[:max(num_to_save - len(wrong_idx[:num_to_save // 2]), 0)]

    spread_records = []
    for rank, idx in enumerate(chosen):
        aux = aux_cache[idx]
        img = denorm_img(images[idx])
        topk_idx = aux['topk_idx']
        cand_idx = aux['cand_idx']
        cls_to_patches = aux['cls_to_patches']
        grid_size = int(round(cls_to_patches.numel() ** 0.5))
        heat = cls_to_patches.view(grid_size, grid_size).numpy()
        heat = heat / (heat.max() + 1e-8)
        heat_img = Image.fromarray(np.uint8(cm.jet(heat)[:, :, :3] * 255)).resize((img_size, img_size), Image.Resampling.BILINEAR)
        heat_img = np.asarray(heat_img).astype(np.float32) / 255.0
        overlay = 0.62 * img + 0.38 * heat_img

        row = df.iloc[idx]
        label_name = classes[int(row['label'])] if int(row['label']) < len(classes) else str(row['label'])
        pred_name = classes[int(row['pred'])] if int(row['pred']) < len(classes) else str(row['pred'])
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(overlay)
        _draw_grid_points(ax, cand_idx, grid_size, img_size, color='white', marker='o', label='candidate', s=20)
        _draw_grid_points(ax, topk_idx, grid_size, img_size, color='red', marker='*', label='selected', s=130)
        ax.set_title(f"#{idx} label={label_name} pred={pred_name} conf={row['confidence']:.3f}")
        ax.axis('off')
        ax.legend(loc='lower right')
        fig.tight_layout()
        fig.savefig(os.path.join(part_dir, f'{rank:03d}_sample_{idx}.png'), dpi=180)
        plt.close(fig)

        coords = torch.stack([topk_idx // grid_size, topk_idx % grid_size], dim=1).float()
        if coords.size(0) > 1:
            pdist = torch.pdist(coords).mean().item()
        else:
            pdist = 0.0
        spread_records.append({
            'sample_idx': int(idx),
            'label': int(row['label']),
            'pred': int(row['pred']),
            'correct': bool(row['correct']),
            'mean_selected_distance': float(pdist),
            'selection_alpha': float(row['selection_alpha']),
        })

    spread = pd.DataFrame(spread_records)
    spread.to_csv(os.path.join(output_dir, '03_crcpl_selection_spread.csv'), index=False)
    return spread


def analyze_top_confusion(data, classes, output_dir, top_n=20):
    from sklearn.metrics import confusion_matrix
    df = data['df']
    labels = df['label'].to_numpy()
    preds = df['pred'].to_numpy()
    wrong_pairs = [(int(a), int(b)) for a, b in zip(labels, preds) if a != b]
    pair_counts = Counter(wrong_pairs)
    top_classes = []
    for (a, b), _ in pair_counts.most_common(top_n * 2):
        if a not in top_classes:
            top_classes.append(a)
        if b not in top_classes:
            top_classes.append(b)
        if len(top_classes) >= top_n:
            break
    if not top_classes:
        return pd.DataFrame()
    mask = np.isin(labels, top_classes)
    cmatrix = confusion_matrix(labels[mask], preds[mask], labels=top_classes)
    names = [classes[i] if i < len(classes) else str(i) for i in top_classes]
    plt.figure(figsize=(max(8, 0.45 * len(names)), max(7, 0.45 * len(names))))
    plt.imshow(cmatrix, cmap='Blues')
    plt.colorbar()
    plt.xticks(range(len(names)), names, rotation=90)
    plt.yticks(range(len(names)), names)
    plt.title('Top confusion classes')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '04_top_confusion.png'), dpi=180)
    plt.close()
    out = pd.DataFrame(cmatrix, index=names, columns=names)
    out.to_csv(os.path.join(output_dir, '04_top_confusion.csv'))
    return out


def save_error_gallery(data, classes, output_dir, max_images=40):
    df = data['df']
    images = data['images']
    wrong = df[~df['correct']].sort_values('confidence', ascending=False).head(max_images)
    err_dir = os.path.join(output_dir, '05_errors')
    os.makedirs(err_dir, exist_ok=True)
    records = []
    for rank, (idx, row) in enumerate(wrong.iterrows()):
        img = denorm_img(images[idx])
        label_name = classes[int(row['label'])] if int(row['label']) < len(classes) else str(row['label'])
        pred_name = classes[int(row['pred'])] if int(row['pred']) < len(classes) else str(row['pred'])
        plt.figure(figsize=(4, 4))
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"label={label_name}\npred={pred_name} conf={row['confidence']:.3f}")
        path = os.path.join(err_dir, f'{rank:03d}_sample_{idx}.png')
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()
        records.append({
            'sample_idx': int(idx),
            'label': int(row['label']),
            'label_name': label_name,
            'pred': int(row['pred']),
            'pred_name': pred_name,
            'confidence': float(row['confidence']),
            'path': path,
        })
    out = pd.DataFrame(records)
    out.to_csv(os.path.join(output_dir, '05_errors.csv'), index=False)
    return out


def plot_training_history_from_ckpt(ckpt, output_dir):
    if not isinstance(ckpt, dict) or 'results' not in ckpt:
        return None
    results = ckpt['results']
    if not results:
        return None
    pd.DataFrame(results).to_csv(os.path.join(output_dir, '06_training_history.csv'), index=False)
    plt.figure(figsize=(8, 4))
    if 'train_loss' in results:
        plt.plot(results['train_loss'], label='train_loss')
    if 'val_loss' in results:
        plt.plot(results['val_loss'], label='val_loss')
    plt.legend()
    plt.title('Loss history')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '06_loss_history.png'), dpi=180)
    plt.close()

    plt.figure(figsize=(8, 4))
    if 'train_acc' in results:
        plt.plot(results['train_acc'], label='train_acc')
    if 'val_acc' in results:
        plt.plot(results['val_acc'], label='val_acc')
    plt.legend()
    plt.title('Accuracy history')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '06_acc_history.png'), dpi=180)
    plt.close()
    return results


def main():
    args = parse_args()
    set_plot_style()
    os.makedirs(args.output_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'设备: {device}')

    _, cfg, _ = _load_ckpt(args.ckpt)
    if args.img_size is None:
        args.img_size = int(_cfg_get(cfg, 'img_size', 448))
    if 'seed' in cfg:
        args.seed = int(cfg['seed'])

    val_loader, classes = make_val_loader(args)
    idx_to_label = {i: c for i, c in enumerate(classes)}
    with open(os.path.join(args.output_dir, 'class_mapping.json'), 'w', encoding='utf-8') as f:
        json.dump(idx_to_label, f, ensure_ascii=False, indent=2)

    model, cfg, ckpt = build_model_and_load_ckpt(args, len(classes), device)
    data = forward_val(model, val_loader, device, len(classes))
    data['df'].to_csv(os.path.join(args.output_dir, '00_predictions.csv'), index=False)

    acc = float(data['df']['correct'].mean()) * 100.0 if len(data['df']) else 0.0
    print(f'val acc={acc:.2f}% | n={len(data["df"])}')

    summary = {
        'val_acc': acc,
        'n_samples': int(len(data['df'])),
        'ckpt': os.path.expanduser(args.ckpt),
    }
    per_class = analyze_per_class_acc(data, classes, args.output_dir)
    branch = analyze_branch_agreement(data, args.output_dir)
    spread = analyze_crcpl_selection(data, classes, args.output_dir, args.img_size, args.num_part_vis)
    analyze_top_confusion(data, classes, args.output_dir, args.top_n_confusion)
    errors = save_error_gallery(data, classes, args.output_dir)
    plot_training_history_from_ckpt(ckpt, args.output_dir)

    if len(per_class):
        summary['worst_class_acc'] = float(per_class.iloc[0]['acc'])
        summary['worst_class_name'] = str(per_class.iloc[0]['class_name'])
    if len(branch):
        summary['branch_mean_acc'] = float(branch['acc'].mean())
        summary['branch_mean_agreement'] = float(branch['agree_with_fused'].mean())
    if len(spread):
        summary['mean_selected_distance'] = float(spread['mean_selected_distance'].mean())
    summary['num_errors_saved'] = int(len(errors))

    with open(os.path.join(args.output_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f'全部输出 -> {args.output_dir}')


if __name__ == '__main__':
    main()
