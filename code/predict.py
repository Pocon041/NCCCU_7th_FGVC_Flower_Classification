"""
Flower-SRA 推理脚本
支持 traced TorchScript 模型 + TTA
"""
import os

_omp = os.environ.get('OMP_NUM_THREADS', '')
if not _omp.isdigit() or int(_omp) <= 0:
    os.environ['OMP_NUM_THREADS'] = '4'

import sys
import json
import time
import argparse
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('test_dir', type=str)
    p.add_argument('output_csv', type=str)
    p.add_argument('--model', type=str,
                   default=os.path.expanduser('~/autodl-tmp/model/v2_traced.pt'))
    p.add_argument('--config', type=str,
                   default=os.path.expanduser('~/autodl-tmp/model/v2_traced.json'))
    p.add_argument('--use_tta', action='store_true', default=False)
    p.add_argument('--img_size', type=int, default=336)
    return p.parse_args()


def tta_predict(model, x, use_hflip=True, use_vflip=True):
    outs = [model(x)]
    if use_hflip:
        outs.append(model(torch.flip(x, dims=[3])))
    if use_vflip:
        outs.append(model(torch.flip(x, dims=[2])))
    return torch.stack(outs).mean(dim=0)


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"加载模型: {args.model}")
    model = torch.jit.load(args.model, map_location=device)
    model.eval()

    cfg = {}
    if os.path.exists(args.config):
        with open(args.config, 'r', encoding='utf-8') as f:
            cfg = json.load(f)
    img_size = cfg.get('img_size', args.img_size)
    mean = cfg.get('mean', [0.485, 0.456, 0.406])
    std = cfg.get('std', [0.229, 0.224, 0.225])

    tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    files = [f for f in os.listdir(args.test_dir)
             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
    print(f"待预测图片: {len(files)} 张, TTA={args.use_tta}")

    results = []
    t0 = time.time()
    with torch.no_grad():
        for i, name in enumerate(files, 1):
            try:
                img = Image.open(os.path.join(args.test_dir, name)).convert('RGB')
                x = tf(img).unsqueeze(0).to(device)

                if args.use_tta:
                    logits = tta_predict(model, x)
                else:
                    out = model(x)
                    if isinstance(out, tuple):
                        out = out[0]
                    logits = out

                prob = F.softmax(logits[0], dim=0)
                conf, pred = torch.max(prob, 0)
                results.append({
                    'filename': name,
                    'category_id': pred.item(),
                    'confidence': conf.item(),
                })
            except Exception as e:
                print(f"处理 {name} 失败: {e}")
                continue

            if i % 100 == 0:
                print(f"  已完成 {i}/{len(files)}")

    out_dir = os.path.dirname(args.output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(args.output_csv, index=False)
    elapsed = time.time() - t0
    print(f"\n完成 {len(results)} 张, 耗时 {elapsed:.1f}s, 已保存 {args.output_csv}")
    if len(results) > 0:
        print(f"平均置信度: {df['confidence'].mean():.4f}")


if __name__ == '__main__':
    main()
