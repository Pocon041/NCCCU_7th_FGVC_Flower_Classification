# -*- coding: utf-8 -*-
"""
完整模型评估脚本

评估内容:
1. 分类指标: Accuracy, Precision, Recall, F1, Confusion Matrix
2. 模型效率: 参数量, FLOPs, 推理速度
3. 可视化: t-SNE, Grad-CAM
"""

import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, top_k_accuracy_score
)
from sklearn.manifold import TSNE
from tqdm import tqdm
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

import timm
from model import MaxViTWithFPN
from dataset_loader import CSVImageDataset, SubsetWrapper

# 顶刊风格设置
plt.rcParams.update({
    'font.family': 'Times New Roman',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'figure.dpi': 150,
})

# =============================================================================
# 配置
# =============================================================================

TRAIN_CSV_PATH = "../../dataset2/train_labels.csv"
TRAIN_IMG_DIR = "../../dataset2/train"
IMG_SIZE = 336  # F1.0.1_336 使用 336 尺寸
BATCH_SIZE = 32
NUM_WORKERS = 4
RESULTS_DIR = "../results"


def get_val_loader(num_classes_out=None):
    """获取验证数据加载器"""
    val_transform = transforms.Compose([
        transforms.Resize(int(IMG_SIZE * 1.15)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    full_dataset = CSVImageDataset(csv_file=TRAIN_CSV_PATH, img_dir=TRAIN_IMG_DIR)
    
    torch.manual_seed(42)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    _, val_subset = random_split(full_dataset, [train_size, val_size])
    
    val_dataset = SubsetWrapper(val_subset, transform=val_transform)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)
    
    if num_classes_out:
        return val_loader, full_dataset.num_classes
    return val_loader, full_dataset.num_classes, full_dataset.label_to_idx


# =============================================================================
# 1. 分类指标评估
# =============================================================================

def evaluate_classification(model, val_loader, device, num_classes):
    """计算分类指标"""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for X, y in tqdm(val_loader, desc="评估中"):
            X, y = X.to(device), y.to(device)
            output = model(X)
            # F1.0.1_336 返回多个输出: (final, g_logits, l1_logits, l2_logits, ...)
            logits = output[0] if isinstance(output, tuple) else output
            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # 计算指标
    metrics = {
        'accuracy': accuracy_score(all_labels, all_preds) * 100,
        'precision_macro': precision_score(all_labels, all_preds, average='macro', zero_division=0) * 100,
        'recall_macro': recall_score(all_labels, all_preds, average='macro', zero_division=0) * 100,
        'f1_macro': f1_score(all_labels, all_preds, average='macro', zero_division=0) * 100,
        'precision_weighted': precision_score(all_labels, all_preds, average='weighted', zero_division=0) * 100,
        'recall_weighted': recall_score(all_labels, all_preds, average='weighted', zero_division=0) * 100,
        'f1_weighted': f1_score(all_labels, all_preds, average='weighted', zero_division=0) * 100,
    }
    
    # Top-k 准确率
    if num_classes >= 5:
        metrics['top3_accuracy'] = top_k_accuracy_score(all_labels, all_probs, k=3) * 100
        metrics['top5_accuracy'] = top_k_accuracy_score(all_labels, all_probs, k=5) * 100
    
    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    
    # 每类准确率
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    metrics['per_class_acc_mean'] = np.mean(per_class_acc) * 100
    metrics['per_class_acc_std'] = np.std(per_class_acc) * 100
    
    return metrics, cm, all_preds, all_labels, all_probs


def plot_confusion_matrix(cm, save_path, num_classes):
    """绘制混淆矩阵"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 归一化
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    im = ax.imshow(cm_normalized, interpolation='nearest', cmap='Blues')
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('Normalized Confusion Matrix')
    
    # 只显示部分刻度（类别太多时）
    if num_classes > 20:
        tick_step = num_classes // 10
        ticks = range(0, num_classes, tick_step)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
    
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] 混淆矩阵已保存: {save_path}")


# =============================================================================
# 2. 模型效率评估
# =============================================================================

def count_parameters(model):
    """统计参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def estimate_flops(model, input_size=(1, 3, 224, 224), device='cuda'):
    """估算 FLOPs (使用 fvcore 或简单估算)"""
    try:
        from fvcore.nn import FlopCountAnalysis
        x = torch.randn(input_size).to(device)
        flops = FlopCountAnalysis(model, x)
        return flops.total() / 1e9  # GFLOPs
    except ImportError:
        # 简单估算：参数量 * 2 (乘加运算)
        total_params, _ = count_parameters(model)
        return total_params * 2 / 1e9


def measure_inference_speed(model, device, input_size=(1, 3, 224, 224), num_runs=100, warmup=10):
    """测量推理速度"""
    model.eval()
    x = torch.randn(input_size).to(device)
    
    # 预热
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
    
    if device == 'cuda':
        torch.cuda.synchronize()
    
    # 正式测量
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(x)
            if device == 'cuda':
                torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    
    avg_time = np.mean(times) * 1000  # ms
    std_time = np.std(times) * 1000
    throughput = 1000 / avg_time  # images/sec
    
    return {
        'latency_ms': avg_time,
        'latency_std_ms': std_time,
        'throughput_fps': throughput
    }


def measure_batch_throughput(model, device, batch_sizes=[1, 8, 16, 32], num_runs=20):
    """测量不同 batch size 下的吞吐量"""
    model.eval()
    results = {}
    
    for bs in batch_sizes:
        x = torch.randn(bs, 3, 224, 224).to(device)
        
        # 预热
        with torch.no_grad():
            for _ in range(5):
                _ = model(x)
        
        if device == 'cuda':
            torch.cuda.synchronize()
        
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                if device == 'cuda':
                    torch.cuda.synchronize()
                start = time.perf_counter()
                _ = model(x)
                if device == 'cuda':
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
        
        avg_time = np.mean(times)
        throughput = bs / avg_time
        results[bs] = throughput
    
    return results


# =============================================================================
# 3. 特征可视化
# =============================================================================

def extract_features(model, val_loader, device, max_samples=2000):
    """提取特征用于可视化"""
    model.eval()
    features = []
    labels = []
    
    with torch.no_grad():
        for X, y in tqdm(val_loader, desc="提取特征"):
            X = X.to(device)
            
            # 获取 backbone 特征
            feat = model._forward_backbone(X)
            if isinstance(feat, (list, tuple)):
                feat = feat[-1]
            feat = F.adaptive_avg_pool2d(feat, 1).flatten(1)
            
            features.append(feat.cpu().numpy())
            labels.extend(y.numpy())
            
            if len(labels) >= max_samples:
                break
    
    features = np.concatenate(features, axis=0)[:max_samples]
    labels = np.array(labels)[:max_samples]
    
    return features, labels


def plot_tsne(features, labels, save_path, num_classes):
    """t-SNE 可视化"""
    print("[INFO] 计算 t-SNE...")
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    features_2d = tsne.fit_transform(features)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 颜色映射
    unique_labels = np.unique(labels)
    colors = plt.cm.tab20(np.linspace(0, 1, min(20, len(unique_labels))))
    
    for i, label in enumerate(unique_labels[:20]):  # 最多显示20类
        mask = labels == label
        ax.scatter(features_2d[mask, 0], features_2d[mask, 1], 
                   c=[colors[i % 20]], label=f'Class {label}', alpha=0.6, s=20)
    
    ax.set_xlabel('t-SNE Dimension 1')
    ax.set_ylabel('t-SNE Dimension 2')
    ax.set_title('Feature Distribution (t-SNE)')
    
    if num_classes <= 20:
        ax.legend(loc='best', fontsize=8, ncol=2)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] t-SNE 图已保存: {save_path}")


# =============================================================================
# 4. Grad-CAM 可视化
# =============================================================================

class GradCAM:
    """Grad-CAM 实现"""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)
    
    def _save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate(self, input_tensor, target_class=None):
        self.model.eval()
        output = self.model(input_tensor)
        # 处理多输出
        logits = output[0] if isinstance(output, tuple) else output
        
        if target_class is None:
            target_class = logits.argmax(dim=1)
        
        self.model.zero_grad()
        one_hot = torch.zeros_like(logits)
        one_hot[0, target_class] = 1
        logits.backward(gradient=one_hot)
        
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode='bilinear', align_corners=False)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.squeeze().cpu().numpy()


def visualize_gradcam(model, val_loader, device, save_dir, num_samples=6):
    """Grad-CAM 可视化"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 获取目标层 (backbone 的最后一个特征层)
    try:
        # F1.0.1_336 使用 mval_classifier
        if hasattr(model, 'mval_classifier'):
            target_layer = model.mval_classifier.cbam_modules[-1].spatial_attention
        elif hasattr(model, 'fpn_classifier'):
            target_layer = model.fpn_classifier.cbam_modules[-1].spatial_attention
        else:
            # 默认使用 backbone
            target_layer = list(model.backbone.modules())[-3]
    except Exception as e:
        print(f"[WARN] 无法获取目标层: {e}，跳过 Grad-CAM")
        return
    
    gradcam = GradCAM(model, target_layer)
    
    # 反归一化
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    
    fig, axes = plt.subplots(2, num_samples, figsize=(3*num_samples, 6))
    
    dataiter = iter(val_loader)
    images, labels = next(dataiter)
    
    for i in range(min(num_samples, len(images))):
        img = images[i:i+1].to(device)
        cam = gradcam.generate(img)
        
        # 原图
        img_np = images[i] * std + mean
        img_np = img_np.permute(1, 2, 0).numpy()
        img_np = np.clip(img_np, 0, 1)
        
        axes[0, i].imshow(img_np)
        axes[0, i].set_title(f'Class: {labels[i].item()}')
        axes[0, i].axis('off')
        
        # CAM 叠加
        axes[1, i].imshow(img_np)
        axes[1, i].imshow(cam, cmap='jet', alpha=0.5)
        axes[1, i].axis('off')
    
    axes[0, 0].set_ylabel('Original', fontsize=12)
    axes[1, 0].set_ylabel('Grad-CAM', fontsize=12)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'gradcam_visualization.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Grad-CAM 已保存: {save_path}")


# =============================================================================
# 主函数
# =============================================================================

def create_model(num_classes, img_size=336, pretrained=False):
    """创建 F1.0.1_336 模型"""
    backbone = timm.create_model(
        'timm/vit_base_patch16_dinov3.lvd1689m',
        pretrained=pretrained,
        features_only=True,
        img_size=img_size
    )
    model = MaxViTWithFPN(
        backbone,
        num_classes=num_classes,
        fusion_dim=768,
        use_timm=True,
        stage_dims=[768, 768, 768],
        use_mval=True,
        num_parts=2,
        img_size=img_size
    )
    return model


def evaluate_full(model_path=None):
    """完整评估流程"""
    
    print("=" * 60)
    print(" F1.0.1_336 完整模型评估")
    print("=" * 60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 设备: {device}")
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # 加载数据
    print("\n[1] 加载数据...")
    val_loader, num_classes = get_val_loader(num_classes_out=True)
    print(f"    类别数: {num_classes}")
    
    # 创建/加载模型
    print(f"\n[2] 加载模型...")
    model = create_model(num_classes, IMG_SIZE, pretrained=False)
    
    if model_path and os.path.exists(model_path):
        state = torch.load(model_path, map_location=device)
        if 'model' in state:
            model.load_state_dict(state['model'])
        elif 'state_dict' in state:
            model.load_state_dict(state['state_dict'])
        else:
            model.load_state_dict(state)
        print(f"    已加载权重: {model_path}")
    else:
        print(f"    [WARN] 使用随机初始化权重")
    
    model = model.to(device)
    
    # ===== 1. 分类指标 =====
    print("\n[3] 计算分类指标...")
    metrics, cm, preds, labels, probs = evaluate_classification(model, val_loader, device, num_classes)
    
    print("\n" + "=" * 50)
    print(" 分类性能")
    print("=" * 50)
    print(f"  Accuracy:          {metrics['accuracy']:.2f}%")
    print(f"  Top-3 Accuracy:    {metrics.get('top3_accuracy', 'N/A'):.2f}%" if 'top3_accuracy' in metrics else "")
    print(f"  Top-5 Accuracy:    {metrics.get('top5_accuracy', 'N/A'):.2f}%" if 'top5_accuracy' in metrics else "")
    print(f"  Precision (macro): {metrics['precision_macro']:.2f}%")
    print(f"  Recall (macro):    {metrics['recall_macro']:.2f}%")
    print(f"  F1-Score (macro):  {metrics['f1_macro']:.2f}%")
    print(f"  Per-class Acc:     {metrics['per_class_acc_mean']:.2f}% +/- {metrics['per_class_acc_std']:.2f}%")
    print("=" * 50)
    
    # 绘制混淆矩阵
    plot_confusion_matrix(cm, os.path.join(RESULTS_DIR, 'confusion_matrix.png'), num_classes)
    
    # ===== 2. 模型效率 =====
    print("\n[4] 评估模型效率...")
    total_params, train_params = count_parameters(model)
    flops = estimate_flops(model, device=device)
    speed = measure_inference_speed(model, device)
    
    print("\n" + "=" * 50)
    print(" 模型效率")
    print("=" * 50)
    print(f"  总参数量:     {total_params / 1e6:.2f} M")
    print(f"  可训练参数:   {train_params / 1e6:.2f} M")
    print(f"  FLOPs:        {flops:.2f} GFLOPs")
    print(f"  推理延迟:     {speed['latency_ms']:.2f} +/- {speed['latency_std_ms']:.2f} ms")
    print(f"  吞吐量:       {speed['throughput_fps']:.1f} FPS")
    print("=" * 50)
    
    metrics['total_params_M'] = total_params / 1e6
    metrics['trainable_params_M'] = train_params / 1e6
    metrics['flops_G'] = flops
    metrics['latency_ms'] = speed['latency_ms']
    metrics['throughput_fps'] = speed['throughput_fps']
    
    # 不同 batch size 吞吐量
    print("\n[5] 测量批量吞吐量...")
    batch_throughput = measure_batch_throughput(model, device)
    print("  Batch Size -> Throughput (FPS):")
    for bs, tp in batch_throughput.items():
        print(f"    BS={bs:2d}: {tp:.1f} FPS")
    
    # ===== 3. 特征可视化 =====
    print("\n[6] 生成 t-SNE 可视化...")
    try:
        features, feat_labels = extract_features(model, val_loader, device, max_samples=1500)
        plot_tsne(features, feat_labels, os.path.join(RESULTS_DIR, 'tsne_visualization.png'), num_classes)
    except Exception as e:
        print(f"  [WARN] t-SNE 失败: {e}")
    
    # ===== 4. Grad-CAM =====
    print("\n[7] 生成 Grad-CAM 可视化...")
    try:
        visualize_gradcam(model, val_loader, device, RESULTS_DIR)
    except Exception as e:
        print(f"  [WARN] Grad-CAM 失败: {e}")
    
    # 保存结果
    results_path = os.path.join(RESULTS_DIR, 'evaluation_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\n[INFO] 结果已保存: {results_path}")
    
    # ===== 生成汇总表格 =====
    print("\n" + "=" * 60)
    print(" 评估汇总 (可直接用于论文)")
    print("=" * 60)
    print(f"| Metric | Value |")
    print(f"|--------|-------|")
    print(f"| Accuracy | {metrics['accuracy']:.2f}% |")
    print(f"| Top-5 Accuracy | {metrics.get('top5_accuracy', 0):.2f}% |")
    print(f"| Precision | {metrics['precision_macro']:.2f}% |")
    print(f"| Recall | {metrics['recall_macro']:.2f}% |")
    print(f"| F1-Score | {metrics['f1_macro']:.2f}% |")
    print(f"| Parameters | {total_params/1e6:.1f}M |")
    print(f"| FLOPs | {flops:.1f}G |")
    print(f"| Latency | {speed['latency_ms']:.1f}ms |")
    print("=" * 60)
    
    return metrics


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='../model/F1.0.1_best_336_9759.pth', 
                        help='模型权重路径')
    args = parser.parse_args()
    
    evaluate_full(model_path=args.model)
