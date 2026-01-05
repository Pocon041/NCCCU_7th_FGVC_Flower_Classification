
import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
from torch.cuda.amp import GradScaler

# 从本地模块导入
from model import create_model
from utils import FlowerDataset, CutMix, EarlyStopping, train_epoch, val_epoch

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

# 主要训练函数
def train_kfold(df, image_dir, num_classes, num_folds=5, num_epochs=30, batch_size=32, model_save_dir='../model'):
    """
    使用K折交叉验证来训练模型。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    if not os.path.exists(model_save_dir):
        os.makedirs(model_save_dir)

    # 定义数据增强
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(30),
        transforms.RandAugment(num_ops=3, magnitude=5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 创建完整数据集
    full_dataset = FlowerDataset(df, image_dir, train_transform, "full_corrupt_images.log")
    
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(full_dataset.valid_indices, df.iloc[full_dataset.valid_indices]['label'])):
        print(f"\n===== 第 {fold+1}/{num_folds} 折 =====")
        
        train_subset = Subset(full_dataset, train_idx)
        val_subset = Subset(full_dataset, val_idx)
        
        train_subset.dataset.transform = train_transform
        val_subset.dataset.transform = val_transform
        
        num_workers = min(os.cpu_count(), 4)
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        
        model = create_model(num_classes).to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
        
        cutmix = CutMix(alpha=1.0)
        scaler = GradScaler()
        model_path = os.path.join(model_save_dir, f'best_model_fold_{fold+1}.pth')
        early_stopping = EarlyStopping(patience=5, path=model_path)
        
        history = {'train_losses': [], 'train_accs': [], 'val_losses': [], 'val_accs': []}
        best_val_acc = 0.0

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, cutmix, scaler)
            val_loss, val_acc = val_epoch(model, val_loader, criterion, device)
            scheduler.step()

            history['train_losses'].append(train_loss)
            history['train_accs'].append(train_acc)
            history['val_losses'].append(val_loss)
            history['val_accs'].append(val_acc)

            print(f"训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.4f}")
            print(f"验证损失: {val_loss:.4f} | 验证准确率: {val_acc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
            
            early_stopping(val_loss, model)
            if early_stopping.early_stop:
                print("触发早停机制，停止训练")
                break
        
        model.load_state_dict(torch.load(model_path))
        final_val_loss, final_val_acc = val_epoch(model, val_loader, criterion, device)
        fold_results.append({'fold': fold+1, 'val_loss': final_val_loss, 'val_acc': final_val_acc})
        
        print(f"第 {fold+1} 折最终验证准确率: {final_val_acc:.4f}")

    avg_val_acc = np.mean([r['val_acc'] for r in fold_results])
    print(f"\n平均验证准确率: {avg_val_acc:.4f}")
    return fold_results

if __name__ == "__main__":
    # 定义路径和参数
    image_dir = '../../train/train'
    labels_path = '../../train_labels.csv'
    model_save_dir = '../model'
    
    # 读取和预处理标签
    df = pd.read_csv(labels_path)
    num_classes = df['category_id'].nunique()
    unique_ids = sorted(df['category_id'].unique())
    id_to_idx = {id: idx for idx, id in enumerate(unique_ids)}
    df['label'] = df['category_id'].map(id_to_idx)
    
    # 保存类别映射
    np.save(os.path.join(model_save_dir, 'category_id_mapping.npy'), id_to_idx)

    print("开始交叉验证训练...")
    train_kfold(
        df, 
        image_dir, 
        num_classes,
        num_folds=5, 
        num_epochs=25, 
        batch_size=32,
        model_save_dir=model_save_dir
    )
    print("\n训练完成!")
