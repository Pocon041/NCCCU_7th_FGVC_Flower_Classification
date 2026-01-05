
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from PIL import Image
from tqdm import tqdm
from torch.cuda.amp import autocast

# 1. 数据集类
class FlowerDataset(Dataset):
    """
    用于加载花卉图片的数据集类，包含对损坏图片的处理。
    """
    def __init__(self, dataframe, image_dir, transform=None, corrupt_log_file="corrupt_images.log"):
        self.dataframe = dataframe
        self.image_dir = image_dir
        self.transform = transform
        self.corrupt_log_file = corrupt_log_file
        
        # 确保日志文件存在
        with open(self.corrupt_log_file, 'a') as f:
            pass
        
        # 预检查并过滤损坏的图片
        self.valid_indices = self._find_valid_indices()
        print(f"过滤后有效样本数: {len(self.valid_indices)}")
        
    def _find_valid_indices(self):
        """预检查图片文件有效性，返回有效索引列表"""
        valid_indices = []
        for idx in tqdm(range(len(self.dataframe)), desc="检查图片有效性"):
            img_name = os.path.join(self.image_dir, self.dataframe.iloc[idx]['filename'])
            try:
                with open(img_name, 'rb') as f:
                    img = Image.open(f)
                    img.verify()  # 验证文件完整性
                valid_indices.append(idx)
            except Exception as e:
                with open(self.corrupt_log_file, 'a') as f:
                    f.write(f"预检查发现损坏图片 {img_name}: {str(e)}\n")
        return valid_indices
    
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, idx):
        original_idx = self.valid_indices[idx]
        img_name = os.path.join(self.image_dir, self.dataframe.iloc[original_idx]['filename'])
        label = self.dataframe.iloc[original_idx]['label']
        
        try:
            with open(img_name, 'rb') as f:
                image = Image.open(f).convert('RGB')
                image.load()
        except Exception as e:
            with open(self.corrupt_log_file, 'a') as f:
                f.write(f"加载时发现损坏图片 {img_name}: {str(e)}\n")
            print(f"跳过损坏的图片 {img_name}: {e}")
            image = Image.new('RGB', (224, 224), color='black')
            
        if self.transform:
            image = self.transform(image)
            
        return image, label

# 2. CutMix 数据增强
class CutMix:
    """
    实现CutMix数据增强策略。
    """
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        
    def __call__(self, images, labels):
        if self.alpha > 0 and np.random.rand() < 0.5:
            lam = np.random.beta(self.alpha, self.alpha)
            batch_size = images.size(0)
            index = torch.randperm(batch_size).to(images.device)
            
            w, h = images.size(2), images.size(3)
            cx, cy = np.random.uniform(0, w), np.random.uniform(0, h)
            cut_w, cut_h = w * np.sqrt(1 - lam), h * np.sqrt(1 - lam)
            x1, y1 = int(np.clip(cx - cut_w / 2, 0, w)), int(np.clip(cy - cut_h / 2, 0, h))
            x2, y2 = int(np.clip(cx + cut_w / 2, 0, w)), int(np.clip(cy + cut_h / 2, 0, h))
            
            images[:, :, y1:y2, x1:x2] = images[index, :, y1:y2, x1:x2]
            lam = 1 - ((x2 - x1) * (y2 - y1) / (w * h))
            
            return images, labels, labels[index], lam
        return images, labels, None, 1.0

# 3. 早停机制
class EarlyStopping:
    """
    当验证损失在连续多个epoch内没有改善时，提前终止训练。
    """
    def __init__(self, patience=5, delta=0, path='best_model.pth'):
        self.patience = patience
        self.delta = delta
        self.path = path
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'早停计数器: {self.counter} / {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

# 4. 训练和验证函数
def train_epoch(model, train_loader, criterion, optimizer, device, cutmix, scaler):
    """
    执行一个epoch的训练循环，包含混合精度和CutMix。
    """
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    
    for images, labels in tqdm(train_loader, desc="训练"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        
        images, labels, labels2, lam = cutmix(images, labels)
        
        with autocast():
            outputs = model(images)
            loss = lam * criterion(outputs, labels) + (1 - lam) * criterion(outputs, labels2) if labels2 is not None else criterion(outputs, labels)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    return running_loss / total, correct / total

def val_epoch(model, val_loader, criterion, device):
    """
    执行一个epoch的验证循环。
    """
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="验证"):
            images, labels = images.to(device), labels.to(device)
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    return running_loss / total, correct / total
