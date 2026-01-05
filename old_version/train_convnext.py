import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.cuda.amp import GradScaler, autocast
import warnings
warnings.filterwarnings('ignore')

# 设置随机种子，保证结果可复现
torch.manual_seed(42)
np.random.seed(42)

# 检查是否有可用的GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 1. 直接指定图片目录（无需解压）
image_dir = './train/train'  # 图片所在目录
print(f"使用图片目录: {image_dir}")
if not os.path.exists(image_dir):
    raise ValueError(f"图片目录不存在: {image_dir}，请检查路径是否正确")

# 2. 读取并处理标签文件
labels_path = './train_labels.csv'
df = pd.read_csv(labels_path)

# 查看类别数量
num_classes = df['category_id'].nunique()
print(f"类别数量: {num_classes}")

# 创建类别映射（确保类别ID连续）
unique_ids = sorted(df['category_id'].unique())
id_to_idx = {id: idx for idx, id in enumerate(unique_ids)}
df['label'] = df['category_id'].map(id_to_idx)

# 保存类别映射关系，以便后续预测使用
np.save('category_id_mapping.npy', id_to_idx)

# 3. 定义数据集类（包含增强的错误处理）
class FlowerDataset(Dataset):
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
        # 获取原始数据帧中的索引
        original_idx = self.valid_indices[idx]
        img_name = os.path.join(self.image_dir, self.dataframe.iloc[original_idx]['filename'])
        label = self.dataframe.iloc[original_idx]['label']
        
        try:
            # 尝试打开并加载图片
            with open(img_name, 'rb') as f:
                image = Image.open(f)
                image = image.convert('RGB')
                image.load()  # 显式加载以检测截断错误
        except Exception as e:
            # 记录损坏的图片
            with open(self.corrupt_log_file, 'a') as f:
                f.write(f"加载时发现损坏图片 {img_name}: {str(e)}\n")
            print(f"跳过损坏的图片 {img_name}: {e}")
            # 返回一张空白图片和对应标签，避免训练中断
            image = Image.new('RGB', (224, 224), color='black')
            
        if self.transform:
            image = self.transform(image)
            
        return image, label

# 4. 改进的数据增强策略 - 引入RandAugment和CutMix
class CutMix:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        
    def __call__(self, images, labels):
        if self.alpha > 0 and np.random.rand() < 0.5:
            # 生成CutMix参数
            lam = np.random.beta(self.alpha, self.alpha)
            batch_size = images.size(0)
            index = torch.randperm(batch_size).to(images.device)
            
            # 生成随机边界框
            w, h = images.size(2), images.size(3)
            cx = np.random.uniform(0, w)
            cy = np.random.uniform(0, h)
            cut_w = w * np.sqrt(1 - lam)
            cut_h = h * np.sqrt(1 - lam)
            x1 = np.clip(cx - cut_w / 2, 0, w).astype(int)
            y1 = np.clip(cy - cut_h / 2, 0, h).astype(int)
            x2 = np.clip(cx + cut_w / 2, 0, w).astype(int)
            y2 = np.clip(cy + cut_h / 2, 0, h).astype(int)
            
            # 应用CutMix
            images[:, :, y1:y2, x1:x2] = images[index, :, y1:y2, x1:x2]
            lam = 1 - ((x2 - x1) * (y2 - y1) / (w * h))
            
            return images, labels, labels[index], lam
        return images, labels, None, 1.0

# 更先进的数据增强
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(30),
    transforms.RandAugment(num_ops=3, magnitude=5),  # 引入RandAugment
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

# 5. 定义更优的模型 - 使用ConvNeXt（2022年提出的高效模型）
def create_model(num_classes, pretrained=True):
    # 使用ConvNeXt作为基础模型
    model = models.convnext_base(pretrained=pretrained)
    
    # 渐进式解冻 - 先训练最后几层，再逐步解冻前面的层
    for param in model.parameters():
        param.requires_grad = False
    
    # 替换分类头
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)
    
    # 添加更有效的正则化
    model.classifier = nn.Sequential(
        model.classifier[0],  # AdaptiveAvgPool2d
        model.classifier[1],  # LayerNorm
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(in_features, num_classes)
    )
    
    # 只解冻最后几个block和分类头
    for param in list(model.features.parameters())[-20:]:
        param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True
        
    return model

# 6. 定义训练和验证函数（使用混合精度和CutMix）
def train_epoch(model, train_loader, criterion, optimizer, device, cutmix, scaler):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in tqdm(train_loader, desc="训练"):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        # 应用CutMix
        images, labels, labels2, lam = cutmix(images, labels)
        
        # 混合精度训练
        with autocast():
            outputs = model(images)
            if labels2 is not None:
                loss = lam * criterion(outputs, labels) + (1 - lam) * criterion(outputs, labels2)
            else:
                loss = criterion(outputs, labels)
        
        # 反向传播
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item() * images.size(0)
        
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def val_epoch(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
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
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

# 7. 定义早停机制
class EarlyStopping:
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
            print(f'早停计数器: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

# 8. 交叉验证训练函数
def train_kfold(df, image_dir, num_folds=5, num_epochs=30, batch_size=32):
    # 创建K折交叉验证
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)
    fold_results = []
    
    # 创建完整数据集
    full_dataset = FlowerDataset(df, image_dir, train_transform, "full_corrupt_images.log")
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(full_dataset.valid_indices, 
                                                       df.iloc[full_dataset.valid_indices]['label'])):
        print(f"\n===== 第 {fold+1}/{num_folds} 折 =====")
        
        # 创建训练集和验证集的子集
        train_subset = Subset(full_dataset, train_idx)
        val_subset = Subset(full_dataset, val_idx)
        
        # 使用不同的变换
        train_subset.dataset.transform = train_transform
        val_subset.dataset.transform = val_transform
        
        # 创建数据加载器
        num_workers = min(os.cpu_count(), 4)
        train_loader = DataLoader(train_subset, batch_size=batch_size, 
                                 shuffle=True, num_workers=num_workers, pin_memory=True)
        val_loader = DataLoader(val_subset, batch_size=batch_size, 
                               shuffle=False, num_workers=num_workers, pin_memory=True)
        
        # 初始化模型、损失函数、优化器
        model = create_model(num_classes).to(device)
        
        # 使用Label Smoothing Cross Entropy减少过拟合
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # 使用AdamW优化器，性能优于Adam
        optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
        
        # 使用Cosine Annealing学习率调度器
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )
        
        # 初始化CutMix、混合精度训练器和早停机制
        cutmix = CutMix(alpha=1.0)
        scaler = GradScaler()
        early_stopping = EarlyStopping(patience=5, path=f'best_model_fold_{fold+1}.pth')
        
        # 记录训练过程
        train_losses = []
        train_accs = []
        val_losses = []
        val_accs = []
        best_val_acc = 0.0
        
        # 训练模型
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 10)
            
            train_loss, train_acc = train_epoch(
                model, train_loader, criterion, optimizer, device, cutmix, scaler
            )
            val_loss, val_acc = val_epoch(model, val_loader, criterion, device)
            
            # 调整学习率
            scheduler.step()
            
            # 记录指标
            train_losses.append(train_loss)
            train_accs.append(train_acc)
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            
            print(f"训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.4f}")
            print(f"验证损失: {val_loss:.4f} | 验证准确率: {val_acc:.4f}")
            print(f"当前学习率: {optimizer.param_groups[0]['lr']:.6f}")
            
            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
            
            # 早停检查
            early_stopping(val_loss, model)
            if early_stopping.early_stop:
                print("触发早停机制，停止训练")
                break
        
        # 加载最佳模型并计算最终指标
        model.load_state_dict(torch.load(f'best_model_fold_{fold+1}.pth'))
        final_val_loss, final_val_acc = val_epoch(model, val_loader, criterion, device)
        fold_results.append({
            'fold': fold+1,
            'val_loss': final_val_loss,
            'val_acc': final_val_acc,
            'train_losses': train_losses,
            'train_accs': train_accs,
            'val_losses': val_losses,
            'val_accs': val_accs
        })
        
        print(f"第 {fold+1} 折最终验证准确率: {final_val_acc:.4f}")
        
        # 绘制该折的训练曲线
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label='训练损失')
        plt.plot(val_losses, label='验证损失')
        plt.title(f'第 {fold+1} 折 - 损失曲线')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(train_accs, label='训练准确率')
        plt.plot(val_accs, label='验证准确率')
        plt.title(f'第 {fold+1} 折 - 准确率曲线')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(f'training_curves_fold_{fold+1}.png')
        plt.close()
    
    # 计算平均性能
    avg_val_acc = np.mean([r['val_acc'] for r in fold_results])
    avg_val_loss = np.mean([r['val_loss'] for r in fold_results])
    print(f"\n===== 交叉验证结果 =====")
    print(f"平均验证准确率: {avg_val_acc:.4f} ± {np.std([r['val_acc'] for r in fold_results]):.4f}")
    print(f"平均验证损失: {avg_val_loss:.4f} ± {np.std([r['val_loss'] for r in fold_results]):.4f}")
    
    # 保存所有折的结果
    np.save('kfold_results.npy', fold_results)
    
    return fold_results, avg_val_acc

# 9. 执行交叉验证训练
if __name__ == "__main__":
    print("开始交叉验证训练...")
    results, avg_acc = train_kfold(
        df, 
        image_dir, 
        num_folds=5,  # 5折交叉验证
        num_epochs=25,  # 最大训练轮次，早停机制会提前终止
        batch_size=32
    )
    
    print(f"\n训练完成! 交叉验证平均准确率: {avg_acc:.4f}")
    print("各折模型已保存为 'best_model_fold_X.pth'")
    print("各折训练曲线已保存为 'training_curves_fold_X.png'")
    print("交叉验证结果已保存为 'kfold_results.npy'")
    print("类别映射已保存为 'category_id_mapping.npy'")
    print("损坏图片日志已保存为 'full_corrupt_images.log'")
