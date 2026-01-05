import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from torchvision.models import resnet34, ResNet34_Weights
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
import os
from tqdm import tqdm
import numpy as np
import torch.nn.functional as F
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

class LearnableWeightedCrossEntropy(nn.Module):
    def __init__(self, num_classes):
        super(LearnableWeightedCrossEntropy, self).__init__()
        # Initialize log_weights with zeros, so initial weights are 1
        self.log_weights = nn.Parameter(torch.zeros(num_classes))

    def forward(self, outputs, labels):
        # Exponentiate log-weights to get positive weights and move to correct device
        weights = torch.exp(self.log_weights).to(outputs.device)
        
        # Calculate log probabilities
        log_probs = F.log_softmax(outputs, dim=1)
        
        # Manually calculate the weighted negative log likelihood loss
        # 1. Gather the log probabilities for the correct class for each sample
        nll_loss_per_sample = -log_probs.gather(1, labels.view(-1, 1)).squeeze(1)
        
        # 2. Gather the weights for the correct class for each sample
        weights_for_samples = weights.gather(0, labels)
        
        # 3. Apply the weights
        weighted_nll_loss = nll_loss_per_sample * weights_for_samples
        
        # 4. Return the mean loss
        return weighted_nll_loss.mean()

class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class ResNetSE(nn.Module):
    def __init__(self, num_classes):
        super(ResNetSE, self).__init__()
        base_model = resnet34(weights=ResNet34_Weights.DEFAULT)
        self.features = nn.Sequential(*list(base_model.children())[:-2])
        self.se = SELayer(512) # ResNet34's layer4 outputs 512 channels
        self.avgpool = base_model.avgpool
        self.fc = nn.Linear(base_model.fc.in_features, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.se(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

def setup_model(num_classes):
    """模型定义"""
    model = ResNetSE(num_classes=num_classes)
    
    # 解冻最后两个阶段和SE层进行微调
    # features 是一个Sequential, 其中的[6]是layer3, [7]是layer4
    for name, param in model.features.named_parameters():
        if name.startswith('6.') or name.startswith('7.'):
            param.requires_grad = True
        else:
            param.requires_grad = False
            
    # 确保SE和FC层是可训练的
    for param in model.se.parameters():
        param.requires_grad = True
    for param in model.fc.parameters():
        param.requires_grad = True
        
    return model

def rand_bbox(size, lam):
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    # uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2

def train_model(data_dir='../../dataset', num_epochs=200, cutmix_prob=0.5, beta_alpha=1.0):
    """训练主函数"""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 数据预处理
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            # transforms.RandomRotation(10),
            # transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.TrivialAugmentWide(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.1)),
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }
    
    # 加载数据集
    full_dataset = datasets.ImageFolder(data_dir, transform=data_transforms['train'])
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4)
    
    # 设置模型
    model = setup_model(len(full_dataset.classes))
    model = model.to(device)
    
    # 优化器和损失函数
    criterion = LearnableWeightedCrossEntropy(num_classes=len(full_dataset.classes))
    criterion = criterion.to(device)

    optimizer = optim.Adam([
        {'params': model.features[6].parameters(), 'lr': 0.0001},
        {'params': model.features[7].parameters(), 'lr': 0.0001},
        {'params': model.se.parameters(), 'lr': 0.0001},
        {'params': model.fc.parameters(), 'lr': 0.001},
        {'params': criterion.parameters(), 'lr': 0.01} # Set learning rate for loss weights
    ])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=0)
    
    best_acc = 0.0
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        
        # 训练阶段
        model.train()
        running_loss, running_corrects = 0.0, 0
        
        for inputs, labels in tqdm(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()

            # --- CutMix logic ---
            r = np.random.rand(1)
            if beta_alpha > 0 and r < cutmix_prob:
                lam = np.random.beta(beta_alpha, beta_alpha)
                rand_index = torch.randperm(inputs.size()[0]).to(device)
                target_a = labels
                target_b = labels[rand_index]
                bbx1, bby1, bbx2, bby2 = rand_bbox(inputs.size(), lam)
                inputs[:, :, bbx1:bbx2, bby1:bby2] = inputs[rand_index, :, bbx1:bbx2, bby1:bby2]
                lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (inputs.size()[-1] * inputs.size()[-2]))
                
                outputs = model(inputs)
                loss = criterion(outputs, target_a) * lam + criterion(outputs, target_b) * (1. - lam)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            # --- End CutMix logic ---

            loss.backward()
            optimizer.step()
            
            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
        
        scheduler.step()
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_corrects.double() / len(train_loader.dataset)
        
        # 验证阶段
        model.eval()
        val_loss, val_corrects = 0.0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)
        
        val_acc = val_corrects.double() / len(val_loader.dataset)
        print(f'训练 Acc: {epoch_acc:.4f}, 验证 Acc: {val_acc:.4f}')
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), '../model/best_model_2.pth')            
            print(f'保存最佳模型，准确率: {best_acc:.4f}')

    print(f'训练完成！最佳验证准确率: {best_acc:.4f}')

if __name__ == '__main__':
    train_model()