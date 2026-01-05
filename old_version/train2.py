'''
This script trains a ResNet50 model on the flower dataset, 
imitating the structure from model2.py and using data loaders from data_torch_process.py.
'''
import torch
import torch.nn as nn
import numpy as np
from torchvision.models import resnet50,ResNet50_Weights,resnet101,ResNet101_Weights,swin_v2_t,Swin_V2_T_Weights
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.nn import CrossEntropyLoss
from tqdm.auto import tqdm
from timeit import default_timer as timer
from typing import Callable, Dict, List
from torch.utils.data import DataLoader

# Import dataloaders and dataset from the correct project file
from data_torch_process import train_loader, val_loader, full_dataset

# Setup device
device = "cuda" if torch.cuda.is_available() else "cpu"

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

# 1. Model Definition (imitating model2.py)
model = swin_v2_t(weights = Swin_V2_T_Weights.DEFAULT)
#print(model)

# Freeze base layers initially
for param in model.parameters():
    param.requires_grad = False

# Unfreeze the last stage and the norm layer for fine-tuning
if hasattr(model, 'features') and isinstance(model.features, nn.Sequential):
    # Unfreeze the last stage (e.g., features[-2] for Swin-V2)
    for param in model.features[-2].parameters():
        param.requires_grad = True
    # Unfreeze the final norm layer (e.g., features[-1] for Swin-V2)
    for param in model.features[-1].parameters():
        param.requires_grad = True

# Get number of classes dynamically from the dataset
num_classes = len(full_dataset.classes)

if model._get_name() == 'ResNet':
    # Replace the classifier head
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5, inplace=True),
        nn.Linear(model.fc.in_features, num_classes)
    )
    model = model.to(device)

if model._get_name() == 'SwinTransformer':    
    in_features = model.head.in_features
    hidden_dim = in_features // 2
    model.head = nn.Sequential(
        nn.Linear(in_features, hidden_dim),
        nn.GELU(),
        nn.Dropout(p=0.5),
        nn.Linear(hidden_dim, num_classes)
    )
    model = model.to(device)

# 2. Loss Function, Optimizer, and Accuracy Function
criterion = CrossEntropyLoss(label_smoothing=0.1)

if model._get_name() == 'ResNet':
    optimiser = AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-2)
if model._get_name() == 'SwinTransformer':
    optimiser = AdamW([
        {'params': model.features[-2].parameters(), 'lr': 1e-4},
        {'params': model.features[-1].parameters(), 'lr': 1e-4},
        {'params': model.head.parameters(), 'lr': 1e-3}
    ], weight_decay=1e-2)

def accuracy_fn(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    '''Calculates accuracy between prediction and truth labels.'''
    if y_pred.size(0) != y_true.size(0):
        raise ValueError("[ERROR] Prediction and truth tensors must have the same length")
    correct = torch.eq(y_pred, y_true).sum().item()
    acc = (correct / len(y_true)) * 100
    return acc

# 3. Train and Validation Step Functions (from model2.py)
def train_step(
    model: nn.Module,
    train_dataloader: DataLoader,
    criterion: nn.Module,
    acc_fn: Callable[[torch.Tensor, torch.Tensor], float],
    optimiser: torch.optim.Optimizer,
    cutmix_prob: float,
    beta_alpha: float,
    device: str = device
) -> tuple[float, float]:
    '''Performs a single training step.'''
    train_loss, train_acc = 0, 0
    model.train()

    for X, y in tqdm(train_dataloader):
        X, y = X.to(device), y.to(device)

        # --- CutMix logic ---
        r = np.random.rand(1)
        if beta_alpha > 0 and r < cutmix_prob:
            lam = np.random.beta(beta_alpha, beta_alpha)
            rand_index = torch.randperm(X.size()[0]).to(device)
            target_a = y
            target_b = y[rand_index]
            bbx1, bby1, bbx2, bby2 = rand_bbox(X.size(), lam)
            X[:, :, bbx1:bbx2, bby1:bby2] = X[rand_index, :, bbx1:bbx2, bby1:bby2]
            lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (X.size()[-1] * X.size()[-2]))

            y_pred_logits = model(X)
            loss = criterion(y_pred_logits, target_a) * lam + criterion(y_pred_logits, target_b) * (1. - lam)
        else:
            y_pred_logits = model(X)
            loss = criterion(y_pred_logits, y)
        # --- End CutMix logic ---

        y_preds = torch.argmax(torch.softmax(y_pred_logits, dim=1), dim=1)
        train_loss += loss.item()
        acc = acc_fn(y_preds, y) # Accuracy on original labels
        train_acc += acc

        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()

    train_loss /= len(train_dataloader)
    train_acc /= len(train_dataloader)
    return train_loss, train_acc

def val_step(
    model: nn.Module,
    val_dataloader: DataLoader,
    criterion: nn.Module,
    acc_fn: Callable[[torch.Tensor, torch.Tensor], float],
    device: str = device
) -> tuple[float, float]:
    '''Performs a single validation step.'''
    val_loss, val_acc = 0, 0
    model.eval()

    with torch.inference_mode():
        for X, y in val_dataloader:
            X, y = X.to(device), y.to(device)
            y_pred_logits = model(X)
            y_preds = torch.argmax(torch.softmax(y_pred_logits, dim=1), dim=1)
            loss = criterion(y_pred_logits, y)

            val_loss += loss.item()
            acc = acc_fn(y_preds, y)
            val_acc += acc

        val_loss /= len(val_dataloader)
        val_acc /= len(val_dataloader)

    return val_loss, val_acc

# 4. Main Training Function (from model2.py)
def train_model(
    model: nn.Module,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    criterion: nn.Module,
    acc_fn: Callable[[torch.Tensor, torch.Tensor], float],
    optimiser: torch.optim.Optimizer,
    scheduler,
    num_epochs: int = 10,
    cutmix_prob: float = 0.5,
    beta_alpha: float = 1.0
) -> Dict[str, List[float]]:
    '''The main training loop.'''
    results = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        train_loss, train_acc = train_step(
            model=model, 
            train_dataloader=train_dataloader, 
            criterion=criterion, 
            acc_fn=acc_fn, 
            optimiser=optimiser, 
            cutmix_prob=cutmix_prob,
            beta_alpha=beta_alpha,
            device=device
        )
        val_loss, val_acc = val_step(model, val_dataloader, criterion, acc_fn)

        print(f'训练 Acc: {train_acc/100:.4f}, 验证 Acc: {val_acc/100:.4f}')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'flower_model_v2.pth')
            print(f"New best model saved with validation accuracy: {val_acc/100:.4f}")

        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["val_loss"].append(val_loss)
        results["val_acc"].append(val_acc)

        scheduler.step()
        lr_string = ", ".join([f"group_{i}_lr: {g['lr']:.6f}" for i, g in enumerate(optimiser.param_groups)])
        print(f"Current learning rates: [{lr_string}]")

    return results

# 5. Main Execution Block
if __name__ == '__main__':
    # Set seeds for reproducibility
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # Start timer
    start_time = timer()

    num_epochs = 500
    scheduler = CosineAnnealingWarmRestarts(optimiser, T_0=10, T_mult=2, eta_min=1e-6)

    # Start training
    model_results = train_model(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        criterion=criterion,
        acc_fn=accuracy_fn,
        optimiser=optimiser,
        scheduler=scheduler,
        num_epochs=num_epochs,
        cutmix_prob=0.2 # Temporarily disable CutMix
    )

    # End timer and print training time
    end_time = timer()
    print(f"Total training time: {end_time - start_time:.3f} seconds")
