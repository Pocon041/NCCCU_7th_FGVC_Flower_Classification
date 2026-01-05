import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm.auto import tqdm
from typing import Callable, Dict, List
from torch.utils.data import DataLoader

def rand_bbox(size, lam):
    """CutMix 的边界框生成"""
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2

def accuracy_fn(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    if y_pred.size(0) != y_true.size(0):
        raise ValueError("[ERROR] Prediction and truth tensors must have the same length")
    correct = torch.eq(y_pred, y_true).sum().item()
    acc = (correct / len(y_true)) * 100
    return acc

def apply_margin_logits(logits: torch.Tensor, labels: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
    """在logits空间上对真实类别引入additive margin"""
    logits_m = logits.clone()
    batch_indices = torch.arange(logits.size(0), device=logits.device)
    logits_m[batch_indices, labels] -= margin
    return logits_m


def margin_ce_loss(logits: torch.Tensor, labels: torch.Tensor, criterion: nn.Module, margin: float = 0.2) -> torch.Tensor:
    """基于logits的margin cross-entropy封装，复用现有criterion"""
    logits_m = apply_margin_logits(logits, labels, margin)
    return criterion(logits_m, labels)


def complementary_fcl(local1_feat: torch.Tensor, local2_feat: torch.Tensor, target_sim: float = 0.5) -> torch.Tensor:
    """特征互补损失：只惩罚局部分支过度相似，鼓励适度差异"""
    cos_sim = F.cosine_similarity(local1_feat, local2_feat, dim=1)
    loss = F.relu(cos_sim - target_sim).mean()
    return loss


def uniform_cp_loss(weights: torch.Tensor) -> torch.Tensor:
    """权重塌缩惩罚：鼓励全局和局部权重接近均匀分布"""
    target = torch.full_like(weights, 1.0 / weights.numel())
    return F.mse_loss(weights, target)


def train_step(
    model: nn.Module,
    train_dataloader: DataLoader,
    criterion: nn.Module,
    acc_fn: Callable[[torch.Tensor, torch.Tensor], float],
    optimiser: torch.optim.Optimizer,
    augment_prob: float,
    mixup_alpha: float,
    cutmix_alpha: float,
    ema=None,
    device: str = "cuda",
    lambda_g: float = 0.3,
    lambda_l1: float = 0.8,
    lambda_l2: float = 0.8,
    lambda_fcl: float = 0.1,
    lambda_cp: float = 0.001
) -> tuple[float, float]:
    """
    训练步骤，Mixup + CutMix 组合 + 多任务损失 + FCL + CP
    
    Args:
        lambda_g: 全局分支的辅助损失权重 (反偷懒: 0.5 -> 0.3)
        lambda_l1: 局部分支1的辅助损失权重 (增强: 0.3 -> 0.8)
        lambda_l2: 局部分支2的辅助损失权重 (增强: 0.2 -> 0.8)
        lambda_fcl: 特征一致性损失权重
        lambda_cp: 权重塌缩惩罚权重
    """
    train_loss, train_acc = 0, 0
    model.train()
    
    for X, y in tqdm(train_dataloader, desc="训练中"):
        X, y = X.to(device), y.to(device)
        r = np.random.rand(1)
        
        # 30%概率应用数据增强
        if r < augment_prob:
            # 50%概率 CutMix，50%概率 Mixup
            use_cutmix = np.random.rand(1) < 0.5
            
            if use_cutmix and cutmix_alpha > 0:
                # CutMix：裁剪并粘贴图像区域
                lam = np.random.beta(cutmix_alpha, cutmix_alpha)
                rand_index = torch.randperm(X.size()[0]).to(device)
                target_a, target_b = y, y[rand_index]
                
                bbx1, bby1, bbx2, bby2 = rand_bbox(X.size(), lam)
                X[:, :, bbx1:bbx2, bby1:bby2] = X[rand_index, :, bbx1:bbx2, bby1:bby2]
                
                # 根据实际裁剪面积调整 lambda
                lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (X.size()[-1] * X.size()[-2]))
                
                # 模型返回 5 个值: logits + features_and_weights
                final_logits, logits_g, logits_l1, logits_l2, features_and_weights = model(X)
                local1_feat, local2_feat, weights = features_and_weights
                
                # 多任务损失：每个分支都计算损失
                loss_final = margin_ce_loss(final_logits, target_a, criterion) * lam + \
                             margin_ce_loss(final_logits, target_b, criterion) * (1. - lam)
                loss_g = criterion(logits_g, target_a) * lam + criterion(logits_g, target_b) * (1. - lam)
                loss_l1 = criterion(logits_l1, target_a) * lam + criterion(logits_l1, target_b) * (1. - lam)
                loss_l2 = criterion(logits_l2, target_a) * lam + criterion(logits_l2, target_b) * (1. - lam)
                
                # 特征互补损失 (FCL): 只惩罚过度相似，鼓励局部视角互补
                loss_fcl = complementary_fcl(local1_feat, local2_feat)
                
                # 权重塌缩惩罚 (CP): 鼓励三分支权重接近均匀分布
                loss_cp = uniform_cp_loss(weights)
                
                # 总损失 = 主损失 + 辅助损失 + FCL + CP
                loss = (loss_final + lambda_g * loss_g + lambda_l1 * loss_l1 + lambda_l2 * loss_l2 + 
                        lambda_fcl * loss_fcl + lambda_cp * loss_cp)
                y_pred = final_logits  # 用于准确率计算
            else:
                # Mixup：线性混合图像和标签
                lam = np.random.beta(mixup_alpha, mixup_alpha)
                index = torch.randperm(X.size(0)).to(device)
                mixed_x = lam * X + (1 - lam) * X[index, :]
                y_a, y_b = y, y[index]
                
                # 模型返回 5 个值
                final_logits, logits_g, logits_l1, logits_l2, features_and_weights = model(mixed_x)
                local1_feat, local2_feat, weights = features_and_weights
                
                # 多任务损失
                loss_final = lam * margin_ce_loss(final_logits, y_a, criterion) + \
                             (1 - lam) * margin_ce_loss(final_logits, y_b, criterion)
                loss_g = lam * criterion(logits_g, y_a) + (1 - lam) * criterion(logits_g, y_b)
                loss_l1 = lam * criterion(logits_l1, y_a) + (1 - lam) * criterion(logits_l1, y_b)
                loss_l2 = lam * criterion(logits_l2, y_a) + (1 - lam) * criterion(logits_l2, y_b)
                
                # FCL + CP：互补特征 + 均匀权重
                loss_fcl = complementary_fcl(local1_feat, local2_feat)
                loss_cp = uniform_cp_loss(weights)
                
                loss = (loss_final + lambda_g * loss_g + lambda_l1 * loss_l1 + lambda_l2 * loss_l2 + 
                        lambda_fcl * loss_fcl + lambda_cp * loss_cp)
                y_pred = final_logits
        else:
            # 标准训练
            final_logits, logits_g, logits_l1, logits_l2, features_and_weights = model(X)
            local1_feat, local2_feat, weights = features_and_weights
            
            # 多任务损失
            loss_final = margin_ce_loss(final_logits, y, criterion)
            loss_g = criterion(logits_g, y)
            loss_l1 = criterion(logits_l1, y)
            loss_l2 = criterion(logits_l2, y)
            
            # FCL: 特征互补损失
            loss_fcl = complementary_fcl(local1_feat, local2_feat)
            
            # CP: 权重塌缩惩罚（均匀权重约束）
            loss_cp = uniform_cp_loss(weights)
            
            loss = (loss_final + lambda_g * loss_g + lambda_l1 * loss_l1 + lambda_l2 * loss_l2 + 
                    lambda_fcl * loss_fcl + lambda_cp * loss_cp)
            y_pred = final_logits
        
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        
        # 更新 EMA
        if ema is not None:
            ema.update(model)
        
        train_loss += loss.item()
        y_pred_class = torch.argmax(y_pred, dim=1)
        train_acc += acc_fn(y_pred_class, y)
    
    train_loss /= len(train_dataloader)
    train_acc /= len(train_dataloader)
    return train_loss, train_acc

def val_step(
    model: nn.Module,
    val_dataloader: DataLoader,
    criterion: nn.Module,
    acc_fn: Callable[[torch.Tensor, torch.Tensor], float],
    device: str,
    use_tta: bool = True,
    tta_augmenter = None,
    use_ema: bool = True,
    ema = None
) -> tuple[float, float]:
    """
    验证步骤，支持 TTA 和 EMA
    """
    val_loss, val_acc = 0, 0
    model.eval()
    
    # 如果使用 EMA，应用 EMA 参数进行验证
    if use_ema and ema is not None:
        ema.apply_shadow(model)
    
    with torch.no_grad():
        for X, y in tqdm(val_dataloader, desc="验证中"):
            X, y = X.to(device), y.to(device)
            
            if use_tta and tta_augmenter is not None:
                y_pred = tta_augmenter(model, X)
            else:
                # 模型返回 4 个 logits，验证时只使用 final_logits
                final_logits, _, _, _ = model(X)
                y_pred = final_logits
            
            # 验证时只计算 final logits 的损失
            loss = criterion(y_pred, y)
            val_loss += loss.item()
            
            y_pred_class = torch.argmax(y_pred, dim=1)
            val_acc += acc_fn(y_pred_class, y)
    
    # 恢复原始模型参数
    if use_ema and ema is not None:
        ema.restore(model)
    
    val_loss /= len(val_dataloader)
    val_acc /= len(val_dataloader)
    return val_loss, val_acc

def save_checkpoint(epoch, model, optimizer, scheduler, best_val_acc, results, ema, path):
    """保存训练检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_acc': best_val_acc,
        'results': results,
    }
    
    # 保存 EMA 状态
    if ema is not None:
        checkpoint['ema_shadow'] = ema.shadow
    
    torch.save(checkpoint, path)
    print(f"✓ 检查点已保存: {path} (Epoch {epoch})")