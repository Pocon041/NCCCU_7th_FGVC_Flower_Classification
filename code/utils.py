# 深度学习和数据处理库
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm.auto import tqdm
from typing import Callable, Dict, List
from torch.utils.data import DataLoader

def supervised_contrastive_loss(global_feat, local1_feat, local2_feat, labels, temperature=0.07):
    """
    监督对比学习损失函数 (Supervised Contrastive Loss)
    
    利用真实类别标签，拉近同类别样本的特征，推远不同类别样本的特征。
    这对细粒度分类更有效，因为同类别的不同图像也会被拉近。
    
    参数:
        global_feat: 全局特征，形状为 [batch_size, feature_dim]
        local1_feat: 第一个局部特征，形状为 [batch_size, feature_dim]
        local2_feat: 第二个局部特征，形状为 [batch_size, feature_dim]
        labels: 真实类别标签，形状为 [batch_size]
        temperature: 温度参数，默认0.07（监督对比学习通常用更低的温度）
    
    返回:
        loss: 监督对比损失值
    """
    batch_size = global_feat.size(0)
    device = global_feat.device
    
    # 将全局特征和两个局部特征拼接在一起
    feats = torch.cat([global_feat, local1_feat, local2_feat], dim=0)  # [3B, D]
    
    # L2归一化
    feats = F.normalize(feats, dim=1)
    
    # 计算相似度矩阵
    sim = torch.matmul(feats, feats.T) / temperature  # [3B, 3B]
    
    # 扩展类别标签（全局、局部1、局部2使用相同的类别标签）
    labels_expanded = labels.repeat(3)  # [3B]
    
    # 自身mask，排除对角线
    self_mask = torch.eye(3 * batch_size, dtype=torch.bool, device=device)
    
    # 正样本mask：同类别的样本（包括同一图像的不同视角 + 同类别的不同图像）
    pos_mask = torch.eq(labels_expanded.view(-1, 1), labels_expanded.view(1, -1))
    pos_mask = pos_mask & ~self_mask  # 排除自身
    
    # 计算指数相似度
    exp_sim = torch.exp(sim)
    
    # 分母：所有非自身样本的指数相似度之和
    denominator = (exp_sim * ~self_mask).sum(dim=1, keepdim=True)  # [3B, 1]
    
    # log概率
    log_prob = sim - torch.log(denominator + 1e-8)  # [3B, 3B]
    
    # 每个样本的正样本数量
    pos_count = pos_mask.sum(dim=1)  # [3B]
    
    # 对正样本对的负log概率求平均
    loss = -(log_prob * pos_mask).sum(dim=1) / (pos_count + 1e-8)
    
    # 过滤掉没有正样本的情况（理论上不会发生，但保险起见）
    valid_mask = pos_count > 0
    if valid_mask.sum() > 0:
        loss = loss[valid_mask].mean()
    else:
        loss = loss.mean()
    
    return loss

def rand_bbox(size, lam):
    """
    CutMix数据增强的随机边界框生成函数
    
    根据给定的lambda参数，生成一个随机的矩形裁剪区域。
    裁剪区域的面积比例约为 (1 - lam)。
    
    参数:
        size: 输入张量的尺寸 [batch_size, channels, height, width]
        lam: 混合比例参数，取值范围[0, 1]
    
    返回:
        bbx1, bby1, bbx2, bby2: 边界框的左上角和右下角坐标
    """
    # 获取图像的宽度和高度
    W = size[2]
    H = size[3]
    
    # 根据lambda计算裁剪区域的比例
    # cut_rat是边长的比例，面积比例为cut_rat^2 ≈ 1-lam
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)  # 裁剪宽度
    cut_h = int(H * cut_rat)  # 裁剪高度

    # 随机选择裁剪区域的中心点
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    # 计算边界框的四个坐标，并确保在图像范围内
    bbx1 = np.clip(cx - cut_w // 2, 0, W)  # 左边界
    bby1 = np.clip(cy - cut_h // 2, 0, H)  # 上边界
    bbx2 = np.clip(cx + cut_w // 2, 0, W)  # 右边界
    bby2 = np.clip(cy + cut_h // 2, 0, H)  # 下边界

    return bbx1, bby1, bbx2, bby2

def accuracy_fn(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """
    计算分类准确率的工具函数
    
    参数:
        y_pred: 预测的类别标签，形状为 [batch_size]
        y_true: 真实的类别标签，形状为 [batch_size]
    
    返回:
        acc: 准确率百分比，范围 [0, 100]
    """
    # 检查预测和真实标签的长度是否一致
    if y_pred.size(0) != y_true.size(0):
        raise ValueError("[ERROR] Prediction and truth tensors must have the same length")
    
    # 计算预测正确的样本数量
    correct = torch.eq(y_pred, y_true).sum().item()
    
    # 计算准确率百分比
    acc = (correct / len(y_true)) * 100
    
    return acc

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
    lambda_g: float = 0.5,
    lambda_l1: float = 0.5,
    lambda_l2: float = 0.5,
    lambda_fcl: float = 0.1,
    lambda_cp: float = 0.0,
    lambda_sa: float = 0.01,
    lambda_info_nce: float = 0.05
) -> tuple[float, float]:
    """
    训练步骤，Mixup + CutMix 组合 + 多任务损失 + FCL + CP + SA
    
    Args:
        lambda_g: 全局分支的辅助损失权重 (平衡: 0.5)
        lambda_l1: 局部分支1的辅助损失权重 (平衡: 0.5)
        lambda_l2: 局部分支2的辅助损失权重 (平衡: 0.5)
        lambda_fcl: 特征互补性损失权重（鼓励两个局部分支关注不同区域）
        lambda_cp: 权重塌缩惩罚权重
        lambda_sa: 空间注意力选择性损失权重（新增，鼓励空间差异性）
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
                
                # 前向传播：模型返回多个输出
                # final_logits: 融合后的最终分类logits
                # logits_g: 全局分支的分类logits
                # logits_l1: 第一个局部分支的分类logits
                # logits_l2: 第二个局部分支的分类logits
                # features_and_weights: (全局特征, 局部1特征, 局部2特征, 融合权重)
                # attention_info: 空间注意力信息 (注意力图, 注意力logits)
                outputs = model(X)
                if len(outputs) == 6:
                    final_logits, logits_g, logits_l1, logits_l2, features_and_weights, attention_info = outputs
                else:
                    # 兼容旧版本模型（如果没有返回attention_info）
                    final_logits, logits_g, logits_l1, logits_l2, features_and_weights = outputs
                    attention_info = None
                
                # 解包特征和权重
                global_feat, local1_feat, local2_feat, weights = features_and_weights
                
                # 多任务损失：对每个分支分别计算CutMix损失
                # CutMix损失是两个标签损失的加权平均，权重由lambda决定
                loss_final = criterion(final_logits, target_a) * lam + criterion(final_logits, target_b) * (1. - lam)
                loss_g = criterion(logits_g, target_a) * lam + criterion(logits_g, target_b) * (1. - lam)
                loss_l1 = criterion(logits_l1, target_a) * lam + criterion(logits_l1, target_b) * (1. - lam)
                loss_l2 = criterion(logits_l2, target_a) * lam + criterion(logits_l2, target_b) * (1. - lam)
                
                # 特征互补性损失 (FDL - Feature Diversity Loss)
                # 使用负余弦相似度促进两个局部分支学习互补的特征表示
                # 鼓励两个分支关注不同的判别性区域
                local1_norm = F.normalize(local1_feat, dim=1)
                local2_norm = F.normalize(local2_feat, dim=1)
                loss_fcl = F.cosine_similarity(local1_norm, local2_norm, dim=1).mean()
                
                # 监督对比学习损失：拉近同类别样本，推远不同类别样本
                loss_contrast = supervised_contrastive_loss(global_feat, local1_feat, local2_feat, y)
                
                # 权重塌缩惩罚 (CP - Collapse Penalty)
                # 防止融合权重退化为只依赖单一分支（通常是全局分支）
                # 理想情况：weights ≈ [1, 0, 0] 会被惩罚，鼓励多分支协同
                loss_cp = (weights[0] - 1)**2 + weights[1]**2 + weights[2]**2
                
                # 空间注意力选择性损失 (SA - Spatial Attention Selectivity Loss)
                # 目的：鼓励注意力机制产生有意义的、多样化的注意力模式
                loss_sa = 0.0
                if attention_info is not None and lambda_sa > 0:
                    spatial_map, spatial_logits = attention_info
                    if spatial_logits is not None:
                        # 方法1: 鼓励attention map有方差（避免所有位置权重相同）
                        # 使用负方差作为损失，最小化负方差等价于最大化方差
                        att_var = spatial_map.var()
                        att_mean = spatial_map.mean()
                        loss_sa = -att_var * 0.5  # 系数0.5控制鼓励强度
                        
                        # 方法2: 防止sigmoid饱和（logits过大导致梯度消失）
                        # 惩罚过大的logits值，保持在合理范围内
                        logits_mean_abs = spatial_logits.abs().mean()
                        logits_max = spatial_logits.abs().max()
                        # 如果平均绝对值超过2.0，施加惩罚
                        loss_sa += F.relu(logits_mean_abs - 2.0) * 0.1
                        # 如果最大绝对值超过3.0，施加更强惩罚
                        loss_sa += F.relu(logits_max - 3.0) * 0.2
                        
                        # 方法3: 基于熵的差异性度量
                        # 熵越大表示注意力分布越均匀/多样化
                        # 先将attention map归一化到[0,1]范围
                        att_normalized = (spatial_map - spatial_map.min()) / (spatial_map.max() - spatial_map.min() + 1e-8)
                        att_flat = att_normalized.flatten(1)  # 展平空间维度
                        # 转换为概率分布
                        att_probs = att_flat / (att_flat.sum(dim=1, keepdim=True) + 1e-8)
                        # 计算香农熵: H = -sum(p * log(p))
                        att_entropy = -(att_probs * torch.log(att_probs + 1e-8)).sum(dim=1).mean()
                        # 归一化熵到[0,1]范围（最大熵为log(N)，N是空间位置数）
                        max_entropy = torch.log(torch.tensor(att_flat.shape[1], dtype=torch.float32, device=spatial_map.device))
                        normalized_entropy = att_entropy / (max_entropy + 1e-8)
                        # 鼓励归一化熵接近或超过0.5（避免过度集中）
                        loss_sa += -(normalized_entropy - 0.5) ** 2 * 0.3
                
                # 总损失：多个损失项的加权和
                # - loss_final: 主任务损失（融合后的分类损失）
                # - lambda_g * loss_g: 全局分支辅助损失
                # - lambda_l1 * loss_l1: 局部分支1辅助损失
                # - lambda_l2 * loss_l2: 局部分支2辅助损失
                # - lambda_fcl * loss_fcl: 特征互补性损失（余弦相似度，越小越互补）
                # - lambda_cp * loss_cp: 权重塌缩惩罚
                # - lambda_sa * loss_sa: 空间注意力选择性损失
                # - lambda_info_nce * loss_contrast: InfoNCE对比损失
                loss = (loss_final + lambda_g * loss_g + lambda_l1 * loss_l1 + lambda_l2 * loss_l2 + 
                        lambda_fcl * loss_fcl + lambda_cp * loss_cp + lambda_sa * loss_sa + lambda_info_nce * loss_contrast)
                y_pred = final_logits  # 使用融合后的logits计算准确率
            else:
                # Mixup数据增强：线性混合图像和标签
                # 从Beta分布采样混合比例lambda
                lam = np.random.beta(mixup_alpha, mixup_alpha)
                # 随机打乱索引，用于选择要混合的样本对
                index = torch.randperm(X.size(0)).to(device)
                # 对图像进行线性混合
                mixed_x = lam * X + (1 - lam) * X[index, :]
                # 保存两个标签，用于计算混合损失
                y_a, y_b = y, y[index]
                
                # 模型返回 6 个值
                outputs = model(mixed_x)
                if len(outputs) == 6:
                    final_logits, logits_g, logits_l1, logits_l2, features_and_weights, attention_info = outputs
                else:
                    final_logits, logits_g, logits_l1, logits_l2, features_and_weights = outputs
                    attention_info = None
                
                global_feat, local1_feat, local2_feat, weights = features_and_weights
                
                # 多任务损失
                loss_final = lam * criterion(final_logits, y_a) + (1 - lam) * criterion(final_logits, y_b)
                loss_g = lam * criterion(logits_g, y_a) + (1 - lam) * criterion(logits_g, y_b)
                loss_l1 = lam * criterion(logits_l1, y_a) + (1 - lam) * criterion(logits_l1, y_b)
                loss_l2 = lam * criterion(logits_l2, y_a) + (1 - lam) * criterion(logits_l2, y_b)
                
                # FDL + 监督对比损失（互补性损失）
                local1_norm = F.normalize(local1_feat, dim=1)
                local2_norm = F.normalize(local2_feat, dim=1)
                loss_fcl = F.cosine_similarity(local1_norm, local2_norm, dim=1).mean()
                loss_contrast = supervised_contrastive_loss(global_feat, local1_feat, local2_feat, y)
                loss_cp = (weights[0] - 1)**2 + weights[1]**2 + weights[2]**2
                
                # 空间注意力选择性损失 (SA)
                loss_sa = 0.0
                if attention_info is not None and lambda_sa > 0:
                    spatial_map, spatial_logits = attention_info
                    if spatial_logits is not None:
                        att_var = spatial_map.var()
                        loss_sa = -att_var * 0.5
                        logits_mean_abs = spatial_logits.abs().mean()
                        logits_max = spatial_logits.abs().max()
                        loss_sa += F.relu(logits_mean_abs - 2.0) * 0.1
                        loss_sa += F.relu(logits_max - 3.0) * 0.2
                        # 熵损失
                        att_normalized = (spatial_map - spatial_map.min()) / (spatial_map.max() - spatial_map.min() + 1e-8)
                        att_flat = att_normalized.flatten(1)
                        att_probs = att_flat / (att_flat.sum(dim=1, keepdim=True) + 1e-8)
                        att_entropy = -(att_probs * torch.log(att_probs + 1e-8)).sum(dim=1).mean()
                        max_entropy = torch.log(torch.tensor(att_flat.shape[1], dtype=torch.float32, device=spatial_map.device))
                        normalized_entropy = att_entropy / (max_entropy + 1e-8)
                        loss_sa += -(normalized_entropy - 0.5) ** 2 * 0.3
                
                loss = (loss_final + lambda_g * loss_g + lambda_l1 * loss_l1 + lambda_l2 * loss_l2 + 
                        lambda_fcl * loss_fcl + lambda_cp * loss_cp + lambda_sa * loss_sa + lambda_info_nce * loss_contrast)
                y_pred = final_logits
        else:
            # 标准训练（不使用数据增强）
            outputs = model(X)
            if len(outputs) == 6:
                final_logits, logits_g, logits_l1, logits_l2, features_and_weights, attention_info = outputs
            else:
                final_logits, logits_g, logits_l1, logits_l2, features_and_weights = outputs
                attention_info = None
            
            global_feat, local1_feat, local2_feat, weights = features_and_weights
            
            # 多任务损失
            loss_final = criterion(final_logits, y)
            loss_g = criterion(logits_g, y)
            loss_l1 = criterion(logits_l1, y)
            loss_l2 = criterion(logits_l2, y)
            
            # FDL: 特征互补性损失 + 监督对比损失
            # 使用余弦相似度（值越小表示越互补）
            local1_norm = F.normalize(local1_feat, dim=1)
            local2_norm = F.normalize(local2_feat, dim=1)
            loss_fcl = F.cosine_similarity(local1_norm, local2_norm, dim=1).mean()
            loss_contrast = supervised_contrastive_loss(global_feat, local1_feat, local2_feat, y)
            
            # CP: 权重塌缩惩罚
            loss_cp = (weights[0] - 1)**2 + weights[1]**2 + weights[2]**2
            
            # 空间注意力选择性损失 (SA): 鼓励空间注意力有差异性
            loss_sa = 0.0
            if attention_info is not None and lambda_sa > 0:
                spatial_map, spatial_logits = attention_info
                if spatial_logits is not None:
                    # 方法1: 鼓励attention map有方差
                    att_var = spatial_map.var()
                    att_mean = spatial_map.mean()
                    loss_sa = -att_var * 0.5  # 增大权重
                    
                    # 方法2: 惩罚过大的logits（防止sigmoid饱和）
                    logits_mean_abs = spatial_logits.abs().mean()
                    logits_max = spatial_logits.abs().max()
                    loss_sa += F.relu(logits_mean_abs - 2.0) * 0.1
                    loss_sa += F.relu(logits_max - 3.0) * 0.2
                    
                    # 方法3: 鼓励熵（差异性）
                    att_normalized = (spatial_map - spatial_map.min()) / (spatial_map.max() - spatial_map.min() + 1e-8)
                    att_flat = att_normalized.flatten(1)
                    att_probs = att_flat / (att_flat.sum(dim=1, keepdim=True) + 1e-8)
                    att_entropy = -(att_probs * torch.log(att_probs + 1e-8)).sum(dim=1).mean()
                    max_entropy = torch.log(torch.tensor(att_flat.shape[1], dtype=torch.float32, device=spatial_map.device))
                    normalized_entropy = att_entropy / (max_entropy + 1e-8)
                    loss_sa += -(normalized_entropy - 0.5) ** 2 * 0.3
            
            loss = (loss_final + lambda_g * loss_g + lambda_l1 * loss_l1 + lambda_l2 * loss_l2 + 
                    lambda_fcl * loss_fcl + lambda_cp * loss_cp + lambda_sa * loss_sa + lambda_info_nce * loss_contrast)
            y_pred = final_logits
        
        # 反向传播和参数更新
        optimiser.zero_grad()  # 清空梯度
        loss.backward()  # 计算梯度
        optimiser.step()  # 更新参数
        
        # 更新指数移动平均（EMA）模型
        # EMA通过维护参数的移动平均来提高模型的泛化性能
        if ema is not None:
            ema.update(model)
        
        # 累积训练损失
        train_loss += loss.item()
        
        # 计算预测类别并累积准确率
        y_pred_class = torch.argmax(y_pred, dim=1)
        train_acc += acc_fn(y_pred_class, y)
    
    # 计算平均训练损失和准确率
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
    验证步骤，支持测试时增强（TTA）和指数移动平均（EMA）
    
    参数:
        model: 要验证的模型
        val_dataloader: 验证数据加载器
        criterion: 损失函数
        acc_fn: 准确率计算函数
        device: 计算设备（'cuda'或'cpu'）
        use_tta: 是否使用测试时增强
        tta_augmenter: TTA增强器对象
        use_ema: 是否使用EMA模型参数
        ema: EMA对象
    
    返回:
        val_loss: 平均验证损失
        val_acc: 平均验证准确率
    """
    val_loss, val_acc = 0, 0
    model.eval()  # 设置为评估模式（关闭dropout和batchnorm的训练行为）
    
    # 如果使用EMA，将模型参数临时替换为EMA维护的影子参数
    # 这通常能提供更稳定和更好的验证性能
    if use_ema and ema is not None:
        ema.apply_shadow(model)
    
    # 关闭梯度计算以节省内存和加速推理
    with torch.no_grad():
        for X, y in tqdm(val_dataloader, desc="验证中"):
            X, y = X.to(device), y.to(device)
            
            # 根据配置选择是否使用测试时增强
            if use_tta and tta_augmenter is not None:
                # TTA：对多个增强版本的预测结果取平均（用于准确率计算）
                y_pred = tta_augmenter(model, X)
                # 为了与训练损失可比，使用原始模型输出计算多分支复合损失
                outputs = model(X)
                if len(outputs) >= 4:
                    final_logits, logits_g, logits_l1, logits_l2 = outputs[:4]
                    loss_final = criterion(final_logits, y)
                    loss_g = criterion(logits_g, y)
                    loss_l1 = criterion(logits_l1, y)
                    loss_l2 = criterion(logits_l2, y)
                    loss = loss_final + 0.5 * loss_g + 0.5 * loss_l1 + 0.5 * loss_l2
                else:
                    loss = criterion(y_pred, y)
            else:
                outputs = model(X)
                if len(outputs) >= 4:
                    final_logits, logits_g, logits_l1, logits_l2 = outputs[:4]
                    loss_final = criterion(final_logits, y)
                    loss_g = criterion(logits_g, y)
                    loss_l1 = criterion(logits_l1, y)
                    loss_l2 = criterion(logits_l2, y)
                    loss = loss_final + 0.5 * loss_g + 0.5 * loss_l1 + 0.5 * loss_l2
                else:
                    final_logits = outputs
                    loss = criterion(final_logits, y)
                y_pred = final_logits
            
            val_loss += loss.item()
            
            # 计算预测类别并累积准确率
            y_pred_class = torch.argmax(y_pred, dim=1)
            val_acc += acc_fn(y_pred_class, y)
    
    # 验证完成后，恢复模型的原始训练参数
    # 这样后续的训练步骤不会受到EMA参数的影响
    if use_ema and ema is not None:
        ema.restore(model)
    
    # 计算平均验证损失和准确率
    val_loss /= len(val_dataloader)
    val_acc /= len(val_dataloader)
    
    return val_loss, val_acc

def save_checkpoint(epoch, model, optimizer, scheduler, best_val_acc, results, ema, path):
    """
    保存训练检查点，用于恢复训练或模型部署
    
    参数:
        epoch: 当前训练轮次
        model: 模型对象
        optimizer: 优化器对象
        scheduler: 学习率调度器对象
        best_val_acc: 当前最佳验证准确率
        results: 训练历史记录字典
        ema: EMA对象（可选）
        path: 检查点保存路径
    """
    # 构建检查点字典，包含所有训练状态
    checkpoint = {
        'epoch': epoch,  # 当前轮次
        'model_state_dict': model.state_dict(),  # 模型参数
        'optimizer_state_dict': optimizer.state_dict(),  # 优化器状态
        'scheduler_state_dict': scheduler.state_dict(),  # 学习率调度器状态
        'best_val_acc': best_val_acc,  # 最佳验证准确率
        'results': results,  # 训练历史（损失、准确率等）
    }
    
    # 如果使用了EMA，也保存EMA的影子参数
    if ema is not None:
        checkpoint['ema_shadow'] = ema.shadow
    
    # 保存检查点到磁盘
    torch.save(checkpoint, path)
    print(f"检查点已保存: {path} (Epoch {epoch})")