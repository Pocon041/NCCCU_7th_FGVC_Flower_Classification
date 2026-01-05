# 深度学习和数据处理库
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm.auto import tqdm
from typing import Callable, Dict, List
from torch.utils.data import DataLoader


# ==================== TransFG 专用损失函数 ====================

def transfg_contrastive_loss(contrastive_features, labels, temperature=0.5):
    """
    TransFG 对比学习损失 (Supervised Contrastive Loss)
    
    让同类样本的 part features 更接近，不同类样本的 part features 更远
    
    Args:
        contrastive_features: [B, num_parts, proj_dim] - 投影后的 part 特征
        labels: [B] - 类别标签
        temperature: 温度参数 (增大以稳定训练)
        
    Returns:
        loss: 对比学习损失
    """
    if contrastive_features is None:
        return torch.tensor(0.0)
    
    B, P, D = contrastive_features.shape
    device = contrastive_features.device
    
    # 将所有 part features 展平并归一化: [B * P, D]
    features = F.normalize(contrastive_features.view(B * P, D), dim=-1)
    
    # 扩展标签: 每个样本的所有 parts 共享相同标签
    expanded_labels = labels.unsqueeze(1).expand(-1, P).reshape(-1)  # [B * P]
    
    # 计算相似度矩阵
    sim_matrix = torch.matmul(features, features.T) / temperature  # [B*P, B*P]
    
    # 数值稳定性: 减去最大值
    sim_matrix = sim_matrix - sim_matrix.max(dim=1, keepdim=True)[0].detach()
    
    # 创建正样本 mask: 相同标签的样本对 (排除自身)
    label_mask = expanded_labels.unsqueeze(0) == expanded_labels.unsqueeze(1)
    identity_mask = torch.eye(B * P, device=device, dtype=torch.bool)
    pos_mask = label_mask & (~identity_mask)
    
    # 计算 SupCon 损失
    exp_sim = torch.exp(sim_matrix)
    
    # 分母: 所有负样本 + 当前正样本
    denominator = (exp_sim * (~identity_mask).float()).sum(dim=1, keepdim=True)
    log_prob = sim_matrix - torch.log(denominator + 1e-8)
    
    # 对正样本对计算损失
    pos_count = pos_mask.sum(dim=1).clamp(min=1)
    loss = -(log_prob * pos_mask.float()).sum(dim=1) / pos_count
    
    # 只对有正样本的行计算损失
    valid_mask = pos_mask.sum(dim=1) > 0
    if valid_mask.sum() > 0:
        loss = loss[valid_mask].mean()
    else:
        loss = torch.tensor(0.0, device=device)
    
    return loss


def transfg_diversity_loss(part_features, min_distance=0.1):
    """
    Part 多样性损失
    
    鼓励不同的 part tokens 关注不同的区域，避免冗余
    
    Args:
        part_features: [B, num_parts, D] - Part token 特征
        min_distance: 最小距离阈值
        
    Returns:
        loss: 多样性损失
    """
    B, P, D = part_features.shape
    
    # 归一化
    features_norm = F.normalize(part_features, dim=-1)  # [B, P, D]
    
    # 计算所有 part 之间的相似度
    sim_matrix = torch.bmm(features_norm, features_norm.transpose(1, 2))  # [B, P, P]
    
    # 排除对角线 (自身相似度)
    mask = ~torch.eye(P, device=part_features.device, dtype=torch.bool).unsqueeze(0)
    
    # 惩罚过高的相似度 (希望 parts 互不相同)
    off_diag_sim = sim_matrix[mask.expand(B, -1, -1)].view(B, -1)
    
    # 使用 hinge loss: 当相似度超过阈值时惩罚
    loss = F.relu(off_diag_sim - (1 - min_distance)).mean()
    
    return loss


def transfg_smoothness_loss(attention_weights):
    """
    注意力平滑性损失
    
    防止注意力过于集中在少数 patches 上
    
    Args:
        attention_weights: [B, num_parts, N] - Part tokens 对 patches 的注意力权重
        
    Returns:
        loss: 熵正则化损失
    """
    if attention_weights is None:
        return torch.tensor(0.0)
    
    # 计算注意力熵 (越大越分散)
    entropy = -(attention_weights * torch.log(attention_weights + 1e-8)).sum(dim=-1)
    
    # 我们希望适度的熵 (不要太集中也不要太分散)
    # 使用负熵作为损失鼓励一定程度的集中
    target_entropy = 2.0  # 目标熵值
    loss = (entropy - target_entropy).abs().mean()
    
    return loss


class TransFGLoss(nn.Module):
    """
    TransFG 综合损失函数
    
    包含:
    1. 分类损失 (CE + Label Smoothing)
    2. 对比学习损失
    3. Part 多样性损失
    """
    def __init__(
        self, 
        num_classes=152,
        label_smoothing=0.1,
        lambda_cls=1.0,
        lambda_parts=0.5,
        lambda_contrastive=0.1,
        lambda_diversity=0.05
    ):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.lambda_cls = lambda_cls
        self.lambda_parts = lambda_parts
        self.lambda_contrastive = lambda_contrastive
        self.lambda_diversity = lambda_diversity
        
    def forward(self, outputs, labels):
        """
        计算 TransFG 总损失
        
        Args:
            outputs: dict - TransFG 模型输出
            labels: [B] - 真实标签
            
        Returns:
            total_loss: 总损失
            loss_dict: 各项损失的字典
        """
        device = labels.device
        
        # 1. 主分类损失 (final logits)
        loss_final = self.ce_loss(outputs['final_logits'], labels)
        
        # 2. CLS 分支损失
        loss_cls = self.ce_loss(outputs['logits_cls'], labels)
        
        # 3. Fusion 分支损失
        loss_fusion = self.ce_loss(outputs['logits_fusion'], labels)
        
        # 4. Part 分支损失
        loss_parts = torch.tensor(0.0, device=device)
        for logits_part in outputs['logits_parts']:
            loss_parts = loss_parts + self.ce_loss(logits_part, labels)
        loss_parts = loss_parts / len(outputs['logits_parts'])
        
        # 5. 对比学习损失
        loss_contrastive = torch.tensor(0.0, device=device)
        if outputs.get('contrastive_features') is not None:
            loss_contrastive = transfg_contrastive_loss(
                outputs['contrastive_features'], labels
            )
        
        # 6. Part 多样性损失
        loss_diversity = transfg_diversity_loss(outputs['part_features'])
        
        # 总损失
        total_loss = (
            self.lambda_cls * loss_final +
            self.lambda_cls * 0.5 * (loss_cls + loss_fusion) +
            self.lambda_parts * loss_parts +
            self.lambda_contrastive * loss_contrastive +
            self.lambda_diversity * loss_diversity
        )
        
        loss_dict = {
            'total': total_loss.item(),
            'final': loss_final.item(),
            'cls': loss_cls.item(),
            'fusion': loss_fusion.item(),
            'parts': loss_parts.item(),
            'contrastive': loss_contrastive.item() if isinstance(loss_contrastive, torch.Tensor) else 0.0,
            'diversity': loss_diversity.item()
        }
        
        return total_loss, loss_dict


def transfg_train_step(
    model: nn.Module,
    train_dataloader: DataLoader,
    criterion: TransFGLoss,
    acc_fn: Callable[[torch.Tensor, torch.Tensor], float],
    optimiser: torch.optim.Optimizer,
    ema=None,
    device: str = "cuda",
    mixup_alpha: float = 0.4,
    cutmix_alpha: float = 0.4,
    augment_prob: float = 0.3
) -> tuple[float, float, dict]:
    """
    TransFG 训练步骤
    
    Args:
        model: TransFG 模型
        train_dataloader: 训练数据加载器
        criterion: TransFGLoss 损失函数
        acc_fn: 准确率计算函数
        optimiser: 优化器
        ema: EMA 对象 (可选)
        device: 设备
        mixup_alpha: Mixup alpha 参数
        cutmix_alpha: CutMix alpha 参数
        augment_prob: 数据增强概率
        
    Returns:
        avg_loss: 平均损失
        avg_acc: 平均准确率
        avg_loss_dict: 各项损失的平均值
    """
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    total_loss_dict = {}
    num_batches = 0
    
    for X, y in tqdm(train_dataloader, desc="训练中"):
        X, y = X.to(device), y.to(device)
        
        # 数据增强
        use_augment = np.random.rand() < augment_prob
        mixed_labels = None
        lam = 1.0
        
        if use_augment:
            use_cutmix = np.random.rand() < 0.5
            
            if use_cutmix and cutmix_alpha > 0:
                # CutMix
                lam = np.random.beta(cutmix_alpha, cutmix_alpha)
                rand_index = torch.randperm(X.size(0)).to(device)
                mixed_labels = (y, y[rand_index], lam)
                
                # 生成随机裁剪区域
                W, H = X.size(2), X.size(3)
                cut_rat = np.sqrt(1.0 - lam)
                cut_w = int(W * cut_rat)
                cut_h = int(H * cut_rat)
                cx = np.random.randint(W)
                cy = np.random.randint(H)
                bbx1 = np.clip(cx - cut_w // 2, 0, W)
                bby1 = np.clip(cy - cut_h // 2, 0, H)
                bbx2 = np.clip(cx + cut_w // 2, 0, W)
                bby2 = np.clip(cy + cut_h // 2, 0, H)
                
                X[:, :, bbx1:bbx2, bby1:bby2] = X[rand_index, :, bbx1:bbx2, bby1:bby2]
                lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
                mixed_labels = (y, y[rand_index], lam)
                
            elif mixup_alpha > 0:
                # Mixup
                lam = np.random.beta(mixup_alpha, mixup_alpha)
                rand_index = torch.randperm(X.size(0)).to(device)
                mixed_labels = (y, y[rand_index], lam)
                X = lam * X + (1 - lam) * X[rand_index]
        
        # 前向传播
        optimiser.zero_grad()
        final_logits, outputs = model(X)
        
        # 计算损失
        if mixed_labels is not None:
            target_a, target_b, lam = mixed_labels
            # 对混合标签计算加权损失
            loss1, loss_dict1 = criterion(outputs, target_a)
            loss2, loss_dict2 = criterion(outputs, target_b)
            loss = lam * loss1 + (1 - lam) * loss2
            loss_dict = {k: lam * loss_dict1[k] + (1 - lam) * loss_dict2[k] 
                        for k in loss_dict1.keys()}
        else:
            loss, loss_dict = criterion(outputs, y)
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimiser.step()
        
        # 更新 EMA
        if ema is not None:
            ema.update(model)
        
        # 统计
        with torch.no_grad():
            pred = final_logits.argmax(dim=1)
            if mixed_labels is not None:
                # 混合标签时使用主标签计算准确率
                acc = acc_fn(pred, mixed_labels[0])
            else:
                acc = acc_fn(pred, y)
        
        total_loss += loss.item()
        total_acc += acc
        num_batches += 1
        
        # 累加各项损失
        for k, v in loss_dict.items():
            total_loss_dict[k] = total_loss_dict.get(k, 0.0) + v
    
    # 计算平均值
    avg_loss = total_loss / num_batches
    avg_acc = total_acc / num_batches
    avg_loss_dict = {k: v / num_batches for k, v in total_loss_dict.items()}
    
    return avg_loss, avg_acc, avg_loss_dict


def transfg_val_step(
    model: nn.Module,
    val_dataloader: DataLoader,
    criterion: TransFGLoss,
    acc_fn: Callable[[torch.Tensor, torch.Tensor], float],
    device: str = "cuda",
    use_tta: bool = False,
    tta_augmenter=None,
    use_ema: bool = False,
    ema=None
) -> tuple[float, float]:
    """
    TransFG 验证步骤
    
    Args:
        model: TransFG 模型
        val_dataloader: 验证数据加载器
        criterion: 损失函数
        acc_fn: 准确率计算函数
        device: 设备
        use_tta: 是否使用 TTA
        tta_augmenter: TTA 增强器
        use_ema: 是否使用 EMA
        ema: EMA 对象
        
    Returns:
        avg_loss: 平均损失
        avg_acc: 平均准确率
    """
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    num_batches = 0
    
    # 应用 EMA 权重
    if use_ema and ema is not None:
        ema.apply_shadow(model)
    
    ce_loss = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for X, y in tqdm(val_dataloader, desc="验证中"):
            X, y = X.to(device), y.to(device)
            
            if use_tta and tta_augmenter is not None:
                # TTA 模式
                logits = tta_augmenter(model, X)
            else:
                # 普通推理
                logits = model(X)
            
            # 计算损失和准确率
            loss = ce_loss(logits, y)
            pred = logits.argmax(dim=1)
            acc = acc_fn(pred, y)
            
            total_loss += loss.item()
            total_acc += acc
            num_batches += 1
    
    # 恢复原始权重
    if use_ema and ema is not None:
        ema.restore(model)
    
    avg_loss = total_loss / num_batches
    avg_acc = total_acc / num_batches
    
    return avg_loss, avg_acc


# ==================== 原有的损失函数 ====================

def info_nce_loss(global_feat, local1_feat, local2_feat, temperature=0.1):
    """
    InfoNCE对比学习损失函数
    
    该损失函数用于拉近同一样本的全局特征和局部特征，同时推远不同样本的特征。
    目的是让模型学习到更具判别性的特征表示。
    
    参数:
        global_feat: 全局特征，形状为 [batch_size, feature_dim]
        local1_feat: 第一个局部特征，形状为 [batch_size, feature_dim]
        local2_feat: 第二个局部特征，形状为 [batch_size, feature_dim]
        temperature: 温度参数，用于缩放相似度，默认0.1
    
    返回:
        loss: InfoNCE损失值
    """
    batch_size = global_feat.size(0)
    
    # 将全局特征和两个局部特征拼接在一起，形状变为 [3*batch_size, feature_dim]
    feats = torch.cat([global_feat, local1_feat, local2_feat], dim=0)
    
    # L2归一化，使特征在单位超球面上
    feats = F.normalize(feats, dim=1)
    
    # 计算所有特征之间的相似度矩阵，并除以温度参数进行缩放
    # 形状: [3*batch_size, 3*batch_size]
    sim = torch.matmul(feats, feats.T) / temperature
    
    # 创建mask，用于排除对角线（自身与自身的相似度）
    logits_mask = torch.ones_like(sim, dtype=torch.bool)
    logits_mask.fill_diagonal_(False)  # 对角线设为False
    
    # 为每个样本创建标签，同一样本的全局和局部特征标签相同
    labels = torch.arange(batch_size, device=feats.device)
    labels = labels.repeat(3)  # 重复3次，对应全局、局部1、局部2
    labels = labels.view(-1, 1)
    
    # 创建正样本mask：标签相同且不是自身的样本对
    pos_mask = torch.eq(labels, labels.T) & logits_mask
    
    # 计算指数相似度，排除对角线
    exp_sim = torch.exp(sim) * logits_mask
    
    # 计算log概率：log(exp(sim_i,j) / sum(exp(sim_i,k)))
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
    
    # 统计每个样本的正样本数量
    pos_count = pos_mask.sum(dim=1)
    
    # 计算对比损失：对正样本对的负log概率求平均
    loss = -(log_prob * pos_mask).sum(dim=1) / (pos_count + 1e-8)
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
    lambda_g: float = 0.3,
    lambda_l1: float = 0.8,
    lambda_l2: float = 0.8,
    lambda_fcl: float = 0.1,
    lambda_cp: float = 0.0,
    lambda_sa: float = 0.01,
    lambda_info_nce: float = 0.05
) -> tuple[float, float]:
    """
    训练步骤，Mixup + CutMix 组合 + 多任务损失 + FCL + CP + SA
    
    Args:
        lambda_g: 全局分支的辅助损失权重 (反偷懒: 0.5 -> 0.3)
        lambda_l1: 局部分支1的辅助损失权重 (增强: 0.3 -> 0.8)
        lambda_l2: 局部分支2的辅助损失权重 (增强: 0.2 -> 0.8)
        lambda_fcl: 特征一致性损失权重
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
                
                # 特征一致性损失 (FCL - Feature Consistency Loss)
                # 使用MSE损失促进两个局部分支学习一致的特征表示
                loss_fcl = F.mse_loss(local1_feat, local2_feat)
                
                # InfoNCE对比学习损失：拉近同一样本的全局和局部特征
                loss_contrast = info_nce_loss(global_feat, local1_feat, local2_feat)
                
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
                # - lambda_fcl * loss_fcl: 特征一致性损失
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
                
                # FCL + CP
                loss_fcl = F.mse_loss(local1_feat, local2_feat)
                loss_contrast = info_nce_loss(global_feat, local1_feat, local2_feat)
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
            
            # FCL: 特征一致性损失
            loss_fcl = F.mse_loss(local1_feat, local2_feat)
            loss_contrast = info_nce_loss(global_feat, local1_feat, local2_feat)
            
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
                    loss = loss_final + 0.3 * loss_g + 0.8 * loss_l1 + 0.8 * loss_l2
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
                    loss = loss_final + 0.3 * loss_g + 0.8 * loss_l1 + 0.8 * loss_l2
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