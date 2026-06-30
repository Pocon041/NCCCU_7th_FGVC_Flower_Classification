# 花朵细粒度分类 - CR-CPL 方法

全国高校计算机能力挑战赛 —— 大数据赛道 —— 2025 —— 位 20/1042 

方法概览：本项目以 DINOv3 自监督视觉表征作为候选区域先验，先从显著性响应中产生高召回候选池，再用独立的 region classifier 和 rationale scorer 评估候选区域的类别证据与判别性。A5 主实验在此基础上加入 Part-level SupCon 和 Decision-guided Ranking，使最终选中的部件表征更稳定，区域排序更偏向能区分相似类别的局部。最终模型融合全局分支与部件分支完成花朵细粒度分类。

## 项目简介

本项目实现了基于 **CR-CPL (Contrastive Rationale-guided Complementary Part Learning)** 的花朵细粒度分类方法，A5 主实验在比赛数据集上达到 **97.85%** 测试准确率。

### 核心方法

- **DINOv3 Saliency Proposal**: 使用 DINOv3 attention rollout 产生候选区域池，将自监督显著性作为高召回 proposal 先验，而不是直接把 attention top-k 当作最终部件。
- **Discriminative Region Scoring**: 对每个候选区域提取 patch token，并用独立的 region classifier 预测区域级类别证据；MIL 损失约束 top-r 候选区域能够支持真实类别。
- **Rationale-guided Selection**: 使用 rationale scorer 学习每个候选区域的重要性，最终选择分数由 `attn_norm` 和 `rationale_norm` 融合得到，使训练和推理使用同一套区域选择规则。
- **Pairwise Ranking Supervision**: 使用 NTS-style ranking 将 rationale 排序对齐到候选区域的真实类概率，并使用 Decision-guided Ranking 进一步对齐到真实类与 hard negative 类之间的决策边界。
- **Part-level Supervised Contrastive Learning**: 对选中部件经过 cross-attention 汇聚后的 `part_out` 做监督对比学习，增强同类样本部件表征的一致性，并拉开不同类别的局部表征。
- **Global + Part Fusion**: A5 主实验关闭 BCNN 分支，保留全局分支与 CR-CPL 部件分支的轻量融合，便于单独验证区域选择、ranking loss 和 part-level contrastive learning 的贡献。

### 性能表现

| 配置 | 准确率 | 训练轮数 | 说明 |
|------|-----------|---------|------|
| ablation_a5_contrastive_learning | 97.85% | - | A5 主实验：Part SupCon + Decision Ranking |
| v9_crcpl_5090_noarc | 97.44% | 63 | 历史结果记录：SnapMix-lite no-ArcFace 配置 |
| v9_crcpl_5090 | ~97.2% | - | ArcFace 版本 |

## 环境要求

- Python >= 3.8
- PyTorch >= 2.0.0
- CUDA >= 11.0
- GPU: 推荐 RTX 5090 (24GB+)

## 安装

```bash
# 克隆仓库
git clone https://github.com/Pocon041/NCCCU_7th_FGVC_Flower_Classification.git
cd NCCCU_7th_FGVC_Flower_Classification/code

# 安装依赖
pip install -r requirements.txt
```

## 数据准备

训练数据需放置在 `~/autodl-tmp/` 目录（可修改 `config.py`）:

```
~/autodl-tmp/
├── train/              # 训练图像目录
├── train_labels.csv    # 训练标签文件
└── model/              # 模型保存目录
```

## 训练

### 基础训练 (ArcFace 版本)

```bash
python train.py --config configs/v9_crcpl_5090.py
```

### A5 主实验 (推荐)

```bash
python train.py --config configs/ablation_a5_contrastive_learning.py
```

### no-ArcFace 变体

```bash
python train.py --config configs/v9_crcpl_5090_noarc.py
```

### 关键配置说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `img_size` | 448 | 输入图像尺寸 |
| `batch_size` | 64 | 批次大小 |
| `epochs` | 70 | 训练轮数 |
| `num_parts` | 6 | CR-CPL 部件数量 |
| `crcpl_candidate_pool_M` | 32 | 候选池大小 |
| `lambda_region_mil` | 0.03 | 候选区域 MIL 分类损失权重 |
| `lambda_nts_rank` | 0.05 | NTS-style 区域排序损失权重 |
| `lambda_part_supcon` | 0.01 | Part-level SupCon 损失权重 |
| `lambda_decision_rank` | 0.02 | Decision-guided ranking 损失权重 |
| `use_crcpl_snapmix` | True | 启用 SnapMix-lite |

## 推理

```bash
python predict.py --ckpt ~/autodl-tmp/model/ablation_a5_part_scl_decision_rank_best.pth --test_img_dir ~/autodl-tmp/test
```

## 可视化分析

```bash
python visualize.py --ckpt ~/autodl-tmp/model/ablation_a5_part_scl_decision_rank_best.pth --output_dir ~/autodl-tmp/viz_a5_part_scl_decision_rank
```

输出内容:
- `00_predictions.csv`: 每样本预测结果
- `per_class_acc.png`: 每类准确率
- `branch_agreement.png`: 分支一致性
- `crcpl_selection_stats.png`: CR-CPL 选择统计
- `top_confusion.png`: 混淆矩阵
- `error_gallery/`: 错误样本图集
- `training_history.png`: 训练曲线

## 目录结构

```
code/
├── config.py              # 配置类定义
├── model.py               # 模型主入口
├── heads.py               # CR-CPL Head 实现
├── losses.py              # 损失函数
├── engine.py              # 训练引擎
├── data.py                # 数据加载
├── optim_utils.py         # 优化器工具
├── train.py               # 训练脚本
├── predict.py             # 推理脚本
├── visualize.py           # 可视化脚本
├── extractor.py           # 特征提取
├── classifiers.py         # 分类器组件
├── configs/               # 配置文件
│   ├── v9_crcpl_5090.py
│   ├── v9_crcpl_5090_noarc.py
│   └── ablation_a5_contrastive_learning.py
└── train_history/         # 训练日志
```

## 技术细节

### A5 CR-CPL 流程

1. **候选池生成**: DINOv3 attention rollout 先产生 M 个候选区域，作为 saliency proposal。
2. **区域证据建模**: region classifier 为每个候选区域输出 `cand_logits`，并通过 top-r MIL 训练候选区域的类别判别能力。
3. **Rationale 排序学习**: rationale scorer 输出 `rationale_score`，NTS Ranking 用 `cand_gt_prob` 作为排序教师，Decision Ranking 用真实类相对 hard negative 的 margin 作为更强的判别性教师。
4. **部件选择**: 使用 `score = α·attn_norm + (1-α)·rationale_norm` 从候选池中选择 K 个部件；A5 中 `α` 从 1.0 warmup 到 0.5，逐步从 attention 先验过渡到学习到的 rationale 分数。
5. **表征与分类**: 选中部件经过多层 token 聚合和 cross-attention 得到 `part_out`，并与 global branch 融合；训练损失为 CE + Branch CE + Region MIL + NTS Ranking + Part SupCon + Decision Ranking。

### SnapMix-lite

基于 CR-CPL 候选池的语义感知混合策略，使用候选区域的 rationale 语义质量作为混合权重，替代传统 CutMix 的面积比例。

### TransBCNet 架构

- **Global Branch**: 全局特征分类
- **Part Branch**: CR-CPL 部件特征分类
- **Dense BCNN**: 密集双线性池化
- **Part BCNN**: 部件级双线性池化

## 许可证

本项目采用 MIT 许可证。

## 联系方式

如有问题，请提交 Issue 或联系作者。
