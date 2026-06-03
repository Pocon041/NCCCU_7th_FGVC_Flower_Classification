# 花朵细粒度分类 - CR-CPL 方法

全国高校计算机能力挑战赛 —— 大数据赛道 —— 2025 —— 位20th

省流：依据自监督模型（DINO）获得显著性区域，从显著性区域中筛选出判别性区域，结合整体特征参与最终分类。同时通过对比学习思想提升表征质量。Arcface并未涨点，这个任务里面没有SCL效果好。另外没法测试集所以最终效果只做参考（当时最终测试机的准确率是97.68%）。还有就是我没有进行数据清洗，除了有一个图像文件损坏以外，有些图像是远景而且分辨率不足。

## 项目简介

本项目实现了基于 **CR-CPL (Contrastive Rationale-guided Complementary Part Learning)** 的花朵细粒度分类方法，在比赛数据集上达到 **97.44%** 验证准确率。

### 核心方法

- **DINOv3 候选池**: 使用 DINOv3 attention map 生成初始候选区域
- **独立 Rationale Scorer**: 学习判别性区域重要性评分
- **独立 Region Classifier**: 区域级分类器 + MIL 聚合
- **NTS-style Ranking Loss**: 成对排序损失优化区域选择
- **Feature-level Peak Suppression**: 特征级峰值抑制挖掘互补部件
- **Prototype-based SupCon**: 原型监督对比损失拉开混淆类
- **TransBCNet 多分支融合**: Global + Part + Dense BCNN + Part BCNN

### 性能表现

| 配置 | 验证准确率 | 训练轮数 | 说明 |
|------|-----------|---------|------|
| v9_crcpl_5090_noarc | 97.44% | 63 | SnapMix-lite + Proto SupCon |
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

### Proto SupCon 版本 (推荐)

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
| `lambda_proto_supcon` | 0.05 | Proto SupCon 损失权重 |
| `use_crcpl_snapmix` | True | 启用 SnapMix-lite |

## 推理

```bash
python predict.py --ckpt ~/autodl-tmp/model/v9_crcpl_5090_noarc_best.pth --test_img_dir ~/autodl-tmp/test
```

## 可视化分析

```bash
python visualize.py --ckpt ~/autodl-tmp/model/v9_crcpl_5090_noarc_best.pth --output_dir ~/autodl-tmp/viz_v9_noarc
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
│   └── v9_crcpl_5090_noarc.py
└── train_history/         # 训练日志
```

## 技术细节

### CR-CPL 流程

1. **候选池生成**: DINOv3 attention rollout + NMS 生成 M 个候选区域
2. **Rationale 评分**: 独立 scorer 学习区域判别性
3. **区域分类**: 独立 classifier + MIL 聚合
4. **选择公式**: `score = α·attn_norm + (1-α)·rationale_norm`
5. **训练损失**: CE + Region MIL + NTS Ranking + Proto SupCon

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
