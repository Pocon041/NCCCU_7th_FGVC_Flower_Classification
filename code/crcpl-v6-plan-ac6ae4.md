# CR-CPL `code_v6` 实施计划（v2 终极版）

新建 `code_v6/` 从 `code_v5/` 复制起步，**一次性**实现 CR-CPL（Contrastive Rationale-guided Complementary Part Learning）全部 5 个组件：DINO 候选池 + 独立 rationale scorer + 独立 region classifier（含 MIL）+ NTS-style ranking + feature-level peak suppression + prototype-based confusion contrastive，所有组件 cfg flag 暴露便于事后 ablation；同时清理 v5 head/loss/cfg 冗余与历史老配置。

---

## 0. 关键设计决策（已与用户对齐）

| 决策 | 落地 |
| --- | --- |
| **训练/推理一致性** | `cand_gt_prob` **只作为 NTS ranking 的监督目标**，**不进入 select_score**；推理走 `α·attn_norm + (1-α)·rationale_norm` |
| **rationale scorer 独立** | 新增低容量 `LayerNorm + Linear(768, 1)` 模块，label-free |
| **region classifier 独立** | 新增 `Linear(768, bottleneck) + Linear(bottleneck, C)`，**不复用 ArcFace head**（避免 margin 污染 cand_gt_prob） |
| **region classifier 训练** | 加 `L_region_mil`：M 候选取 top-r=4 支持 GT 的 logits 平均后做 CE |
| **NTS ranking** | `L_rank = pairwise hinge(rationale_score, cand_gt_prob.detach(), m=0.05)`，仅非 mixed batch 计 |
| **alpha warmup 语义** | α=attention 权重；`alpha_start=1.0`（纯 attention） → `alpha_end=0.5`（前 5 ep 线性） |
| **prototype supcon 保守起步** | `lambda=0.03`，warmup 5 ep；hard top-K mining 而非 batch-internal |
| **feature peak suppression 阈值** | 默认 `τ=0.80, suppress=0.5`；阈值扫 `{0.75, 0.80, 0.85}` |
| **Phase 2 空间 NMS 退化** | `nms_exclusion_radius` 从默认 2 → 1，让 feature suppression 主导 |
| **backbone 冻结策略** | 终极版 `unfreeze_last_n=4`，`backbone_lr=3e-6`，`head_lr=1.5e-4`；可单独跑 smoke 配置 `unfreeze_last_n=0` |
| **GLR Local Expert** | 终极版保留；提供单独 `crcpl_no_local.py` 配置便于 ablation |
| **Grad-CAM rationale (Phase 4)** | **仅预留 cfg 字段**，模块不实例化 |
| **code_v5 删除范围** | 删 v5 head（slot routing）+ 配套 loss/cfg + 老配置 v5/v6/v62/v63/v7 系列；保留 v74、v8 作基线对照 |
| **head 集成方式** | **改造式**：把 `AttnPartSelectionHead` 改名 + 重写为 `CRCPLHead`，删 NMS/MMR-only 路径；code_v6 只留 1 个 head 1 条主线 |
| **旧 ckpt 兼容** | **放弃**（用户已确认）；ckpt 字段名不再保留 v74/v8 命名约束 |

---

## 1. 故事性（论文 framing）

> DINOv3 attention 是 **类无关 saliency**，对 fine-grained 有噪声。CR-CPL 把 attention 当 **候选先验**，引入 **独立 rationale scorer**，并由分类反馈训练它的排序（NTS-style）；feature-level peak suppression 替代空间 NMS 挖掘互补部件；prototype-based confusion contrastive 拉开混淆类。**训练与推理使用同一公式选点**，闭环。

诚实评估：每项都是组合既有方法（DINO + NTS + Peak Suppression + Prototype SupCon），**不是 novel mechanism**；卖点在 framing 和系统 ablation 表。

---

## 2. 目录结构

```text
code_v6/
  classifiers.py            # +PrototypeBank；保留 SubCenterArcFace/BilinearPooling/CrossAttentionBlock
  config.py                 # 删 v5 字段；加 CR-CPL 字段
  data.py                   # 复用
  engine.py                 # +alpha 推进 +prototype 更新
  extractor.py              # +select_candidate_pool
  heads.py                  # 删 v5/MMR/Gumbel 路径；AttnPartSelectionHead 改名重写为 CRCPLHead
  losses.py                 # 删 slot_orth/slot_usage；加 region_mil_ce / nts_pairwise_ranking / prototype_confusion_supcon
  model.py                  # 删 v5/use_attn_part_selection 分支；only CRCPLHead；+set_current_alpha
  optim_utils.py            # 复用
  predict.py / visualize.py # head 检测加 CR-CPL key
  train.py                  # 透传新 cfg；alpha schedule
  requirements.txt          # 复用
  configs/
    v9_crcpl_full.py                 # CR-CPL 终极版（主目标）
    v9_crcpl_full_no_local.py        # 关 GLR ablation
    v9_crcpl_smoke.py                # backbone 冻结 + 短 epoch sanity
```

历史老配置（v5/v6/v62/v63/v7/v71/v73/v74/v75/v8/v5_dsca_*/v5_sens_*）**整体删除**。

---

## 3. 核心数据流（终极版）

```text
patch_list[-1] (B, N, 768)
       │
       │  attention rollout → cls_to_patches (B, N)
       ▼
select_candidate_pool(M=32, exclusion_radius=1) → cand_idx (B, M)
       │
       │  gather
       ▼
cand_tokens (B, M, 768)
   ├──► rationale_scorer  → rationale_score (B, M)             [label-free]
   ├──► region_proj → region_classifier → cand_logits (B, M, C)
   │                                       │
   │                                       └─ softmax & gather GT → cand_gt_prob (B, M)  [仅训练]
   │
   ▼
select_score = α·attn_norm + (1-α)·rationale_norm           # 训/推一致
       │
       │  iterative selection with:
       │     spatial exclusion (radius=1)
       │     feature peak suppression (sim > 0.80 → ×0.5)
       ▼
topk_idx (B, K=num_parts)  ←  原图 patch idx
       │
       │  邻域 pooling（保留 v5 part_pool / dynamic_region_pool / region_tokens）
       ▼
parts_768 / part_region_tokens_768
       │
       │  cross-attention + gated fusion + TransBCNet 五路融合
       │  (global / part / dense_bcnn / part_bcnn / local) [复用 v5]
       ▼
fused logits  →  CE
fused feature  →  prototype_confusion_supcon  (lambda=0.03)
```

---

## 4. 模块实现要点

### 4.1 `extractor.py` 新增 `select_candidate_pool`
- 与 `diverse_topk_selection` 同接口，但 K=M（32~48），`exclusion_radius=1` 弱空间约束。
- 防御：候选耗尽时回退到 available 全集。

### 4.2 `heads.py` 改造式重写：`AttnPartSelectionHead` → `CRCPLHead`
- **类改名 + 重写 forward**，不再保留 use_attn_part_selection / use_mmr / mmr_* / set_tau / dynamic_region_pool 等 v6 老路径。
- 新建子模块：
  - `self.rationale_scorer = LayerNorm + Linear(embed_dim, 1)`
  - `self.region_proj = LayerNorm + Linear(embed_dim, bottleneck_dim) + GELU`
  - `self.region_classifier = Linear(bottleneck_dim, num_classes)`（**不用 ArcFace**，避免 margin 污染 cand_gt_prob）
- 保留：`cls_proj / parts_proj / cross_blocks / up_proj / gate_proj / classifier(SubCenterArcFace) / TransBCNet 五路 / part_aux_classifier / local_expert_*`。
- forward 增加 `current_alpha` 参数（由 model 透传），默认 `self.crcpl_select_alpha_end`。
- 新增 helper（heads.py 顶层）：
  ```python
  def crcpl_select_parts(
      select_score, cand_tokens, cand_positions, K, grid_size,
      use_feat_peak, sim_threshold, suppress_factor, exclusion_radius,
  ) -> (B, K) idx_in_cand
  ```
- aux 增加 `cand_idx / rationale_score / cand_gt_prob / cand_logits` 供 loss 使用。
- **删除** `SemanticRoutingCrossAttention` / `straight_through_gumbel_softmax` / `diverse_topk_selection_mmr`（CR-CPL 不需要 MMR，candidate pool + rationale 替代）。

### 4.3 `classifiers.py` 新增 `PrototypeBank`
- `register_buffer('proto', zeros(C, D))`、`register_buffer('initialized', zeros(C, bool))`。
- `@torch.no_grad() update(features, labels)` 按 class 算 batch mean，做 EMA。
- `get_proto(normalize=True)` 返回 L2-normed prototype。

### 4.4 `losses.py` 新增三个 loss
- `region_mil_ce_loss(cand_logits, labels, criterion, top_r=4)`：取 GT-score top-r 候选 logits 平均后做 CE。
- `nts_pairwise_ranking_loss(rationale_score, cand_gt_prob_detached, margin=0.05)`：pairwise hinge。
- `prototype_confusion_supcon_loss(features, labels, bank, temperature=0.1, hard_topk=10, easy_weight=0.1)`：top-K hard negative weighting，正样本是同类 prototype。
- 删除 `slot_orthogonality_loss`、`slot_usage_balance_loss`、`straight_through_gumbel_softmax`（v5 only）。

### 4.5 `model.py` 改动
- 删除 `if use_attn_part_selection: ... else: SemanticRoutingCrossAttention(...)` 整段；只剩 CRCPLHead 一条路径。
- `FlowerSRAModel.__init__` 透传 CR-CPL 字段；删除 use_mmr / mmr_* / set_tau / use_attn_part_selection 等老参数。
- 加 `set_current_alpha(value: float)` 方法，写入 buffer，head forward 时读取。

### 4.6 `engine.py` 改动
- 训练循环：每 step 后用 fused feature（**主 model，不是 EMA**）+ labels 调 `prototype_bank.update()`。
- 在 `fit` 里按 epoch 线性推 alpha：`α(e) = alpha_start + (alpha_end - alpha_start) · min(e / warmup, 1)`，调用 `model.set_current_alpha`。
- proto warmup：`epoch < proto_warmup_epochs` 时 `lambda_proto_supcon=0`。
- 透传 `lambda_region_mil / lambda_nts_rank / lambda_proto_supcon`。

### 4.7 `config.py` 改动
- 删除：`lambda_orth / lambda_usage / tau_start / tau_end / hard_after_ratio / num_slots / use_attn_part_selection / use_mmr / mmr_dist_weight / mmr_min_quantile / dynamic_region_pool / dynamic_region_*`。
- `num_slots` 全局改名为 `num_parts`。
- 新增 CR-CPL 字段（默认值是终极版用的，不是 off）：
  ```python
  use_crcpl: bool = False
  crcpl_candidate_pool_M: int = 32
  crcpl_candidate_exclusion_radius: int = 1
  crcpl_select_alpha_start: float = 1.0
  crcpl_select_alpha_end: float = 0.5
  crcpl_alpha_warmup_epochs: int = 5
  region_classifier_dim: int = 384      # 与 bottleneck_dim 同
  region_mil_top_r: int = 4
  lambda_region_mil: float = 0.03
  lambda_nts_rank: float = 0.05
  nts_rank_margin: float = 0.05
  use_feature_peak_suppression: bool = False
  feat_peak_sim_threshold: float = 0.80
  feat_peak_suppress_factor: float = 0.5
  use_prototype_supcon: bool = False
  proto_momentum: float = 0.99
  proto_temperature: float = 0.1
  proto_hard_topk: int = 10
  proto_easy_weight: float = 0.1
  lambda_proto_supcon: float = 0.03
  proto_warmup_epochs: int = 5
  use_gradcam_rationale: bool = False   # 仅占位，不实例化
  lambda_gradcam_rationale: float = 0.0
  ```

### 4.8 `visualize.py` 改动
- `_detect_head_type_from_ckpt` 检测 `head.rationale_scorer / head.region_classifier / head.region_proj` key → 自动开 `use_crcpl`。
- argparse + `_apply_ckpt_cfg_to_args` 加上述 CR-CPL 字段。

---

## 5. 终极配置 `configs/v9_crcpl_full.py`

```python
# 在 v74 + v8 GLR 基础上叠 CR-CPL
img_size=448, batch_size=32, num_workers=8
num_parts=6, bottleneck_dim=384, num_heads=6, num_cross_layers=3
layer_indices=(5, 8, 11)

# ArcFace 保留（与 v74/v8 一致）
use_arcface=True, arcface_k=1, arcface_m=0.4, arcface_s=30.0

# Backbone unfreeze
unfreeze_last_n=4
backbone_lr=3e-6
head_lr=1.5e-4
llrd_decay=0.75
epochs=70, warmup_epochs=5

# 现有 v74 复用
use_attn_part_selection=True
use_transbcnet=True, use_dense_bcnn=True, use_part_bcnn=True
part_pool_alpha=0.6, part_pool_radius=1, part_pool_mode='attn'
part_bcnn_use_region_tokens=True, part_bcnn_region_radius=1

# v8 GLR 复用
use_local_expert=True
num_local_recrops=2, local_recrop_size_px=224, local_recrop_scale=0.35
fusion_w_local=0.10

# CR-CPL 全开
use_crcpl=True
crcpl_candidate_pool_M=32
crcpl_candidate_exclusion_radius=1
crcpl_select_alpha_start=1.0
crcpl_select_alpha_end=0.5
crcpl_alpha_warmup_epochs=5
nms_exclusion_radius=1                          # 让 feature suppression 主导
region_mil_top_r=4
lambda_region_mil=0.03
lambda_nts_rank=0.05
nts_rank_margin=0.05
use_feature_peak_suppression=True
feat_peak_sim_threshold=0.80
feat_peak_suppress_factor=0.5
use_prototype_supcon=True
lambda_proto_supcon=0.03
proto_warmup_epochs=5
```

`v9_crcpl_smoke.py`：`unfreeze_last_n=0, epochs=3, augment_prob=0.0`，仅验证 forward/backward + loss 下降。

`v9_crcpl_full_no_local.py`：`use_local_expert=False, fusion_w_local=0`，验证 GLR 是否有正贡献。

---

## 6. 必做验证测试

| 测试 | 方法 | 通过标准 |
| --- | --- | --- |
| **Train/Inference consistency** | 同一 batch 设 model.train() 和 model.eval()，比较 select_score 公式是否一致（labels=None 时仍能算出） | select_score 在两种模式下都不依赖 labels |
| **Candidate classifier reliability** | 记录 `cand_gt_prob` top-r MIL acc / cand_idx 与最终 topk_idx 的重叠率 | 训练后期 MIL acc > 50%，重叠率 > 70% |
| **Prototype warmup 不爆 NaN** | 前 5 epoch lambda=0；第 6 ep 起记录 proto_supcon loss | 接入后单 step loss 不超过 5.0 |
| **Feature peak suppression 不导致选区耗尽** | 跑 100 step，统计 fall-back 触发次数 | < 5% |
| **py_compile + 4 个 unit** | candidate_pool / nts_rank / region_mil / prototype_supcon | 通过 |

---

## 7. 风险与回退

| 风险 | 回退 |
| --- | --- |
| region_classifier 早期噪声 → cand_gt_prob 不可靠 | alpha_warmup 5 ep + region_mil_top_r=4 平均稳定 |
| 训练前期 NTS rank loss 主导梯度 | `lambda_nts_rank=0.05` 起步；如果观察到 unstable，可线性 warmup |
| feature peak suppression 过度压制相似 part（花蕊 vs 花瓣边缘） | 阈值 0.80 起步；扫 0.75/0.80/0.85；可视化 part 覆盖 |
| prototype 与 EMA 双重 → 更新慢 | 用主 model 特征更新，不用 EMA model |
| GLR + CR-CPL 同开显存爆 | `batch_size=32`（比 v74 的 48 降）；必要时关 GLR |
| backbone unfreeze 后 lr 不匹配 | LLRD 0.75 + backbone_lr 3e-6，比 v74 的 6e-6 更保守 |

---

## 8. 删除清单（code_v6 中的）

### 删除的代码
- `heads.py::SemanticRoutingCrossAttention`、`straight_through_gumbel_softmax`、`gumbel_*`、`diverse_topk_selection_mmr`
- `heads.py::AttnPartSelectionHead` **改名重写为 CRCPLHead**（不是删除，是改造）
- `losses.py::slot_orthogonality_loss`、`slot_usage_balance_loss`
- `model.py::if use_attn_part_selection: ... else: SemanticRoutingCrossAttention(...)` 整段
- `config.py`：v5 字段 + v6 老字段（use_attn_part_selection / use_mmr / mmr_* / dynamic_region_*）
- `extractor.py::diverse_topk_selection_mmr`（用法被删除后移除）

### 删除的配置文件
- `configs/v5_*.py`、`v62_*.py`、`v63_*.py`、`v7_transbcnet.py`、`v71_*.py`、`v73_*.py`、`v74_*.py`、`v75_*.py`、`v8_*.py`、`default.py`
- 即除 CR-CPL 自己的配置外**全删**

### 不删除的（用户可能用到）
- `0.md`（v5 的实验笔记）—— **保留，跟随用户随时查阅**
- `experiments/`（v5 实验数据）—— **保留**
- 所有 `__pycache__/` —— PowerShell 复制时不带

---

## 9. 实施顺序（实操）

1. **PowerShell 复制 code_v5 → code_v6**，剥掉 `__pycache__`。
2. **删除** v5 head/loss/cfg + 老配置。
3. **新增** `select_candidate_pool` / `PrototypeBank` / 三个 loss。
4. **改 heads.py**：`AttnPartSelectionHead` 加 CR-CPL 路径。
5. **改 model.py / engine.py / train.py / config.py**：透传与调度。
6. **改 visualize.py**：检测 CR-CPL ckpt key。
7. **写 `v9_crcpl_full.py / smoke / no_local`**。
8. **py_compile + 4 个 unit + consistency test**。
9. **报告**：改动清单 + 验证结果 + 单条训练命令。
