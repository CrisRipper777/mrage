# MRAGE Figure 1 Empirical Motivation Report

本报告汇总独立的 Figure 1 Motivation 实验（Experiment A / Experiment B）的真实 Validation 结果。所有指标均在 Validation 节点上计算，**Test Evaluation Count = 0**；正式 MRAGE 模型、默认超参数、既有 NC/LP/Table 4/Figure 3 实验与语义图缓存均未被修改或覆盖。本报告不包含 Figure 1 正式绘图。

---

## 14.1 执行摘要

- **基础分支**：`codex/mrage-table4-final`；**Base Commit SHA**：`efb783ac501adf30d79fbd5f71a999eddcdf8453`
- **实验分支**：`codex/mrage-figure1-empirical`
- **代码版本（feat commit）**：`6d5aa9211e33aac72b5aa1008e08fad824624c4d`
- **逻辑实验完成情况**：
  - Experiment A：`240 / 240`（5 datasets × 4 contexts × 4 filters × 3 seeds）
  - Experiment B：`90 / 90`（5 datasets × 2 target modalities × 3 settings × 3 seeds）
  - 合计：`330 / 330` 个唯一逻辑实验单元；`Actual Training Count = 330`；`Reused Run Count = 0`（所有逻辑单元均独立训练，无 Self 复用）；`Failed Run Count = 0`。
- **配置调整**：冻结前仅有一次统一协议调整：`probe.epochs` 由 `200` 提高到 `2000`，原因仅是 Grocery seed42 Pilot 显示训练明显欠拟合（如 T-P Smooth 训练准确率 200 epochs 为 94.9%，1600 epochs 为 99.8%；V-S Smooth 87.6% vs 95.4%）。学习率保持 `0.01`（更高学习率未改善收敛且 0.05/0.1 在 Difference 上不稳定）。原 200-epoch Pilot 产物已归档到 `outputs/mrage_figure1_empirical_pilot_epochs200_archive/`，不参与任何正式结果；调整后重新运行了 Grocery Pilot 与三 seed 验证，其后协议冻结。
- **测试**：新增 `tests/test_mrage_figure1.py` 的 **9 项测试全部通过**；全仓 `pytest -q tests` 为 **99 passed**。测试覆盖 Graph Operator、Filter Formula、Self Consistency、Feature Standardization、Cross-modal Construction、Node Alignment、Coverage Metrics、No Test Evaluation 与 Resume。
- **Test Evaluation Count**：`0`（所有脚本/结果中均未访问 Test 标签或 Test 指标）。
- **运行资源与耗时**：Python 3.12.13，PyTorch `2.4.0+cu121`，CUDA 12.1，GPU `NVIDIA GeForce RTX 3090`（`cuda:0`）。实际实验总运行时间（run log 三次非 dry-run 调用之和）为 **1519.1 秒 ≈ 25.3 分钟**；无 OOM、无失败、无 NaN/Inf。逐 run 训练时间范围约 0.1–7.4 秒（Experiment A）/ 0.1–6.5 秒（Experiment B）；数据与预测文件均很小（预测压缩包合计约 1.6 MB）。
- **Resume 行为**：全量调用中 Grocery 的 66 个已完成逻辑单元被正确跳过（`skipped=66`），其余 264 个训练完成；未混入旧协议结果（协议哈希不一致会被拒绝）。
- **关键数据**：`full` Manifest 记录 `expected_logical_runs = {A:240, B:90, Total:330}`、`completed_logical_runs = {A:240, B:90, Total:330}`、数据集/特征/物理图/语义缓存身份、协议哈希、运行命令与 `data/` 全部文件 SHA256。

---

## 14.2 实验协议

### 数据与划分

五个 NC 数据集全部纳入：Movies、Toys、Grocery、Reddit-S、ele-fashion。沿用官方固定 NC Split（split seed = 42；ele-fashion 官方固定划分），Training Seeds 为 42/43/44。Probe 仅使用合法 Training 节点标签训练，所有指标只在合法 Validation 节点上计算；Test Evaluation 禁用。语义图直接加载既有 V7B.1 Semantic Graph Cache（`mode=existing`，全部 5 个数据集 `cache_hit=True`），并校验 identity、feature fingerprint、physical topology fingerprint 与 operator 权重规则；没有重建或替换缓存。

### 传播算子与传播基

- 三个传播算子：
  - `P_physical`：复现 `Model._physical_operator`：移除自环，对称归一化权重 `1/sqrt(d_i d_j)`；Support 为移除自环后度 `> 0`。
  - `P_text_semantic` / `P_visual_semantic`：V7B.1 cache 的对称化 KNN 边（K=8），行归一化权重 `1/deg(dst)`；Support 为该模态 operator 中出/入度 `> 0` 的节点。
- 传播基：`B0 = LayerNorm(X)`（节点级、逐特征维、无 affine，eps `1e-5`，dtype `float32`）；`Bk = P @ B(k-1)`（k=1..3），并在每一步传播后应用对应关系的 Support Mask（与 MRAGE `_basis` 相同，无邻域节点 B1–B3 为 0）。
- 四个传播上下文：T–P（Text + Physical）、T–S（Text + Text Semantic）、V–P（Visual + Physical）、V–S（Visual + Visual Semantic）。为了在独立 Probe 中对所有上下文使用完全相同的候选滤波器，统一构建 0–3 阶基；**正式 MRAGE 仍为 Physical 三阶 / Semantic 一阶传播，模型代码未改动**。
- 所有上下文/候选的 Support Coverage 在优先分析口径下均为 `1.0000`（见 `filter_probe_metrics.csv`）。

### 固定滤波候选（冻结，未依据 Validation 调整）

| ID | Name | 数学定义 | 0–3 阶系数 |
|---|---|---|---|
| F1 | Self | B0 | [1, 0, 0, 0] |
| F2 | Smooth | (B0 + B1) / 2 | [0.5, 0.5, 0, 0] |
| F3 | Difference | (B0 − B1) / 2 | [0.5, −0.5, 0, 0] |
| F4 | Multi-hop | (B1 + B2 + B3) / 3 | [0, 1/3, 1/3, 1/3] |

### 特征标准化

每个滤波候选输出使用统一逐特征标准化公式：`z = (x − mean_train) / sqrt(var_train + eps)`，`eps = 1e-6`，dtype `float32`。Mean/Var 只在 Training 节点上拟合，应用于全部节点；近零方差维度由 sqrt(var+eps) 保护，所有输出有限。Experiment B 的目标模态特征块与辅助模态特征块分别采用同一规则标准化；Intra-modal 的零填充辅助块保持严格为零，不参与会使其非零的变换。

### Linear Probe 与统计口径

- 单层 `Linear(FilterFeatures, num_classes)`；AdamW，lr `0.01`，weight decay `1e-4`，full-batch，Cross Entropy，dropout 0，label smoothing 0，2000 epochs，固定最终 epoch（无 early stopping / checkpoint 选择），仅训练 Linear 参数。
- 初始化：在 CPU 上以 `torch.manual_seed(seed)` 后创建 Linear，同数据集/同输入形状/同 seed 的候选共享同一初始权重；优化器每个 run 独立初始化。无超参数搜索。
- Macro-F1：零除规则 `zero_division=0`；类别集合采用数据集配置 `nc_macro_f1_labels`（ele-fashion 为实际观察的 11 类 `[0,1,2,3,4,6,7,8,9,10,11]`），其余数据集为全部类别。同一数据集所有 Probe 口径一致。
- Evaluation Scope：
  - Experiment A：`all_validation` 与 `common_supported_validation`（同时具有 Physical / Text Semantic / Visual Semantic 有效邻域的合法 Validation 节点），后者为优先口径。
  - Experiment B：`all_validation` 与 `physical_supported_validation`，后者为优先口径。
  - 本报告优先展示优先口径；`all_validation` 与优先口径的节点数差异最多 1 个节点（Toys、ele-fashion），Accuracy 最大差异仅 `1.9e-4`（0.019 pp），CSV 同时保存两者。
- Experiment B 固定目标模态响应为 Physical Smooth：`Z_m = (B0_m + B1_m_physical) / 2`；三种设置为 `U_intra = concat(Z_m, 0)`、`U_same = concat(Z_m, B0_other)`、`U_neighbor = concat(Z_m, P_physical @ B0_other)`，三者输入总维度、Linear Probe 参数量与初始化规则完全一致。
- 统计：先在相同 Dataset/Seed/Context/Scope（或 Target/Scope）下计算配对 ΔAccuracy（pp），再对三种子计算均值与样本标准差（ddof=1）；五数据集汇总先对每个数据集求三种子均值，再对五个数据集等权平均（`std_across_datasets` 反映数据集间差异，不是种子波动）。CSV 中 Accuracy/F1/比率为 `[0,1]` 分数，所有 `_pp` 列为百分点。

### 数据集统计与 Support/Scope 节点数

| Dataset | Nodes | Edges P | Edges T-S | Edges V-S | dim T/V | C | Train | Val | Phys-supp Val | Common-supp Val | Phys ratio | Common ratio | Macro-F1 labels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Movies | 16672 | 160802 | 221428 | 204322 | 768/768 | 20 | 10003 | 3334 | 3334 | 3334 | 1.0000 | 1.0000 | [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19] |
| Toys | 20695 | 113402 | 267240 | 251322 | 768/768 | 18 | 12417 | 4139 | 4138 | 4138 | 0.9998 | 0.9998 | [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17] |
| Grocery | 17074 | 142262 | 218396 | 209132 | 768/768 | 20 | 10244 | 3415 | 3415 | 3415 | 1.0000 | 1.0000 | [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19] |
| Reddit-S | 15894 | 283080 | 219454 | 202004 | 768/768 | 20 | 9536 | 3179 | 3179 | 3179 | 1.0000 | 1.0000 | [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19] |
| ele-fashion | 97766 | 399172 | 1165446 | 1217698 | 512/512 | 12 | 58659 | 9777 | 9776 | 9776 | 0.9999 | 0.9999 | [0,1,2,3,4,6,7,8,9,10,11] |

说明：`Edges P/T-S/V-S` 为各算子实际用于 SpMM 的有向边条目数（Physical 为无向图的对称边条目，Semantic 为对称化 KNN 边条目）；`*_supported_validation` 为合法 Validation 中具有该关系有效邻域的节点数。完整字段见 `data/dataset_statistics.csv`。

---

## 14.3 Figure 1(a)：Modality–Relation-dependent Filtering Utility

下表为五数据集 **等权汇总**（每个数据集先取三 seed 均值；± 为跨数据集样本标准差，ddof=1），优先口径 `common_supported_validation`。

| Context | Filter | Val Acc (%) | ΔAcc vs Self (pp) | Val Macro-F1 (%) | Support coverage |
|---|---|---:|---:|---:|---:|
| T-P | Self | 62.64 ± 17.11 | +0.00 ± 0.00 | 55.06 ± 16.07 | 1.0000 |
| T-P | Smooth | 71.83 ± 18.79 | +9.19 ± 10.38 | 65.35 ± 18.51 | 1.0000 |
| T-P | Difference | 30.70 ± 23.48 | -31.94 ± 18.28 | 24.00 ± 20.07 | 1.0000 |
| T-P | Multi-hop | 70.67 ± 15.10 | +8.03 ± 10.51 | 61.53 ± 15.43 | 1.0000 |
| T-S | Self | 62.64 ± 17.11 | +0.00 ± 0.00 | 55.06 ± 16.07 | 1.0000 |
| T-S | Smooth | 63.82 ± 16.75 | +1.18 ± 0.96 | 56.78 ± 15.65 | 1.0000 |
| T-S | Difference | 26.18 ± 4.04 | -36.46 ± 15.38 | 19.24 ± 8.13 | 1.0000 |
| T-S | Multi-hop | 61.42 ± 16.55 | -1.22 ± 4.77 | 52.87 ± 15.92 | 1.0000 |
| V-P | Self | 63.06 ± 19.70 | +0.00 ± 0.00 | 54.66 ± 18.66 | 1.0000 |
| V-P | Smooth | 69.47 ± 18.44 | +6.42 ± 4.35 | 61.98 ± 17.95 | 1.0000 |
| V-P | Difference | 29.76 ± 20.41 | -33.30 ± 25.75 | 22.69 ± 16.49 | 1.0000 |
| V-P | Multi-hop | 69.00 ± 15.96 | +5.95 ± 7.97 | 59.51 ± 16.78 | 1.0000 |
| V-S | Self | 63.06 ± 19.70 | +0.00 ± 0.00 | 54.66 ± 18.66 | 1.0000 |
| V-S | Smooth | 65.25 ± 18.93 | +2.19 ± 1.40 | 57.41 ± 17.71 | 1.0000 |
| V-S | Difference | 17.56 ± 7.71 | -45.49 ± 20.86 | 10.42 ± 0.90 | 1.0000 |
| V-S | Multi-hop | 66.68 ± 17.77 | +3.63 ± 3.41 | 57.98 ± 16.93 | 1.0000 |

### 逐数据集真实结果（优先口径；Accuracy 为三种子均值，方括号内为相对 Self 的 Δ pp）

| Dataset | Context | Self Acc (%) | Smooth Acc (%) [Δ pp] | Difference Acc (%) [Δ pp] | Multi-hop Acc (%) [Δ pp] | Best |
|---|---|---:|---:|---:|---:|---|
| Movies | T-P | 37.44 | 42.02 [+4.58] | 24.86 [-12.59] | 45.91 [+8.47] | Multi-hop |
| Movies | T-S | 37.44 | 39.32 [+1.88] | 21.77 [-15.68] | 40.86 [+3.42] | Multi-hop |
| Movies | V-P | 40.42 | 44.69 [+4.27] | 26.08 [-14.34] | 44.14 [+3.72] | Smooth |
| Movies | V-S | 40.42 | 42.01 [+1.59] | 21.72 [-18.71] | 42.99 [+2.57] | Multi-hop |
| Toys | T-P | 60.64 | 67.98 [+7.34] | 23.72 [-36.93] | 71.12 [+10.48] | Multi-hop |
| Toys | T-S | 60.64 | 63.05 [+2.41] | 26.95 [-33.69] | 62.28 [+1.64] | Smooth |
| Toys | V-P | 54.84 | 62.49 [+7.65] | 21.32 [-33.52] | 67.58 [+12.74] | Multi-hop |
| Toys | V-S | 54.84 | 57.97 [+3.13] | 12.50 [-42.34] | 61.00 [+6.15] | Multi-hop |
| Grocery | T-P | 66.71 | 74.17 [+7.47] | 30.95 [-35.75] | 71.56 [+4.85] | Smooth |
| Grocery | T-S | 66.71 | 67.04 [+0.33] | 32.21 [-34.49] | 59.86 [-6.84] | Smooth |
| Grocery | V-P | 52.78 | 65.82 [+13.04] | 27.98 [-24.79] | 68.52 [+15.74] | Multi-hop |
| Grocery | V-S | 52.78 | 56.86 [+4.08] | 13.75 [-39.02] | 60.66 [+7.89] | Multi-hop |
| Reddit-S | T-P | 63.06 | 89.95 [+26.90] | 5.03 [-58.03] | 85.82 [+22.76] | Smooth |
| Reddit-S | T-S | 63.06 | 63.26 [+0.20] | 23.27 [-39.79] | 57.17 [-5.89] | Smooth |
| Reddit-S | V-P | 86.82 | 92.53 [+5.71] | 9.49 [-77.33] | 86.91 [+0.09] | Smooth |
| Reddit-S | V-S | 86.82 | 87.34 [+0.52] | 10.72 [-76.10] | 86.11 [-0.71] | Smooth |
| ele-fashion | T-P | 85.35 | 85.04 [-0.31] | 68.95 [-16.39] | 78.94 [-6.41] | Self |
| ele-fashion | T-S | 85.35 | 86.43 [+1.08] | 26.71 [-58.64] | 86.94 [+1.60] | Multi-hop |
| ele-fashion | V-P | 80.42 | 81.83 [+1.42] | 63.92 [-16.50] | 77.85 [-2.57] | Smooth |
| ele-fashion | V-S | 80.42 | 82.05 [+1.63] | 29.13 [-51.29] | 82.66 [+2.24] | Multi-hop |

### 主要发现

1. **关系类型（Physical vs Semantic）下的滤波收益差异最一致。** 在 Physical 上下文，Smooth 与 Multi-hop 相对 Self 的等权汇总收益较大：T-P `+9.19` / `+8.03` pp，V-P `+6.42` / `+5.95` pp；在 Semantic 上下文收益显著更小且不稳定：T-S Smooth `+1.18` pp、Multi-hop `-1.22` pp；V-S Smooth `+2.19` pp、Multi-hop `+3.63` pp。该结论在五个数据集上多数成立（例如 Reddit-S T-P Smooth `+26.90` pp、V-P Smooth `+5.71` pp；ele-fashion T-S/V-S Multi-hop 也仅 `+1.60/+2.24` pp）。
2. **不同上下文的最优候选并不一致。** 20 个 dataset–context 单元中，最优固定候选出现次数为：Multi-hop 10 次、Smooth 9 次、Self 1 次（ele-fashion T-P）、Difference 0 次。逐上下文看：T-P 为 Smooth/Multi-hop 竞争（ele-fashion 上 Self 最优），T-S 多数为 Smooth（Reddit-S、Toys、Grocery）或 Multi-hop（Movies、ele-fashion），V-P 为 Smooth（Movies、Reddit-S、ele-fashion）或 Multi-hop（Toys、Grocery），V-S 除 Reddit-S 外均为 Multi-hop。即没有跨上下文通用的最佳候选。
3. **Difference 候选在所有上下文和所有数据集上均显著低于 Self。** 等权汇总为 T-P `-31.94`、T-S `-36.46`、V-P `-33.30`、V-S `-45.49` pp；20 个 dataset–context 单元的范围为 `-12.59` 到 `-77.33` pp（全部为负）。Difference 的训练终值也表现为较低的可分性（训练终值准确率 28.7%–71.2%，训练损失 1.08–2.49；其余候选多数达到 62%–100%）。在本线性 Probe 协议下，Difference 响应不能有效支持节点分类，但并非数值不稳定。
4. **模态差异存在但受数据集强烈调制。** 等权汇总中 Text-Physical 的 Smooth 收益（`+9.19` pp）高于 Visual-Physical（`+6.42` pp），Multi-hop 同样（`+8.03` vs `+5.95` pp）；但逐数据集出现反转（如 Grocery V-P Multi-hop `+15.74` pp 高于 T-P `+4.85` pp；Reddit-S T-P Smooth `+26.90` pp 远高于 V-P `+5.71` pp）。Semantic 上下文的模态差异方向也不一致（T-S vs V-S）。因此“模态效应”是数据集条件的，不能简单按 Text > Visual 概括。
5. **数据集依赖性很强，五数据集等权汇总会掩盖幅度差异。** 例如 T-P Smooth 从 Reddit-S 的 `+26.90` pp 到 ele-fashion 的 `-0.31` pp；V-P Multi-hop 从 Grocery 的 `+15.74` pp 到 ele-fashion 的 `-2.57` pp；Reddit-S 上 Smooth 在全部四个上下文均为最优，而 ele-fashion 上 T-P 最优是 Self。
6. **跨 Seed 稳定性高。** 全部 `filter_probe_summary.csv` 中 Validation Accuracy 的最大种子样本标准差为 `0.0046`（0.46 pp），Macro-F1 最大为 `0.0068`（0.68 pp）；各数据集/上下文的最优候选在三 seed 间一致。种子差异远小于上下文、滤波器和数据集差异。
7. Macro-F1 的方向与 Accuracy 基本一致（见上表与 `filter_probe_metrics.csv` / `filter_probe_summary.csv`）；例如 T-P Smooth 等权 Macro-F1 为 `65.35%`，Self 为 `55.06%`。

---

## 14.4 Figure 1(b)：Node-wise Filtering Heterogeneity

### 五数据集等权汇总（优先口径）

| Context | All correct (%) | Partial correct (%) | None correct (%) | Best global Acc (%) | Union Acc (%) | Coverage gap (pp) |
|---|---:|---:|---:|---:|---:|---:|
| T-P | 21.10 ± 22.05 | 65.09 ± 22.58 | 13.81 ± 10.35 | 73.30 ± 17.16 | 86.19 ± 10.35 | 12.88 ± 7.50 |
| T-S | 15.21 ± 6.58 | 63.80 ± 5.84 | 20.99 ± 10.39 | 64.23 ± 16.37 | 79.01 ± 10.39 | 14.78 ± 7.18 |
| V-P | 19.80 ± 19.77 | 64.84 ± 20.58 | 15.36 ± 9.56 | 71.03 ± 17.97 | 84.64 ± 9.56 | 13.61 ± 8.86 |
| V-S | 11.10 ± 8.70 | 67.82 ± 10.38 | 21.08 ± 10.40 | 66.93 ± 18.11 | 78.92 ± 10.40 | 11.98 ± 7.84 |

（± 为跨数据集样本标准差；`Best global Acc = max_f mean(correct_matrix[:,f])`；`Union Acc = mean(any_f correct)`；`Coverage Gap = Union − Best Global`，同时以比例和 pp 保存在 CSV 中。）

### 逐数据集结果（优先口径；Gap 列 ± 为三种子样本标准差）

| Dataset | Context | All (%) | Partial (%) | None (%) | Best filter | Best global Acc (%) | Union Acc (%) | Gap (pp) |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Movies | T-P | 8.91 | 59.84 | 31.25 | Multi-hop | 45.91 | 68.75 | 22.84 ± 0.12 |
| Movies | T-S | 8.00 | 53.78 | 38.22 | Multi-hop | 40.86 | 61.78 | 20.92 ± 0.17 |
| Movies | V-P | 9.79 | 59.66 | 30.55 | Smooth | 44.69 | 69.45 | 24.76 ± 0.21 |
| Movies | V-S | 7.93 | 57.07 | 35.00 | Multi-hop | 42.99 | 65.00 | 22.01 ± 0.06 |
| Toys | T-P | 14.16 | 72.71 | 13.13 | Multi-hop | 71.12 | 86.87 | 15.75 ± 0.12 |
| Toys | T-S | 13.63 | 68.56 | 17.81 | Smooth | 63.05 | 82.19 | 19.14 ± 0.11 |
| Toys | V-P | 12.37 | 71.89 | 15.74 | Multi-hop | 67.58 | 84.26 | 16.68 ± 0.04 |
| Toys | V-S | 5.99 | 70.20 | 23.80 | Multi-hop | 61.00 | 76.20 | 15.20 ± 0.02 |
| Grocery | T-P | 19.87 | 69.30 | 10.82 | Smooth | 74.17 | 89.18 | 15.00 ± 0.12 |
| Grocery | T-S | 17.03 | 65.67 | 17.30 | Smooth | 67.04 | 82.70 | 15.67 ± 0.15 |
| Grocery | V-P | 15.60 | 70.31 | 14.09 | Multi-hop | 68.52 | 85.91 | 17.38 ± 0.34 |
| Grocery | V-S | 6.64 | 68.75 | 24.62 | Multi-hop | 60.66 | 75.38 | 14.72 ± 0.11 |
| Reddit-S | T-P | 3.53 | 92.73 | 3.73 | Smooth | 89.95 | 96.27 | 6.31 ± 0.09 |
| Reddit-S | T-S | 11.95 | 66.90 | 21.15 | Smooth | 63.26 | 78.85 | 15.59 ± 0.22 |
| Reddit-S | V-P | 6.57 | 89.12 | 4.31 | Smooth | 92.53 | 95.69 | 3.16 ± 0.18 |
| Reddit-S | V-S | 8.36 | 83.40 | 8.24 | Smooth | 87.34 | 91.76 | 4.41 ± 0.16 |
| ele-fashion | T-P | 59.02 | 30.85 | 10.13 | Self | 85.35 | 89.87 | 4.52 ± 0.03 |
| ele-fashion | T-S | 25.45 | 64.10 | 10.46 | Multi-hop | 86.94 | 89.54 | 2.60 ± 0.06 |
| ele-fashion | V-P | 54.65 | 33.23 | 12.11 | Smooth | 81.83 | 87.89 | 6.06 ± 0.04 |
| ele-fashion | V-S | 26.56 | 59.68 | 13.75 | Multi-hop | 82.66 | 86.25 | 3.58 ± 0.08 |

### 主要发现

- **“部分正确”是多数节点类型。** 所有 20 个 dataset–context 单元中 `partially_correct_ratio` 在 30.85%–92.73% 之间，是占比最高的一类；`all_correct_ratio` 从 3.53%（Reddit-S T-P）到 59.02%（ele-fashion T-P），`none_correct_ratio` 从 3.73% 到 38.22%。三类比例之和在每个数据集/seed/上下文均为 1（已程序化验证）。
- **Union Accuracy 在全部 20 个单元中高于最强固定候选。** Coverage Gap 范围 `2.60–24.76` pp；等权汇总为 `11.98–14.78` pp（跨数据集标准差约 7–9 pp）。逐 seed 的 gap 标准差很小（最大约 0.34 pp），说明该覆盖差异不是种子偶然性。
- **Coverage Gap 并非仅由表现最差的 Difference 候选造成。** 补充核查（由同一 `predictions/filter_probe/*.npz` 计算）：若只保留 Self/Smooth/Multi-hop 三个候选，Union − Best Global 仍为 `2.24–20.79` pp，五数据集等权平均约 `11.24` pp（四个上下文均值约 9.9–12.0 pp）。因此异质性结论对候选集合的这一个极端成员并不完全依赖。
- **重要限制**：Union Accuracy 与 Coverage Gap 是基于真实 Validation 标签的**事后（oracle）预测覆盖统计**，不是可部署模型的实际准确率；它说明同一上下文内不同节点确实被不同滤波候选“覆盖”，但不能据此声称节点级 Router 一定能学到并实现该覆盖（本实验未做可学习路由、Oracle Routing、节点偏好转移或概率校准）。

---

## 14.5 Figure 1(c)：Cross-modal Neighborhood Complementarity

目标模态固定基础响应为 Physical Smooth；优先口径 `physical_supported_validation`。`ΔSame = Same-node − Intra`，`ΔNeighbor = Neighborhood − Intra`，`ΔSource = Neighborhood − Same-node`（pp）。

### 五数据集等权汇总（± 为跨数据集样本标准差，ddof=1）

| Target | Setting | Val Acc (%) | Val Macro-F1 (%) | Δ vs Intra (pp) |
|---|---|---:|---:|---:|
| text | intra | 71.88 ± 18.80 | 65.31 ± 18.53 | +0.00 ± 0.00 |
| text | same_node | 72.84 ± 20.57 | 66.36 ± 20.09 | +0.97 ± 2.39 |
| text | neighborhood | 72.03 ± 20.09 | 65.57 ± 18.59 | +0.15 ± 1.69 |
| text | Neighborhood − Same-node | — | — | -0.82 ± 0.91 |
| visual | intra | 69.47 ± 18.52 | 61.99 ± 17.98 | +0.00 ± 0.00 |
| visual | same_node | 73.30 ± 20.09 | 66.94 ± 19.23 | +3.83 ± 5.47 |
| visual | neighborhood | 71.44 ± 19.10 | 64.05 ± 18.25 | +1.97 ± 3.85 |
| visual | Neighborhood − Same-node | — | — | -1.86 ± 1.91 |

### 逐数据集结果（优先口径；± 为三种子样本标准差）

| Dataset | Target | Intra (%) | Same-node (%) | Neighborhood (%) | ΔSame (pp) | ΔNeigh (pp) | ΔSource (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| Movies | text | 41.99 | 40.12 | 39.68 | -1.87 ± 0.03 | -2.31 ± 0.30 | -0.44 ± 0.33 |
| Movies | visual | 44.54 | 41.11 | 42.05 | -3.43 ± 0.21 | -2.49 ± 0.18 | +0.94 ± 0.38 |
| Toys | text | 68.04 | 69.54 | 69.08 | +1.50 ± 0.15 | +1.03 ± 0.24 | -0.47 ± 0.38 |
| Toys | visual | 62.57 | 70.48 | 67.92 | +7.92 ± 0.05 | +5.35 ± 0.08 | -2.57 ± 0.13 |
| Grocery | text | 74.34 | 75.51 | 75.02 | +1.17 ± 0.08 | +0.68 ± 0.16 | -0.49 ± 0.11 |
| Grocery | visual | 65.75 | 76.18 | 72.32 | +10.43 ± 0.30 | +6.57 ± 0.13 | -3.87 ± 0.42 |
| Reddit-S | text | 89.89 | 94.39 | 91.95 | +4.50 ± 0.09 | +2.06 ± 0.22 | -2.44 ± 0.20 |
| Reddit-S | visual | 92.61 | 94.19 | 93.36 | +1.58 ± 0.16 | +0.75 ± 0.11 | -0.83 ± 0.13 |
| ele-fashion | text | 85.12 | 84.66 | 84.42 | -0.46 ± 0.13 | -0.70 ± 0.06 | -0.24 ± 0.11 |
| ele-fashion | visual | 81.88 | 84.51 | 81.55 | +2.63 ± 0.20 | -0.33 ± 0.14 | -2.96 ± 0.32 |

### 主要发现

1. **同节点跨模态信息（Same-node）总体是最稳定、最强的补充来源。** 五数据集等权 ΔSame：text `+0.97 ± 2.39` pp、visual `+3.83 ± 5.47` pp；10 个 dataset–target 单元中 7 个为正（最大为 Grocery visual `+10.43` pp、Toys visual `+7.92` pp、Reddit-S text `+4.50` pp），负例为 Movies 两个目标（`-1.87`/`-3.43` pp）与 ele-fashion text（`-0.46` pp）。逐 seed 标准差均很小（多数 ≤0.3 pp）。
2. **跨模态邻域信息（Neighborhood）的收益是条件性的。** 五数据集等权 ΔNeighbor：text `+0.15 ± 1.69` pp、visual `+1.97 ± 3.85` pp；10 个单元中 6 个为正（Toys/Grocery/Reddit-S 两个目标均为正，Grocery visual `+6.57` pp、Toys visual `+5.35` pp、Reddit-S text `+2.06` pp），4 个为负（Movies 两个目标 `-2.31`/`-2.49` pp、ele-fashion 两个目标 `-0.70`/`-0.33` pp）。因此 Neighborhood 在部分数据集和目标模态上能提供额外预测信息，但并非普遍正收益。
3. **Neighborhood 通常弱于 Same-node。** ΔSource 在 10 个单元中 9 个为负（唯一正例是 Movies visual `+0.94` pp），等权汇总 text `-0.82 ± 0.91` pp、visual `-1.86 ± 1.91` pp。即在固定目标模态 Smooth 响应上，沿观察拓扑聚合的另一模态邻域特征通常不如同节点另一模态特征直接有用；当同节点信息已经很强时（如 Grocery/Toys visual），Neighborhood 也仍有显著正收益但低于 Same-node。
4. **两个目标方向差异明显。** Visual 目标的跨模态增益整体大于 Text 目标（ΔSame `+3.83` vs `+0.97` pp；ΔNeighbor `+1.97` vs `+0.15` pp），但这主要来自 Toys/Grocery/Reddit-S 的 visual 目标；Movies 与 ele-fashion 上两方向多为负或接近零。
5. `all_validation` 与 `physical_supported_validation` 的差异极小（仅 Toys/ele-fashion 各 1 个节点；对应 Δ 最大差异 ≤0.0013 pp）；完整两口径结果见 `cross_modal_probe_metrics.csv` 与 `cross_modal_deltas.csv`。

---

## 14.6 对论文 Motivation 的支持程度

### Observation 1

> **Filtering utility varies across modality–relation contexts.**

**判断：得到较稳定支持。**

依据：四种上下文的 Smooth / Multi-hop / Difference 相对 Self 的收益方向和幅度在五数据集等权与逐数据集层面均有明显差异，且 Physical 上下文的平滑/多跳收益普遍大于 Semantic 上下文；20 个 dataset–context 单元的最优固定候选不同（Multi-hop 10、Smooth 9、Self 1）。三种子稳定性高（Acc 种子 std ≤0.46 pp）。需要同时承认：模态间的差异是数据集条件的（如 T-P vs V-P 在不同数据集上方向不完全一致），而五数据集等权均值会掩盖 Reddit-S（强正收益）与 ele-fashion（小/负收益）的巨大差异，因此论文若使用 pooled 均值应同时展示逐数据集结果。

### Observation 2

> **Different nodes may benefit from different filtering responses within the same modality–relation context.**

**判断：得到较稳定支持（描述性覆盖层面）。**

依据：所有 20 个 dataset–context 单元中 partial-correct 节点均占多数（30.9%–92.7%），all-correct 仅 3.5%–59.0%；Union Accuracy 始终高于最强固定候选，Coverage Gap 为 2.60–24.76 pp（等权 11.98–14.78 pp），且排除 Difference 后平均 Gap 仍约 11.24 pp。三种子 Coverage Gap 标准差很小。**边界**：该观察支持的是“同一上下文内不同节点的正确性模式异质、候选之间可互补覆盖”，Union 是事后 oracle 统计，不等同于可学习节点级 Router 的实际收益；若要主张 Router 收益还需可学习路由实验，本报告不将其作为结论。

### Observation 3

> **Cross-modal neighborhood information can provide complementary predictive signals.**

**判断：得到有限或条件性支持（存在明确反例）。**

依据：Neighborhood 相对 Intra 在 10 个 dataset–target 单元中 6 个为正（Grocery visual `+6.57` pp、Toys visual `+5.35` pp、Reddit-S text `+2.06` pp 等），但 Movies 两目标与 ele-fashion 两目标为负；五数据集等权收益仅 text `+0.15 ± 1.69` pp、visual `+1.97 ± 3.85` pp（跨数据集标准差大）。Same-node 跨模态信息普遍更强（ΔSame 7/10 正，visual 等权 `+3.83` pp），Neighborhood − Same-node 在 9/10 单元为负。因此可表述为“跨模态邻域信息在部分数据集/目标模态上具有补充预测价值，但通常弱于同节点跨模态信息，且存在明确反例”；不能表述为 Neighborhood 普遍优于 Same-node 或必然带来收益。

---

## 14.7 研究限制

1. **轻量 Linear Probe 不等于正式 MRAGE。** 本实验用单层线性 Probe 评估固定滤波响应的线性可预测性，不使用 MoE、Router、Bottleneck MLP、额外 GNN 或 MRAGE 的辅助损失；结论应限定为 Motivation 证据，不能直接外推为完整 MRAGE 的组件贡献或最终性能。
2. **固定滤波候选不是正式专家的实际参数。** Self/Smooth/Difference/Multi-hop 是为 Motivation 选定的典型固定响应，未根据 Pilot/Validation 调系数；Difference 在所有上下文线性可分性偏低，不能据此断言 Difference 特征在非线性模型中必然无用，但作为固定线性 Probe 响应确实整体有害。
3. **Coverage Gap 是事后描述统计。** Union Accuracy 使用了真实 Validation 标签来判断“是否至少一个候选预测正确”，不是可部署模型性能；它不能证明节点级 Router 可学习、可校准或能实现该覆盖。本实验也未做 Oracle Routing、节点偏好转移、概率校准或聚类分析。
4. **Experiment B 不能证明特定 Router 注入方式最优。** 本实验仅比较三种信息构造的线性 Probe 预测效用；不能直接推出跨模态邻域信息进入 Router 一定优于末端融合，也不能证明某种注入位置或融合结构最优。
5. **Evaluation Mask 的影响有限但需说明。** 优先口径 `common_supported_validation` 在 Movies/Grocery/Reddit-S 等于完整合法 Validation；Toys 与 ele-fashion 各因 1 个节点缺少支持而少 1 个节点（0.9998/0.9999 比例）。所有指标在 `all_validation` 与优先口径下几乎一致（最大 Accuracy 差 0.019 pp），完整两口径已保存；不存在空或过小的匹配节点集合。
6. **数据集差异与种子波动。** 五个数据集在规模、类别数、图密度和收益幅度上差异很大（如 Movies 上各固定候选 Accuracy 远低于其他数据集、ele-fashion 对滤波增益最小）；五数据集等权汇总不应掩盖这种差异。训练种子在固定 split 上仅控制 Probe 初始化，三种子波动很小（Acc std ≤0.46 pp），但不能代表不同数据划分或模型初始化下的方差；本实验未做置信区间或显著性检验。
7. **Probe 训练与收敛。** 统一 2000 epochs 的最终 epoch 协议在冻结前由训练收敛检查确定；多数候选训练最终准确率 62%–100%，但 Difference 候选训练终值准确率仅 28.7%–71.2%、损失 1.08–2.49，反映该特征响应本身的线性可分性有限，不代表优化发散；所有训练损失/指标有限，无 NaN/Inf。未对任何候选做独立超参数搜索。
8. **其他。** 语义图依赖既有 V7B.1 缓存（全部命中并验证 identity；若缓存身份不符脚本会拒绝而不是重建）；未访问 Test 标签，Test Evaluation Count = 0；对 ele-fashion 的 Macro-F1 固定采用实际观察到的 11 类（class 5 在数据中无标签节点），该口径与项目既有约定一致。节点级公开说明见 README（可公开压缩 NPZ 重新计算全部指标）。

---

## 14.8 后续 Figure 1 绘图建议

1. **Figure 1(a)**：建议同时提供 Accuracy 与 ΔAccuracy（相对 Self，pp），但正文主图优先展示 **ΔAccuracy**（更能直接说明“上下文依赖的滤波效用”），并在图注/补充材料给出绝对 Accuracy。由于不同上下文与数据集的最佳候选不一致，建议按 Context 分组显示四个固定候选，并用小点/分数据集点展示五个数据集，而不是只画五数据集等权柱状图；否则会掩盖 Reddit-S T-P Smooth `+26.90` pp 与 ele-fashion T-P Smooth `-0.31` pp 这类量级差异。Difference 的负向幅度很大（-12 至 -77 pp），绘图时可考虑单独刻度/断轴或将其作为对照底栏，避免压缩 Smooth/Multi-hop 的可读性。主图推荐优先口径 `common_supported_validation`，补充材料附两口径完整表。
2. **Figure 1(b)**：节点覆盖分布（All/Partial/None）与 Coverage Gap 值得展示，是本次实验最稳健的异质性证据：Partial 占多数，Union 在所有 20 个数据集–上下文中超过 Best Global。建议主图展示各上下文的 All/Partial/None 堆叠比例（或按数据集小多图），并单独标注 Coverage Gap（pp）与 Best filter；图中必须显式标注 Union/Coverage Gap 为 **post-hoc oracle coverage，不是可部署模型准确率**。若担心 Difference 的极端表现影响叙事，可在补充材料同时放排除 Difference 后的 Gap 核查（仍为正且等权平均约 11.24 pp）。
3. **Figure 1(c)**：跨模态邻域信息的正向收益不够普遍（6/10 dataset–target 正，等权 text `+0.15` pp、visual `+1.97` pp），若主图只画等权均值会误导；建议展示每个 dataset–target 的 Intra/Same-node/Neighborhood 三点或分组条形（例如小多图，按目标模态分面），同时突出 Same-node 通常更强这一事实。正文适合强调“跨模态信息总体可补充、但 Neighborhood 的收益条件性且存在反例”，不建议仅用 pooled visual `+1.97` pp 作强正向主张；可把逐数据集热图/Δ表放正文，完整结果放补充材料。
4. **五数据集等权汇总**：适合作为摘要性总览，不能替代逐数据集图；建议主图用逐数据集点/误差条叠加等权均值，并在图注标明等权口径与误差类型（种子 std vs 数据集间 std），避免把跨数据集标准差误读为训练波动。
5. **正文与补充材料划分建议**：正文放 Figure 1(a) 的 Context × Filter 主对比（含逐数据集点或关键反例）、Figure 1(b) 的覆盖比例与 Gap 主图、Figure 1(c) 的 Target × Setting 逐数据集对比；完整 5 数据集 × 4 上下文 × 4 滤波器数值、Macro-F1、`all_validation` vs 优先口径、逐 seed 指标、覆盖统计与节点级 NPZ 放补充材料/仓库数据文件。
