# MRAGE Figure 1 Empirical Motivation Study

本目录包含独立的 Figure 1 Motivation 实验协议、数据与汇总结果。实验不训练、不修改、也不调用正式 MRAGE 编码器的训练或 Test 评估流程；所有指标只在 **Validation** 节点上计算，Test Evaluation Count 恒为 0。

## 1. 研究问题

- **Experiment A（Multi-context Filtering Study）**：四种模态–关系上下文（T–P、T–S、V–P、V–S）× 四种固定滤波候选（Self、Smooth、Difference、Multi-hop）的线性 Probe 效用，用于 Figure 1(a)；逐节点正确性覆盖用于 Figure 1(b)。
- **Experiment B（Cross-modal Context Study）**：目标模态的 Physical Smooth 响应之上，分别加入 `Intra-modal`（零填充控制）、`Same-node Cross-modal`、`Neighborhood Cross-modal` 信息，用于 Figure 1(c)。

## 2. 数据与传播协议

- 数据集：Movies、Toys、Grocery、Reddit-S、ele-fashion（NC）。
- 固定官方 NC Split（split seed 42），Training Seeds 42/43/44；Probe 只用 Training 节点标签训练，全部指标在 Validation 上计算。
- 复用项目现有 Text/Visual 预提取特征、Observed Physical Graph 与 V7B.1 Semantic Graph Cache。Semantic Cache 以 `semantic_graph.mode=existing` 加载，并执行项目原生的 identity / feature fingerprint / physical topology / operator weight 校验；不会静默重建或替换缓存。
- Propagated bases：`B0 = LayerNorm(X)`（无 affine，eps `1e-5`），`Bk = P @ B(k-1)`，k=1..3；每条边传播后应用与该关系一致的 Support Mask（与 MRAGE `_basis` 相同）。
- 三个传播算子：
  - `P_physical`：与 `Model._physical_operator` 完全一致的自环移除与对称归一化 `1/sqrt(d_i d_j)`；
  - `P_text_semantic` / `P_visual_semantic`：V7B.1 cache 中的对称化 KNN 边与行归一化权重 `1/deg(dst)`，加载时由项目原实现校验。
- 正式 MRAGE 仍为 Physical 三阶 / Semantic 一阶传播；本研究仅为了让不同上下文使用完全相同的候选滤波器而在独立 Probe 中统一构建 0–3 阶基。

## 3. 固定滤波候选与标准化

| ID | Name | 0–3 阶系数 |
|---|---|---|
| F1 | Self | [1, 0, 0, 0] |
| F2 | Smooth | [0.5, 0.5, 0, 0] |
| F3 | Difference | [0.5, −0.5, 0, 0] |
| F4 | Multi-hop | [0, 1/3, 1/3, 1/3] |

系数在 Pilot 前冻结；不会依据 Validation 结果调整。

- 每个滤波候选输出做逐特征 z-score：`(x - mean) / sqrt(var + 1e-6)`，dtype `float32`；统计量 **只用 Training 节点** 拟合，再应用到全部节点。
- Experiment B 的目标模态块与辅助模态块分别拟合/应用同一标准化原则；Intra-modal 的零填充辅助块保持严格为零。

## 4. Linear Probe

单层 `Linear(features, num_classes)`；AdamW，lr `0.01`，weight decay `1e-4`，full-batch，Cross Entropy，dropout 0，label smoothing 0，固定最终 epoch（无 checkpoint 选择、无 early stopping）。所有同数据集/同输入形状/同 seed 的候选使用相同的 seeded CPU 初始化。Macro-F1 使用数据集配置的 `nc_macro_f1_labels`（ele-fashion 为实际观察到的 11 类），否则使用全部类别，`zero_division=0`。

> **Pilot 配置调整（冻结前）**：初始协议为 200 epochs。Grocery seed42 Pilot 显示明显欠拟合（如 T-P Smooth 训练准确率 200 epochs 94.9% vs 1600 epochs 99.8%；V-S Smooth 87.6% vs 95.4%），因此仅依据训练收敛情况将统一 epoch 数改为 **2000**，学习率仍为 0.01（更高 lr 未改善收敛且 0.05/0.1 在 Difference 上不稳定）。原 200-epoch Pilot 已归档到 `outputs/mrage_figure1_empirical_pilot_epochs200_archive/`，不参与正式结果；调整后重新运行了 Grocery Pilot 与三 seed 验证。

## 5. Evaluation Scope

- Experiment A：`all_validation` 与 `common_supported_validation`（同时具有 Physical、Text Semantic、Visual Semantic 有效邻域的合法 Validation 节点），后者为优先分析口径。
- Experiment B：`all_validation` 与 `physical_supported_validation`，后者为优先分析口径。
- Support 定义与 MRAGE 一致：Physical 为移除自环后度 > 0；Semantic 为在对应 operator 边集中作为目标节点出现（度 > 0）。Probe 训练样本不随滤波候选或 Evaluation Scope 改变。
- 逐节点预测使用 Global Node ID 严格对齐（唯一性、顺序、标签、范围均被校验）。

## 6. 结果目录

`data/` 下：

| 文件 | 内容 |
|---|---|
| `dataset_statistics.csv` | 数据集规模、算子边数、Support/Scope 节点数与比例、Macro-F1 类别集合 |
| `filter_probe_metrics.csv` | Experiment A 逐 seed × scope 指标（Acc/F1/相对 Self 的 pp 变化/训练损失与准确率/参数量/耗时/Support Coverage） |
| `filter_probe_summary.csv` | 三种子均值与样本标准差（ddof=1） |
| `node_filter_coverage.csv` | 各数据集/seed/上下文/scope 的 All/Partial/None Correct 覆盖、Best Global、Union、Coverage Gap（同时给出比例与 pp） |
| `node_filter_coverage_summary.csv` | 覆盖指标的三种子汇总 |
| `cross_modal_probe_metrics.csv` / `cross_modal_probe_summary.csv` | Experiment B 逐 seed 与三种子汇总 |
| `cross_modal_deltas.csv` / `cross_modal_deltas_summary.csv` | ΔSame、ΔNeighbor、ΔSource（pp）逐 seed 与汇总 |
| `figure1_pooled_summary.csv` | 五数据集等权汇总（先 seed 均值，再数据集等权；std_across_datasets 反映数据集间差异） |
| `figure1a_plot_data.csv` / `figure1b_plot_data.csv` / `figure1c_plot_data.csv` | 逐数据集 + 五数据集等权汇总的待绘图数据，不包含图像 |
| `predictions/filter_probe/<dataset>_seed<seed>.npz` | Experiment A 逐节点压缩预测、正确性矩阵、Support Mask、Evaluation Mask、Global Node ID、标签与顺序元数据 |
| `predictions/cross_modal_probe/<dataset>_seed<seed>.npz` | Experiment B 逐节点压缩预测与对齐元数据 |

约定：Accuracy、Macro-F1、覆盖比例均以 `[0,1]` 分数保存；所有带 `_pp` 后缀的列（ΔAcc、Coverage Gap 等）以百分点保存。汇总标准差为样本标准差 ddof=1；单 seed 时为空。五数据集汇总不是节点级混合，而是数据集等权平均。

## 7. 复现命令

```bash
# 单元测试
PYTHONPATH=. python -m pytest -q tests/test_mrage_figure1.py

# Dry run（加载数据与缓存校验，不启动训练）
PYTHONPATH=. python scripts/run_mrage_figure1.py \
  --datasets Grocery --study all --seeds 42 --device cuda:0 --dry-run

# 正式运行（支持安全 Resume；协议不一致的旧结果会被拒绝而不是覆盖）
PYTHONPATH=. python scripts/run_mrage_figure1.py \
  --datasets Movies Toys Grocery Reddit-S ele-fashion --study all \
  --seeds 42 43 44 --device cuda:0

# 汇总、独立一致性校验与 Manifest
PYTHONPATH=. python scripts/analyze_mrage_figure1.py
```

路径可通过 `MRAGE_DATA_ROOT`、`MRAGE_SPLIT_ROOT`、`MRAGE_SEMANTIC_CACHE_ROOT` 覆盖。逐 run 的 resolved config、训练状态与结果保存在 `outputs/mrage_figure1_empirical/runs/`；该目录不入库，但关键身份与协议哈希记录在 `manifest.json`，`data/` 文件 SHA256 亦记录在 Manifest 中。

## 8. 数据公开说明

本目录只提交整数化的 Global Node ID、公开 benchmark 标签、预测类别、正确性矩阵与 Mask，不提交原始 Text/Visual 特征、图文件或 Semantic Graph Cache。完整运行目录与原始 NPZ 保留在服务器 `outputs/mrage_figure1_empirical/`；Manifest 记录其协议、身份与已提交数据文件哈希。若原数据集许可对节点级标签/预测公开有限制，应以 `predictions/` 中的行索引 + Correctness Matrix 重新计算全部 Accuracy/F1/Coverage 指标，并在正式公开前按数据集许可复查。
