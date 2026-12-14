# MRAGE Figure 3 / Figure 4 Mechanism Analysis

本目录包含独立的 Figure 3 / Figure 4 机制分析协议、来源记录、真实实验数据与验收报告。本轮**只做描述性分析 A–E，不绘图、不改论文正文、不重训模型、不做 Test 评估**。

## 1. 固定范围

- 数据集：Grocery、Reddit-S（预先指定，不追加其他数据集）。
- Training Seeds：42 / 43 / 44；NC split seed：42。
- 目标：2 × 3 = 6 个 Full MRAGE checkpoint，每个执行 A–E 五项分析。
- 五项分析：
  - **A — Multi-order Expert Profiles（Fig. 3a）**：共享 `theta` 派生的 Physical（0–3 阶）/Semantic（0–1 阶）有效系数 `alpha`。
  - **B — Modality–Relation Expert Preferences（Fig. 3b）**：四个私有上下文的实际 Top-2 `route_weights` 均值。
  - **C — Node-wise Adaptive Filtering（Fig. 3c）**：逐节点 routing-weighted alpha 分布。
  - **D — Cross-modal Context-induced Routing Changes（Fig. 4a）**：同节点、同模态 Private Physical ↔ Collaborative Physical 配对路由变化与 TV。
  - **E — Cross-modal Source Selection（Fig. 4b）**：`_late()` 中三来源实际 softmax 权重。
- 严格排除：Router Shuffle、Modality/Relation Swap、局部一致性分组、专家输出距离、Basis-only/Router-only 实验、额外消融、t-SNE、频谱、鲁棒性/敏感性/超参搜索、LP 机制分析、Figure 3/4 绘图。

## 2. 模型与 Checkpoint 来源

- 采用 **Full MRAGE**（`model=mrage`，四专家，Top-2，Physical hops=3，Semantic hops=1，KNN K=8），不是任何消融变体。
- 六个 checkpoint 全部复用 `outputs/mrage_nc_benchmark_20261031` 中的 validation-only Full benchmark 训练结果：
  - Grocery：`config_hash=a1f872eff7a7c1a9`，seeds 42/43/44
  - Reddit-S：`config_hash=e1be551ab381144c`，seeds 42/43/44
- 来源分类：`validation_reference_reused`（**未重训**，0 个 retrained 单元）。选择协议为 best Validation Accuracy；配置选择未使用 Test 指标。原 benchmark 每个 run 存在 1 次历史 Final Test 记录（共 6 次，单独记录在 `historical_checkpoint_test_evaluation_count`）；**本机制分析 `test_evaluation_count=0`**，本轮未执行任何 Test 评估。
- 来源配置与 `experiments/mrage_table4_nc4_final/full_configs/{Grocery,Reddit-S}.yaml` 的超参数一致（仅 `model.name` 为正式 `mrage` 而非表 4 的 `mrage_ablation`，并去除 runtime 字段）；公开配置快照在 `config_snapshots/`。完整来源、SHA256、best epoch、validation 指标、split/cache fingerprint 见 `checkpoint_sources.json` 与 `manifest.json`。
- 该机制分析独立于论文 Table 2；不修改或替换主表，也不声称与不同批次 run 为同批。

## 3. 推理与 Observer 协议

- 使用 `model.eval()` + `torch.no_grad()`，FP32，在当前项目代码中严格加载 checkpoint 的 `model_state`/`head_state`，沿用原数据加载器、官方 NC split、Physical operator 与 V7B.1 **existing** semantic cache（校验 identity / feature / candidate / V7B fingerprint）。
- 全图传播，不切子图；仅采集真实 eval forward 已计算的中间量，不重写近似 forward。
- 在 `src/models/mrage.py` 增加仅 29 行的 **opt-in、只读** observer hook：
  - `model._mechanism_observer` 为普通属性（默认 `None`，非参数/非 buffer、不进入 `state_dict`）；
  - observer 关闭时无额外数据拷贝/计算；训练时（`model.training=True`）不记录；
  - 仅记录：六次 `_filter()` 的 `route_weights`/`top_ids`/`support`/`coefficients`、`_collaborative_stage()` 的 `cross_nonzero=(cross_context.abs().sum(-1)>0)`、两次 `_late()` 的最终 `source_weights`/`support_sem`/`support_self`；
  - 通过断言严格校验六次 filter 调用顺序 `(modality_id, relation_id, max_order) = T-P(0,0,3) → T-S(0,1,1) → V-P(1,0,3) → V-S(1,1,1) → T-C(0,0,3) → V-C(1,0,3)`，以及两次 late 调用 `text→visual` / `visual→text`。
- Observer on/off parity：每个单元执行 off、off-repeat、observer-on 三次前向；记录 `max_abs_diff`（FP32 CUDA 上 `index_add_` 非确定性导致 off/off baseline 约 `1.2e-6–2.1e-6`，CPU 上 off/off 与 off/on 精确为 0）。因此容差固定为 `1e-5`（FP32），同时记录 off/off baseline、head logits 差异、预测不一致数（0）、state_dict/parameter hash 不变、重算 Validation Accuracy 与记录值误差 ≤ `5.96e-8`。
- 只保存 Validation 节点的最小必要数组；`node_records/*.npz` 不含标签、预测类别、原始特征、图、缓存或 checkpoint 参数（仅含共享 bank 的 `theta [4,4]` 与派生系数）。

## 4. 统计定义

- **Effective alpha**：`alpha[e,k,r] = theta[e,k] * I(k<=K_r) / (sum_{j<=K_r}|theta[e,j]| + 1e-8)`，`K_P=3, K_S=1`。Semantic 2/3 阶为 masked zero：原始值保存于 NPZ，`order_available=false`，CSV/plot-ready 中 effective alpha 为 NA。
- **B**：主口径 `common_supported_validation`（Validation ∩ Physical ∩ Text Semantic ∩ Visual Semantic support）；附 `context_supported_validation`。采用实际 Top-2 四维 `route_weights`（非 dense softmax、非 top1 频率）。
- **C**：`weighted_alpha[i,c,k] = sum_e route_weights[i,c,e] * alpha[e,k,relation(c)]`；保留真实符号，不重新归一化、不取绝对值。汇总统计：`n, mean, std_node(ddof=1), min, q05, q25, median, q75, q95, max`；分位数 `np.quantile(..., method="linear")`；Tukey 1.5×IQR whisker 取界限内最外实际值，离群原始值保留在 NPZ。
- **D**：`cross_active_validation`（主口径）= Validation ∩ Private Physical support ∩ Collaborative Physical support ∩ 对应模态 `cross_nonzero`；附 `physical_supported_validation`。`Δ = mean_w_collab − mean_w_private`；`TV_i = 0.5 * sum_e |w_collab[i,e] − w_private[i,e]|`。
- **E**：主口径 `all_validation`，附 `both_sources_available_validation`（Validation ∩ support_sem ∩ support_self）。三列顺序：`semantic_neighbor, same_node, none`；保留 None 权重，不把 `p_accept` 重新归一化；无任一支持时强制 None=1。
- **跨 seed**：先在每个 checkpoint 内按确定 scope 计算统计量，再对 3 个训练 seed 等权求均值与样本标准差（`ddof=1`）；不混合节点池、不按节点数加权合并数据集；缺失 seed 不补零；n=1 时 std 为空。
- **Scope 定义**：`all_validation` = 官方 Validation 全部节点；`common_supported_validation` = ∩ Physical/Text-Semantic/Visual-Semantic support；`context_supported_validation` = ∩ 当前上下文 support；`cross_active_validation` 如上；`both_sources_available_validation` 如上。所有 scope 可由 `node_records/*.npz` 的 support/cross_nonzero/late_support 数组独立重算。

## 5. 目录与字段字典

- `config.yaml`：冻结实验范围、上下文顺序、统计口径、scope 定义。
- `checkpoint_sources.json`：六个单元的实际 checkpoint/config 来源、SHA256、选择协议与历史 Test 记录说明。
- `config_snapshots/`：Grocery/Reddit-S seed42 公开配置快照。
- `manifest.json`：协议 hash、base/experiment/code version、数据/缓存/checkpoint 身份、运行命令、时间、单元状态、`test_evaluation_count`、验收布尔项、所有归档数据/报告文件 SHA256。
- `mechanism_report.md`：真实发现与限制（不夸大、不预写结论）。
- `validation_report.md`：测试、parity、数值验收、独立复算与 hash 检查证据。
- `data/`：

| 文件 | 内容 |
|---|---|
| `run_status.csv` | 6 个单元状态、checkpoint/source 信息、parity、validation accuracy 复核、耗时等 |
| `scope_counts.csv` | 所有 scope 的节点数、覆盖率、cross_nonzero/fallback、E 来源可用性计数（按 dataset/seed） |
| `expert_coefficients_per_seed.csv` / `_summary.csv` | A：逐 seed `theta`/`effective_alpha`/availability 与跨 seed 均值/样本标准差 |
| `private_routing_per_seed.csv` / `_summary.csv` | B：四私有上下文 × 2 scope 的逐 seed / 跨 seed 专家平均权重 |
| `weighted_filter_per_seed.csv` / `_summary.csv` | C：逐 seed 分布统计（分位数/whisker/离群计数）与跨 seed 长表汇总（statistic/mean_seed/std_seed） |
| `collaborative_routing_per_seed.csv` / `_summary.csv` | D：Private/Collaborative 阶段逐 seed 与跨 seed 权重及配对 Δ |
| `collaborative_tv_per_seed.csv` / `_summary.csv` | D：逐节点配对 TV 的均值/统计与跨 seed 汇总 |
| `late_source_per_seed.csv` / `_summary.csv` | E：三来源 softmax 权重逐 seed / 汇总 |
| `figure3a_plot_data.csv` | A 待绘图数据：effective alpha 均值/种子标准差；Semantic 高阶 `available=false` 且为空（NA） |
| `figure3b_plot_data.csv` | B 待绘图数据：两数据集 × 四上下文 × 两 scope 长表 |
| `figure3c_plot_data.csv` | C 待绘图数据：主口径 `common_supported_validation` 逐 seed quantiles/whiskers（Semantic 高阶 NA） |
| `figure4a_plot_data.csv` | D 待绘图数据：Private/Collaborative 均值±种子标准差与 Δ |
| `figure4b_plot_data.csv` | E 待绘图数据：两 scope × 目标模态 × 三来源 |
| `node_records/<dataset>_seed<seed>.npz` | 6 个压缩逐节点记录：`node_id[N_val]`, `context_names[6]`, `expert_ids[4]`, `theta[4,4]`, `effective_alpha[2,4,4]`, `order_available[2,4]`, `route_weights[6,N,4]`, `top_ids[6,N,2]`, `support[6,N]`, `cross_nonzero[2,N]`, `weighted_alpha[4,N,4]`, `weighted_alpha_available[4,4]`, `source_names[3]`, `late_source_weights[2,N,3]`, `late_support_sem/self[2,N]`, `target_modalities[2]`, `private_context_names[4]`, `relation_max_order[2]`, 标量 `dataset/seed` |

约定：所有汇总均先单 checkpoint 内计算再跨 seed 等权平均；`std_node`/`std_seed` 明确区分（均 ddof=1）。Semantic 2/3 阶在 NPZ 中为 masked zero，但 `order_available=false`，汇总/绘图数据为 NA，不解释为学习得到的零系数。

## 6. 复现命令

```bash
# 单元测试
PYTHONPATH=. python -m pytest -q tests/test_mrage_figure34.py
PYTHONPATH=. python -m pytest -q tests

# Dry run（仅来源/数据/cache/model 校验，无前向训练、无 Test）
PYTHONPATH=. python scripts/run_mrage_figure34.py --datasets Grocery --seeds 42 --device cuda:0 --dry-run

# 正式采集（6 单元；支持安全 resume；协议/checkpoint 不匹配会拒绝覆盖）
PYTHONPATH=. python scripts/run_mrage_figure34.py --datasets Grocery Reddit-S --seeds 42 43 44 --device cuda:0 --resume

# 仅从归档 NPZ 重新计算全部统计、plot-ready CSV、验收并与本地状态合并 manifest
PYTHONPATH=. python scripts/analyze_mrage_figure34.py
```

说明：
- `--resume` 仅在 protocol hash、checkpoint SHA256 与归档 NPZ SHA256 全部一致时跳过；不一致拒绝覆盖。
- 服务器本地输出（`outputs/mrage_figure34_mechanism/`）保存每 run resolved analysis config、result.json、运行日志与归档的早期 pilot；不入库。
- 运行环境：`yhf_env`，Python 3.12.13，PyTorch 2.4.0+cu121，CUDA 12.1，NVIDIA RTX 3090（`cuda:0`），FP32。
- 数据与许可：`node_records/` 只含官方 Validation 节点的最小分析数组、Global Node ID（无标签/类别/原始特征/图/缓存），未发布任何 checkpoint 参数；如后续数据集许可要求，可用 NPZ 中 node_id 映射为匿名行号（不影响任何统计复算）。

## 7. 协议冻结与前序 Pilot

- 初次 pilot 尝试因 FP32 CUDA 非确定性（off/off 基线最大差约 `1.7e-6`）触发过 `1e-6` parity 容差失败；经 off/off 与 CPU 精确一致性诊断后，将容差明确设为 `1e-5` 并在每个单元记录 baseline；旧失败日志归档于服务器 `outputs/mrage_figure34_mechanism_pilot_attempt1/`。
- 随后修正分析端 TV 浮点容差（仅 clip `~6e-8` 的 FP32 行和偏差）并补齐测试，旧 pilot 产物归档于 `outputs/mrage_figure34_mechanism_pilot_v1_archive/`，**全部 6 个单元在最终代码与冻结协议下重新采集**；最终结果 commit 以此协议为准。
