# MRAGE Figure 3 / Figure 4 Mechanism Report

本报告只汇报六个冻结 Full MRAGE checkpoint 上的描述性机制分析结果（任务 A–E），不绘图、不修改论文主表、不做因果或预测收益声明。所有指标只在 Validation 节点计算；本轮 Test Evaluation Count = 0。

## 1. 运行范围、单元状态与来源

- **Base**：`codex/mrage-figure1-empirical` @ `22dbf5006e25711a9d55e59dcf3532ca6a85a476`；新分支 `codex/mrage-figure34-mechanism`。
- **固定矩阵**：Grocery、Reddit-S × seeds 42/43/44 = **6/6 个单元完成**（`overall_status=complete`，无缺失、无失败）。
- **Checkpoint 来源**：六个全部来自 `outputs/mrage_nc_benchmark_20261031` 的 validation-only Full MRAGE benchmark，来源分类为 **`validation_reference_reused`**，**未重训任何模型**（retrained=0）。对应 `full_configs/{Grocery,Reddit-S}.yaml` 超参数；resolved config hash 分别为 `a1f872eff7a7c1a9` / `e1be551ab381144c`，源 commit `13ff58d708a9f0d007df6fe7b7b4e6caf8d329ea`。
- **选择协议**：best Validation Accuracy（`selection_metric=best_val_accuracy`）；配置与 checkpoint 选择未使用 Test。原 benchmark 每个 run 存在 1 次历史 Final Test 记录（合计 6 次，记录在 `historical_checkpoint_test_evaluation_count`）；本机制分析未执行任何 Test 评估（`test_evaluation_count=0`）。与 Table 2 的关系：本轮不改动也不替代论文 Table 2；这些 checkpoint 属于 validation-only 参考 Full 配置来源，不声称与不同批次主表数值/批次数完全同批。
- **一致性复核**：六个单元均通过 checkpoint/config SHA256 校验、strict state_dict 加载、V7B.1 `existing` semantic cache identity/feature/topology 校验；重算 Validation Accuracy 与记录值最大绝对误差 `5.96e-08`（FP32），Macro-F1 亦一致；observer calls = 6 filter + 2 late。
- **来源合理性观察**：Model config 保持正式 `mrage`（非消融变体），四专家/Top-2/Physical hops=3/Semantic hops=1/KNN K=8；三个 seed 的 method/task/dataset 配置一致（仅 seed 相关的未使用 `lp_split_path` 与 runtime 路径不同）。

## 2. A — Multi-order Expert Profiles（Fig. 3a）

共享 `filter_bank.theta [4,4]` 经 L1 截断归一化得到 Physical（0–3 阶）与 Semantic（0–1 阶）有效系数。Semantic 2/3 阶是 masked zero（`order_available=false`），不解释为学习得到的零系数。四个 theta 行具有固定差异化初始化；本轮不开展初始化变化实验，也不贴高通/低通标签。下表为三 seed 均值 ± 样本标准差（ddof=1）；更完整数据见 `expert_coefficients_per_seed.csv` / `_summary.csv`。

### Grocery

| Relation | Expert | o0 | o1 | o2 | o3 |
|---|---|---:|---:|---:|---:|
| physical | E1 | +0.551 ± 0.004 | -0.213 ± 0.005 | +0.179 ± 0.007 | -0.057 ± 0.006 |
| physical | E2 | -0.237 ± 0.002 | +0.512 ± 0.002 | -0.072 ± 0.004 | +0.179 ± 0.004 |
| physical | E3 | +0.193 ± 0.003 | +0.147 ± 0.003 | -0.411 ± 0.007 | +0.249 ± 0.001 |
| physical | E4 | -0.104 ± 0.012 | -0.136 ± 0.002 | +0.342 ± 0.007 | +0.418 ± 0.006 |
| semantic | E1 | +0.721 ± 0.006 | -0.279 ± 0.006 | NA | NA |
| semantic | E2 | -0.316 ± 0.003 | +0.684 ± 0.003 | NA | NA |
| semantic | E3 | +0.568 ± 0.003 | +0.432 ± 0.003 | NA | NA |
| semantic | E4 | -0.433 ± 0.025 | -0.567 ± 0.025 | NA | NA |

### Reddit-S

| Relation | Expert | o0 | o1 | o2 | o3 |
|---|---|---:|---:|---:|---:|
| physical | E1 | +0.566 ± 0.002 | -0.202 ± 0.002 | +0.191 ± 0.003 | -0.042 ± 0.003 |
| physical | E2 | -0.252 ± 0.002 | +0.496 ± 0.002 | -0.081 ± 0.002 | +0.171 ± 0.001 |
| physical | E3 | +0.169 ± 0.013 | +0.163 ± 0.006 | -0.398 ± 0.003 | +0.270 ± 0.009 |
| physical | E4 | -0.182 ± 0.005 | -0.172 ± 0.005 | +0.274 ± 0.003 | +0.372 ± 0.002 |
| semantic | E1 | +0.737 ± 0.003 | -0.263 ± 0.003 | NA | NA |
| semantic | E2 | -0.337 ± 0.002 | +0.663 ± 0.002 | NA | NA |
| semantic | E3 | +0.508 ± 0.028 | +0.492 ± 0.028 | NA | NA |
| semantic | E4 | -0.515 ± 0.014 | -0.485 ± 0.014 | NA | NA |

观察：

- 两个数据集上四个专家槽位呈现**一致且可区分**的多阶系数模式：E1 以 0 阶正、1 阶负为主；E2 以 0 阶负、1 阶正为主；E3 的 2 阶为较大负系数；E4 的 2/3 阶为正。跨 seed 槽位身份稳定：对每个数据集、每个关系，任意两个 seed 间 expert 向量的欧氏距离矩阵中，同槽位均为最近匹配（所有 4 个 expert 均成立；最小 off-diagonal − diagonal 间隔约 0.59–0.71，同槽/最近异槽距离比 ≤0.09），未观察到明显的专家槽位交换。
- 共享 bank 一致性：六次 filter 调用记录的 `coefficients` 与由 `theta` 重算的 `effective_alpha` 最大差 `0`（同一 FP32 公式）；`validate_node_record` 中独立重算（float64 参考）最大差约 `6.0e-8`。Semantic 2/3 阶按 `order_available=false` 处理，在汇总/绘图数据中为 NA。
- 这些系数只是**路由可加权的多阶多项式系数候选**；独立 Bottleneck、LayerNorm 与非线性使它们不等于完整编码器的精确线性/频域滤波器，也不能把系数幅值直接解释为信息贡献或性能增益。训练后 theta 与固定差异化初始化相近，但不据此外推“专家从零学成新滤波器”。

## 3. B — Modality–Relation Expert Preferences（Fig. 3b）

主口径 `common_supported_validation`；两数据集在本次 frozen 数据中物理/文本语义/视觉语义 support 覆盖全部 Validation 节点，因此 `common_supported_validation` 与 `context_supported_validation` 的 N 均为 3415（Grocery）/3179（Reddit-S），权重完全一致（覆盖说明保存在 `scope_counts.csv`）。表为实际 Top-2 四维 `route_weights` 的节点均值，再跨三 seed 等权汇总（mean ± std_seed）；每一上下文四个专家均值之和 ≈1（最大误差 `1.13e-9`）。

### Grocery（n=3415）

| Context | E1 | E2 | E3 | E4 | n_nodes |
|---|---:|---:|---:|---:|---:|
| T-P | 0.101 ± 0.001 | 0.157 ± 0.036 | 0.092 ± 0.024 | 0.649 ± 0.013 | 3415 |
| T-S | 0.219 ± 0.056 | 0.227 ± 0.023 | 0.208 ± 0.036 | 0.346 ± 0.040 | 3415 |
| V-P | 0.078 ± 0.016 | 0.270 ± 0.028 | 0.041 ± 0.007 | 0.611 ± 0.035 | 3415 |
| V-S | 0.129 ± 0.035 | 0.410 ± 0.025 | 0.115 ± 0.022 | 0.347 ± 0.028 | 3415 |

### Reddit-S（n=3179）

| Context | E1 | E2 | E3 | E4 | n_nodes |
|---|---:|---:|---:|---:|---:|
| T-P | 0.021 ± 0.005 | 0.598 ± 0.035 | 0.075 ± 0.022 | 0.305 ± 0.021 | 3179 |
| T-S | 0.051 ± 0.025 | 0.558 ± 0.061 | 0.121 ± 0.050 | 0.270 ± 0.025 | 3179 |
| V-P | 0.066 ± 0.013 | 0.504 ± 0.011 | 0.188 ± 0.022 | 0.243 ± 0.023 | 3179 |
| V-S | 0.119 ± 0.040 | 0.467 ± 0.035 | 0.261 ± 0.024 | 0.154 ± 0.007 | 3179 |

观察与跨 seed 一致性：

- **上下文之间使用偏好不同，但形式随数据集变化**：Grocery 的 Physical 上下文明显偏向 E4（T-P 0.649、V-P 0.611），Semantic 上下文更分散（T-S E4 0.346、其余约 0.21–0.23；V-S E2 0.410、E4 0.347）；Reddit-S 四个上下文均以 E2 为最高权重专家（0.467–0.598），V-S 同时有较高的 E3（0.261）。
- **跨 seed 符号一致性**：Grocery 上 E4 在 Physical 高于 Semantic（T-P vs T-S、V-P vs V-S 三个 seed 一致），T-P vs V-S 四个专家差异方向在三个 seed 中全部一致；部分两两差异（如 T-P vs V-P 的部分专家、T-S vs V-S 的 E4）在 seed 间不完全一致，跨 seed 标准差与差异幅度可比，需谨慎解读。Reddit-S 四个上下文的所有两两比较中，四个专家的差异符号在三个 seed 中均一致（如 E2 在所有比较中保持相同排序方向），但差异幅度较小（如 T-P vs V-P E2 约 0.598 vs 0.504，std_seed 0.035/0.011），宜按“使用偏好的描述性差异”报告。
- **边界**：这里只描述专家使用偏好，不宣称不同模态/关系的路由选择是最优或“专业化”，也不将 E1–E4 映射为特定滤波类型。Grocery 的 T-P/V-P 对比中规范上下文 `context_supported_validation` 与共同口径数值相同（N 相同）。

## 4. C — Node-wise Adaptive Filtering（Fig. 3c）

`weighted_alpha[i,c,k] = sum_e w[i,c,e] * alpha[e,k,relation(c)]` 为**路由加权滤波系数（Routing-weighted Filtering Coefficients）**；保留真实符号，不做二次归一化或绝对值。它不是完整编码器的精确线性/频域滤波器，也不直接代表信息贡献或性能增益。主口径 `common_supported_validation`，先单 seed 内计算节点分布统计，再对三个 seed 统计量取均值；完整逐 seed quantiles/whiskers 见 `figure3c_plot_data.csv` 与 `weighted_filter_per_seed.csv`。

### Grocery：主关注上下文 T-P / V-P（表内为三 seed 均值）

| Context | Order | mean | std_node | q25 | median | q75 | whisker_low | whisker_high |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T-P | 0 | -0.031 | 0.144 | -0.132 | -0.072 | +0.023 | -0.236 | +0.253 |
| T-P | 1 | -0.016 | 0.157 | -0.139 | -0.067 | +0.051 | -0.192 | +0.335 |
| T-P | 2 | +0.191 | 0.143 | +0.117 | +0.248 | +0.301 | -0.158 | +0.341 |
| T-P | 3 | +0.317 | 0.091 | +0.275 | +0.346 | +0.386 | +0.109 | +0.417 |
| V-P | 0 | -0.077 | 0.128 | -0.155 | -0.108 | -0.045 | -0.237 | +0.120 |
| V-P | 1 | +0.045 | 0.218 | -0.133 | -0.057 | +0.209 | -0.189 | +0.512 |
| V-P | 2 | +0.186 | 0.153 | +0.067 | +0.254 | +0.316 | -0.255 | +0.341 |
| V-P | 3 | +0.310 | 0.098 | +0.233 | +0.342 | +0.395 | +0.017 | +0.418 |

Grocery Semantic 上下文（T-S/V-S，0/1 阶）节点 `std_node` 范围 0.320–0.406；2/3 阶不可用（NA）。

### Reddit-S：主关注上下文 T-P / V-P（表内为三 seed 均值）

| Context | Order | mean | std_node | q25 | median | q75 | whisker_low | whisker_high |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T-P | 0 | -0.182 | 0.095 | -0.246 | -0.220 | -0.146 | -0.252 | +0.002 |
| T-P | 1 | +0.253 | 0.254 | -0.014 | +0.385 | +0.477 | -0.185 | +0.496 |
| T-P | 2 | +0.009 | 0.137 | -0.080 | -0.051 | +0.120 | -0.292 | +0.273 |
| T-P | 3 | +0.235 | 0.073 | +0.174 | +0.200 | +0.308 | +0.082 | +0.372 |
| V-P | 0 | -0.102 | 0.165 | -0.235 | -0.181 | -0.011 | -0.252 | +0.299 |
| V-P | 1 | +0.226 | 0.224 | -0.003 | +0.292 | +0.442 | -0.188 | +0.496 |
| V-P | 2 | -0.037 | 0.100 | -0.096 | -0.056 | +0.009 | -0.253 | +0.163 |
| V-P | 3 | +0.224 | 0.069 | +0.171 | +0.205 | +0.295 | +0.058 | +0.361 |

Reddit-S Semantic 上下文（0/1 阶）节点 `std_node` 范围 0.229–0.391；2/3 阶 NA。

观察：

- 节点级加权系数确实存在**实质性异质性**，而非一致常数：物理上下文节点 `std_node` 多在 0.07–0.25；例如 Reddit-S T-P 1 阶中位数 +0.385、q25 -0.014、q75 +0.477，Grocery V-P 1 阶 q25 -0.133、q75 +0.209，节点间符号可正可负。Semantic 上下文的节点离散度更大（`std_node` 0.23–0.41），但其权重分布来自各专家 0/1 阶系数的组合，符号和幅度同样保留在数据中，高阶不参与。
- 加权系数按定义保留有符号值；未做 L1 重新归一化；不同 seed 的总体形状相似，但部分统计量种子波动不可忽略（`weighted_filter_summary.csv` 中 `median` 的 `std_seed` 最大约 0.149），应以逐 seed 分布与 seed 均值/标准差共同审查，不做人工平滑。
- 仅凭 `weighted_alpha` 的变异不能推断实际信息贡献、性能增益或频域作用；Bottleneck、LayerNorm 等非线性未包含在该系数中。

## 5. D — Cross-modal Context-induced Routing Changes（Fig. 4a）

同 checkpoint、同节点、同模态配对：T-P ↔ T-C（target text）、V-P ↔ V-C（target visual）；共享专家 bank 不变。主口径 `cross_active_validation`。在本轮 6 个冻结单元中，所有 Validation 节点均满足 Physical support 与协作阶段 `cross_nonzero=True`（覆盖率 1.0，fallback 节点数 0），因此 `cross_active_validation` 与 `physical_supported_validation` 的结果完全一致（两个 scope 都保存在 CSV 与 plot-ready 数据中）；该观察仅说明本数据/检查点未触发 fallback 分支，不代表该分支不存在（其行为已在单元测试中单独验证）。

### Routing 权重变化（cross_active_validation；mean_seed ± std_seed）

**Grocery**

| Target | Expert | Private | Collaborative | Delta |
|---|---|---:|---:|---:|
| text | E1 | 0.101 ± 0.001 | 0.073 ± 0.011 | -0.029 ± 0.011 |
| text | E2 | 0.157 ± 0.036 | 0.562 ± 0.042 | +0.405 ± 0.054 |
| text | E3 | 0.092 ± 0.024 | 0.064 ± 0.015 | -0.028 ± 0.010 |
| text | E4 | 0.649 ± 0.013 | 0.301 ± 0.032 | -0.348 ± 0.035 |
| visual | E1 | 0.078 ± 0.016 | 0.058 ± 0.013 | -0.020 ± 0.005 |
| visual | E2 | 0.270 ± 0.028 | 0.524 ± 0.015 | +0.254 ± 0.041 |
| visual | E3 | 0.041 ± 0.007 | 0.028 ± 0.003 | -0.013 ± 0.005 |
| visual | E4 | 0.611 ± 0.035 | 0.390 ± 0.015 | -0.221 ± 0.035 |

**Reddit-S**

| Target | Expert | Private | Collaborative | Delta |
|---|---|---:|---:|---:|
| text | E1 | 0.021 ± 0.005 | 0.012 ± 0.004 | -0.009 ± 0.007 |
| text | E2 | 0.598 ± 0.035 | 0.805 ± 0.018 | +0.206 ± 0.043 |
| text | E3 | 0.075 ± 0.022 | 0.038 ± 0.020 | -0.037 ± 0.006 |
| text | E4 | 0.305 ± 0.021 | 0.145 ± 0.026 | -0.160 ± 0.041 |
| visual | E1 | 0.066 ± 0.013 | 0.046 ± 0.021 | -0.020 ± 0.018 |
| visual | E2 | 0.504 ± 0.011 | 0.649 ± 0.037 | +0.146 ± 0.043 |
| visual | E3 | 0.188 ± 0.022 | 0.123 ± 0.021 | -0.065 ± 0.019 |
| visual | E4 | 0.243 ± 0.023 | 0.181 ± 0.034 | -0.061 ± 0.011 |

### 配对 TV（`TV_i = 0.5 * sum_e |w_collab - w_private|`，范围 [0,1]）

| Dataset | Target | n_nodes | mean TV (mean_seed ± std_seed) |
|---|---|---:|---:|
| Grocery | text | 3415 | 0.4483 ± 0.0425 |
| Grocery | visual | 3415 | 0.2765 ± 0.0352 |
| Reddit-S | text | 3179 | 0.2570 ± 0.0213 |
| Reddit-S | visual | 3179 | 0.2203 ± 0.0252 |

观察：

- Private → Collaborative 阶段路由发生**明显且跨 seed 一致**的重新分配：两个数据集、两个目标模态上 E2 权重上升（Grocery text +0.405、visual +0.254；Reddit-S text +0.206、visual +0.146），E4 权重下降（-0.348、-0.221、-0.160、-0.061）；E1 与 E3 变化较小且多为小幅下降。所有四个 target×dataset 的 E2/E4 变化方向在三个 seed 上一致。
- 平均配对 TV 在 Grocery text 最大（0.448 ± 0.043），Reddit-S visual 最小（0.220 ± 0.025）；说明阶段变化幅度存在数据集与目标模态差异。
- **边界**：该比较是阶段行为描述（Private 与 Collaborative 两阶段的真实路由输出），不解释为显式 cross-context Router 输入的独立因果效应；协同阶段的一阶 physical basis 同时被 cross-context 更新，本轮未做双路径分解或替换路由的因果实验。

## 6. E — Cross-modal Source Selection（Fig. 4b）

提取 `_late()` 经可用性 `-inf` mask、softmax 与无来源 `none_only` fallback 后**实际使用的 `source_weights`**，列顺序为 `semantic_neighbor, same_node, none`。在六个单元中，全部 Validation 节点同时具备两个来源的支持（semantic_supported = same_node_supported = both_sources = N_val；`semantic_only`/`self_only`/`neither` = 0，`forced_none_count` = 0），因此 `both_sources_available_validation` 与 `all_validation` 完全相同（两个口径均已写入 CSV）。这是本数据/检查点的实际支持情况；空 scope 与非支持强制 None 的逻辑由单元测试单独覆盖。

### 三来源实际 softmax 权重（all_validation；mean_seed ± std_seed）

**Grocery（n=3415）**

| Target | semantic_neighbor | same_node | none |
|---|---:|---:|---:|
| text | 0.691 ± 0.192 | 0.291 ± 0.184 | 0.018 ± 0.014 |
| visual | 0.666 ± 0.271 | 0.328 ± 0.268 | 0.006 ± 0.004 |

逐 seed（text semantic / same）：seed42 0.480 / 0.489，seed43 0.855 / 0.125，seed44 0.739 / 0.258；visual semantic / same 亦呈类似 seed 间大幅变化（0.354 / 0.637 → 0.807 / 0.189 → 0.838 / 0.159）。

**Reddit-S（n=3179）**

| Target | semantic_neighbor | same_node | none |
|---|---:|---:|---:|
| text | 0.071 ± 0.019 | 0.832 ± 0.026 | 0.098 ± 0.013 |
| visual | 0.140 ± 0.044 | 0.730 ± 0.073 | 0.130 ± 0.074 |

逐 seed（text same）：0.856 / 0.836 / 0.804，跨 seed 稳定。

观察：

- 两个数据集呈现**相反的来源偏好**：Reddit-S 的 `same_node` 在三 seed 中均占主导（text 0.80–0.86、visual 0.66–0.81），`semantic_neighbor` 较低（0.05–0.19），`none` 约 0.08–0.21；Grocery 平均上 `semantic_neighbor` 高于 `same_node`（text 0.691 vs 0.291；visual 0.666 vs 0.328），但该均衡在 seed42 与 seeds43/44 之间大幅摆动（seed 标准差 0.18–0.27），属于明显的训练 seed 不稳定性，需用逐 seed 数据审查，不能只报 pooled 均值。`none` 权重在 Reddit-S 非零（约 0.10–0.13），在 Grocery 接近 0（<0.02）。
- 这些是 softmax 来源**选择权重**，不是硬选择频率，也不是最终残差更新占比；本轮不解释 channel gate、范数限幅、更新强度，也不据此讨论拒绝机制优劣。

## 7. 简短判断：哪些现象值得讨论 / 可能冗余 / 是否适合独立绘图

- **值得论文讨论**：
  - **A**：四个共享专家在两个数据集上呈现稳定槽位、彼此可区分的多阶有效系数模式（Semantic 仅 0/1 阶），适合作为 Fig. 3(a) 的候选数据；但只应描述为“多阶系数配置”，不能等同于完整非线性滤波器或频域分类。
  - **B**：存在上下文相关的专家使用偏好，Reddit-S 上下文比较的符号在三个 seed 上全部一致；Grocery 显示 Physical 偏 E4、Semantic 更分散且部分差异跨 seed 一致。适合 Fig. 3(b)，但 Grocery 部分 pairwise 差异与 seed 波动同量级，需展示逐 seed/误差条并避免“专业化/最优”措辞。
  - **C**：物理上下文 T-P/V-P 的逐节点加权系数有明显节点级离散与符号差异，适合作为 Fig. 3(c) 主图候选；Semantic 数据可保留审查/补充材料（高阶 NA），不强制新增子图。
  - **D**：Private→Collaborative 阶段的 E2 上升、E4 下降在全部 target/dataset/seed 上方向一致，TV 提供简洁幅度摘要；适合作为 Fig. 4(a) 数据。
  - **E**：数据集间来源偏好差异明显（Reddit-S same_node 主导 vs Grocery semantic_neighbor 偏多），但 Grocery 存在显著 seed 不稳定、`none` 很小；适合作为补充性 Fig. 4(b) 候选，正式绘图前建议由研究者审查逐 seed 波动后决定是否独立成图。
- **可能冗余 / 不建议堆叠**：
  - 本轮 frozen 数据中 `common_supported_validation` 与 `context_supported_validation` 完全相同（B/C 覆盖说明），`cross_active_validation` 与 `physical_supported_validation` 相同（D），`both_sources_available_validation` 与 `all_validation` 相同（E）；这些第二个 scope 保留在 CSV 以完整记录覆盖率，但绘图时不应重复展示同一份数值，可作为 scope 说明/补充。
  - C 的 Semantic 2/3 阶不可用（NA），不应绘制或解释为零系数；C 的完整四上下文数据保留，正文优先 T-P/V-P。
- **最终取舍与绘图均由研究者后续审查决定**；本轮未生成任何 Figure 3/4 图像或绘图脚本。

## 8. 技术限制、负性/中性发现与未执行任务

- **范围限制**：仅 Grocery、Reddit-S × 3 seeds × 固定 Validation split；不追加数据集/种子；不跨数据集混合节点池；不把节点数当作跨 seed 重复数。
- **Observer 修改**：仅在 `src/models/mrage.py` 增加 29 行 opt-in 只读 hook（plain attribute，非 Parameter/Buffer，`state_dict` 不变；关闭时无额外拷贝/计算；训练模式不记录；未改训练逻辑、参数初始化、RNG、返回接口）。模型其余设计与配置未修改；现有回归测试全部通过。
- **数值容差**：CUDA 上 `index_add_` 等核的非确定性使两次相同输入前向存在 ~`1e-6–3e-6` 的 FP32 差异（off/off baseline 实测最大约 `2.1e-6`），而 CPU 上 off/off 与 observer on/off 精确为 0；因此 parity 容差明确设为 `1e-5`，并逐单元记录 off/off baseline、head logits 差异、预测不一致数（0）、state_dict/parameter hash 不变；Validation Accuracy 重算误差 ≤`5.96e-8`。这不是实现误差掩盖：观测差异与纯 off/off 基线同量级。
- **Scope 覆盖巧合**：本数据所有节点支持齐全、`cross_nonzero` 全为 True、late 双来源全部可用，因此 fallback / unavailable source / 空 scope 路径在真实数据中没有正例；相应 mask/forced-None/空 scope 行为由单元测试单独验证。不能据此推断其他数据集或配置下的覆盖率。
- **负性/中性发现**：Grocery E 的来源权重大幅跨 seed 波动；Grocery B 部分上下文差异较小；C 的节点级 `weighted_alpha` 不等于实际信息贡献或性能增益；Private→Collaborative 的路由差异同时伴随协同一阶基变化，不具备显式 Router 输入的独立因果解释；E 的 `none` 权重很小但不为零且不是硬选择。
- **未执行任务**：未做 Router Shuffle、Modality/Relation Swap、局部一致性分组、专家输出距离、Basis-only/Router-only、额外消融、t-SNE、频谱、鲁棒性/敏感性/超参搜索、LP 机制分析；未绘图；未修改论文主表/正文或 Figure 1 实验；未重训任何模型；未执行 Test（test_evaluation_count = 0）。
- **来源与缺失**：6/6 单元齐全，无缺失 seed；未使用重训路径。历史 checkpoint 的 6 次 Test 记录来自原 benchmark，与本轮 0 次 Test 分开记录。
