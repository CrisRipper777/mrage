# MRAGE Figure 3 / Figure 4 Mechanism Validation Report

本报告提供可复核的测试命令、结果、observer parity、数据校验、独立复算、manifest/hash 检查与验收门槛证据。最终数据对应 protocol hash `e9371d3f0bcf0b4d92392497d2280e169fdb223c47468b977e0ab10cb04068a1`。

## 1. 测试命令与结果

| 命令 | 结果 |
|---|---|
| `PYTHONPATH=. python -m pytest -q tests/test_mrage_figure34.py` | **9 passed**（约 3.5 s） |
| `PYTHONPATH=. python -m pytest -q tests` | **108 passed**（含原有回归测试；约 14 s） |

新增测试覆盖：

- 截断 L1 归一化、Semantic 2/3 阶 masked zero、Top-2 权重校验/均值聚合、signed routing-weighted alpha 矩阵乘法重算、TV 合法性与边界、linear 分位数与 Tukey 1.5×IQR whisker/离群计数、跨 seed 均值/样本标准差（ddof=1）、n=1/n=0/空 scope 行为；
- scope mask（common/context/physical/cross_active/both_sources）、global ID 唯一性/范围、observer 六次 filter + 两次 late 调用阶段映射、错误顺序/缺失调用拒绝、Late unavailable=0 与 forced None=1；
- 合成小 MRAGE 模型上 observer off/on 的最终表示、aux/info/unimodal logits、task head logits 一致性，state_dict/parameter hash 不变，observer 属性不进入 state_dict，训练模式不记录；
- resume 状态机：匹配跳过、协议/checkpoint 冲突拒绝且不覆盖、incomplete/missing 重跑、node_records hash 不匹配视为 incomplete、嵌套 `checkpoint.checkpoint_sha256` 布局支持；
- 从合成 NPZ 重算 analyze 主表行、signed weighted alpha、B/E 权重和为 1、Semantic 高阶 NA、scope counts 内部一致性。

## 2. Dry-run / Pilot / 正式运行命令

```bash
# 来源/数据/cache/model 校验（无训练、无 Test）；已完成状态下 6/6 existing_status=complete
PYTHONPATH=. python scripts/run_mrage_figure34.py \
  --datasets Grocery Reddit-S --seeds 42 43 44 --device cuda:0 --dry-run
# -> DRY RUN OK (exit 0)

# 正式采集（6 单元）
PYTHONPATH=. python scripts/run_mrage_figure34.py \
  --datasets Grocery Reddit-S --seeds 42 43 44 --device cuda:0 --resume

# 独立重算与验收（仅读归档 NPZ + 公开 metadata；并合并本地 run status/parity）
PYTHONPATH=. python scripts/analyze_mrage_figure34.py

# 独立 numpy/csv 复算（不导入 analyze 函数；结果保存在服务器 outputs/.../independent_recompute.txt）
# 结果见下方第 5 节
```

运行证据记录：

- Dry-run（最终代码）：`planned_units=6`，六个单元 `source=validation_reference_reused`、`config_matches_snapshot=True`、semantic cache identity 校验通过、strict state_dict 加载 `state_dict_keys=79` / `parameters=920011`、`existing_status=complete`，`DRY RUN OK`（exit 0）。
- 正式采集：`collected=6 skipped=0 failed=0`，耗时 6.9 s（每单元约 0.8–1.8 s）；随后一次 `--resume` 验证调用为 `collected=0 skipped=6 failed=0`（全部安全跳过，证明 resume 对 completed units 生效且不覆盖）；run log 总时长约 7.03 s。
- 早期 pilot 调整（均归档于服务器 `outputs/`，不进入最终结果）：首次 pilot 因 FP32 CUDA 非确定性触发 `1e-6` parity 容差失败；增加 off/off baseline 后将冻结容差设为 `1e-5`；随后修正分析端 TV 的 FP32 浮点容差并补齐测试与 resume 嵌套字段测试；最终 6 个单元全部在最终代码/协议下重新采集。最终 `code_tree_sha256` 在全部 6 个 result 与 manifest 中一致（`3dd7395b...` 前缀；manifest 记录完整 hash）。
- 未训练任何模型（retrained=0），未执行 Test。

## 3. Observer parity 与模型不变性（逐单元）

每个单元执行 observer-off、observer-off-repeat（baseline）、observer-on 三次前向；容差 `1e-5`（FP32）。CPU 诊断确认 observer off/on 精确为 `0.0`；CUDA 差异来自 `index_add_` 等核的固有非确定性，off/off baseline 与 off/on 差异同量级。

| Dataset | Seed | parity max_abs_diff | max_abs_diff_z | off/off baseline z | tolerance | head logits 差异 (最大) | 预测不一致数 | state/param hash 不变 | val_acc 重算误差 | filter/late 调用 | max coef diff from theta |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| Grocery | 42 | 2.861e-06 | 1.431e-06 | 1.669e-06 | 1e-05 | 2.861e-06 | 0 | True/True | 0.0 | 6/2 | 0.0 |
| Grocery | 43 | 2.861e-06 | 1.907e-06 | 1.669e-06 | 1e-05 | 2.861e-06 | 0 | True/True | 5.960e-08 | 6/2 | 0.0 |
| Grocery | 44 | 4.768e-06 | 1.907e-06 | 1.669e-06 | 1e-05 | 4.768e-06 | 0 | True/True | 0.0 | 6/2 | 5.960e-08 |
| Reddit-S | 42 | 2.861e-06 | 1.192e-06 | 1.431e-06 | 1e-05 | 2.861e-06 | 0 | True/True | 0.0 | 6/2 | 2.980e-08 |
| Reddit-S | 43 | 2.861e-06 | 1.311e-06 | 1.192e-06 | 1e-05 | 2.861e-06 | 0 | True/True | 0.0 | 6/2 | 0.0 |
| Reddit-S | 44 | 2.861e-06 | 1.192e-06 | 1.192e-06 | 1e-05 | 2.861e-06 | 0 | True/True | 0.0 | 6/2 | 0.0 |

- 所有单元重算 Validation Accuracy 与 checkpoint 记录值最大绝对误差 `5.96e-08`；重算 Macro-F1 亦一致。
- `state_dict_hash`、`parameter_hash` 在 observer 使用前后逐单元相同；参数数量 920,011 不变；observer 为普通属性，不在 `state_dict` 中。
- `src/models/mrage.py` 相对 base 仅有 29 行新增（opt-in 只读 hook 与该属性）；无参数/buffer/训练逻辑/RNG/返回接口变化；现有 99 项旧测试 + 9 项新测试全部通过。
- 六个单元均通过 checkpoint/config/split/semantic-cache 身份校验，`config_matches_snapshot=True`；config hash 与 `full_configs` 参考一致（仅 `model.name` mrage vs mrage_ablation 与 runtime 字段差异）。

## 4. 真实数据数值校验（来自归档 NPZ）

`analyze_mrage_figure34.py` 对 6 个 `node_records/*.npz` 做独立结构/数值校验，结果（`manifest.json` -> `record_validation`）：

- 单元：`units_present=6`，`units_passed=6`，`all_passed=true`；
- node_id：每个单元唯一、非负、count = Validation 节点数（Grocery 3415，Reddit-S 3179）；上下文 6 个顺序固定，target modalities 2 个顺序固定；
- route weights：finite、非负、行和误差最大 `8.848e-08`；Top-2 selected IDs distinct；unselected weight 最大绝对值 `0.0`；selected sum error ≤ `8.848e-08`；
- Late source weights：行和误差最大 `1.386e-07`；不支持来源权重最大 `0.0`；forced None 最大误差 `0.0`；
- Alpha：由 theta 重算最大差 `0.0`（同精度 FP32 公式；numpy float64 独立参考差 `6.006e-08`）；Semantic 高阶 masked zero 全部为 0 且 `order_available=false`；
- C weighted alpha：与 `route_weights @ effective_alpha` 重算最大差 `6.223e-08`；无二次归一化/绝对值；Semantic 高阶在 per-seed/summary/plot-ready 中为 NA；
- Scope 复核：`scope_counts.csv` 共 84 行，所有 `coverage_ratio = n_nodes / n_validation` 精确一致；D 行 cross_nonzero + fallback = scope n；E 行 both + semantic_only + self_only + neither = N_val 且 forced_none = neither；本数据 6 单元所有 Validation 节点 support 覆盖率 1.0、cross_nonzero 覆盖率 1.0、fallback=0（cross_active 与 physical_supported 相同）、late 双来源 both 计数 = N_val、forced_none=0（all_validation 与 both_sources_available 相同）；这些覆盖巧合在报告中如实说明，空 scope/forced None 路径由单元测试覆盖。
- 写入 CSV 摘要/绘图数据复读校验（`manifest.json` -> `written_csv_verification`）：A/B/C/D-routing/D-TV/E 全部 `true`，`written_csvs` 中所有分组均值/样本标准差（ddof=1）与 per-seed 行重算一致（差 ≤1e-10）；scope counts 校验 `true`。
- CSV 行数与结构：`run_status.csv` 6 行；`scope_counts.csv` 84 行；19 个 CSV 与 6 个 NPZ 必选文件齐全且非空；无图片/PDF/SVG 文件（`plot_files_present=[]`）；无 placeholder/填充值。

## 5. 独立重算（不导入 analyze 函数，numpy/csv 直接读 NPZ 与 CSV）

脚本仅读取 `data/node_records/*.npz` 与 `data/*.csv`，独立按定义重算并比较（服务器输出文件 `outputs/mrage_figure34_mechanism/independent_recompute.txt`）：

```
Independent recomputation from archived NPZ (numpy/csv only; no analyzer imports)
records: 6
A: max alpha-formula diff=6.006e-08; theta summary max diff=5.960e-08; alpha summary max diff=5.960e-08
B: per-seed max diff=0.000e+00; summary max diff=0.000e+00; max |sum mean_w-1|=1.616e-09
C: weighted_alpha matmul max diff=6.223e-08; per-seed stats max diff=0.000e+00; seed summary max diff=0.000e+00
D: per-seed weight max diff=0.000e+00; TV max diff=2.709e-10; summary max diff=0.000e+00
E: per-seed max diff=0.000e+00; summary max diff=0.000e+00; max |sum mean_w-1|=1.238e-09
Scope counts: rows=84, all ratios consistent with archived NPZ N
Manifest data file hashes verified: 25/25 ok; bad=[]
```

- `analyze_mrage_figure34.py` 仅从 NPZ + 冻结 metadata 重算所有统计与 plot-ready CSV；重复运行两次后 `data/` 全部文件 SHA256 完全一致（确定性复算通过）。
- 重算误差容差说明：float32 存储/计算与 float64 参考的公式差约 `6e-8`（alpha / weighted alpha），TV 的 float32 行和偏差通过 clip 到 [0,1] 处理（原始超出量约 `6e-8`，在 FP32 容差内）；未使用宽松容差掩盖错误。

## 6. Manifest / Hash 检查

- `manifest.json` 记录：protocol version/hash、base branch/commit、experiment branch、code_version（git head + code_tree_sha256 + 文件级 hash）、dataset/feature/split/cache identity、checkpoint 来源与 SHA256、resolved config hash、公开配置快照、运行命令/时间/环境、单元状态、`test_evaluation_count=0`、`historical_checkpoint_test_evaluation_count=6`、验收布尔项、data/artifact 文件 SHA256。
- 不包含绝对服务器路径、令牌或凭据；checkpoint 路径为仓库相对路径（服务器本地 `outputs/` 未入库）。
- 独立检查确认 `data_files_sha256` 25/25 匹配；最终提交前对 `artifact_files_sha256`（config、checkpoint_sources、README、mechanism_report、validation_report、2 个 config snapshot）全部重新计算匹配（manifest 自身不哈希自身以避免循环）。
- 未提交 checkpoint、缓存、特征、原始数据、完整运行日志或图片。

## 7. 完成门槛检查（任务书 §8）

| 验收条件 | 状态 | 证据 |
|---|---|---|
| 2 数据集 × 3 seed 计划矩阵、来源、状态齐全 | PASS | 6/6 complete；`run_status.csv`、`manifest.json` unit_counts |
| 六个真实 filter 上下文、两个 Late 目标齐全；node ID 唯一对齐；validation mask/scope 有效可复算 | PASS | `validate_node_record` 6/6；`scope_counts.csv` 84 行独立重算；node_id 唯一/范围通过 |
| 有效权重 finite、非负、和≈1；Top-2 仅实际选中 ID，未选权重 0 | PASS | max route sum err `8.848e-08`；unselected max abs `0.0`；selected sum err ≤ `8.848e-08` |
| alpha 与源码公式一致、Semantic 2/3 mask 正确、共享 bank 一致；C signed weighted alpha 与矩阵乘法一致 | PASS | alpha formula diff 0（FP32）/ `6.006e-08`（f64 独立）；coefficients vs theta max `5.96e-08`；weighted alpha max diff `6.223e-08` |
| D 配对同节点、cross_nonzero 与 fallback 条件一致；TV 合法；E 不可用来源 0、forced None=1；空 scope 输出 NA | PASS | D 使用同一 mask；cross_active coverage 1.0/fallback 0；TV range checked；late unsupported 0/forced None error 0；空 scope/forced None 单测通过（真实数据无该情况，已如实报告） |
| seed 均值/ddof=1、scope 计数、分位数、plot-ready 可从归档原始数据重算并通过精度检查 | PASS | `written_csv_verification` 全 true；独立 numpy 复算 summary/plot max diff 0；重复 analyze 输出哈希一致 |
| observer on/off 预测/表示一致；无模型训练逻辑改变；Test 评估 0；Figure 1、正式表格、checkpoint/cache 未被修改 | PASS | 逐单元 parity 表；state/param hash 不变；`test_evaluation_count=0`；`git diff` base 检查 existing Figure1/Table4/other experiments/configs 无改动（仅新增本任务文件与 29 行 opt-in hook） |
| manifest 文件 hash 验证通过；仅真实数据、无占位/手填、无正式或草稿绘图 | PASS | `data_files_sha256` 25/25 及 artifact 复算通过；`plot_files_present=[]`；必需文件齐全非空；所有统计来自 NPZ 重算 |

## 8. 残留限制 / 备注

- 六单元全部复用已有 validation-only benchmark checkpoint（`validation_reference_reused`），没有重训路径；不声称与 Table 2 同一训练批次，不修改 Table 2。
- 历史 benchmark 的 6 次 Test 记录与本轮 0 次 Test 严格分开记录。
- CUDA FP32 非确定性导致同输入重复前向存在约 `1e-6–5e-6` 差异（在冻结 `1e-5` 容差内），CPU 上精确为 0；所有节点级权重/系数 checksum 与统计复算在容差内一致。
- 真实数据中 support/cross_nonzero/late 可用性全部为满覆盖，因此第二 scope 与主 scope 数值相同；这属于真实观察，未做人为筛选或填补。
- 未生成任何 Figure 3/4 图像或绘图脚本；最终子图取舍待研究者审查数据后决定。
