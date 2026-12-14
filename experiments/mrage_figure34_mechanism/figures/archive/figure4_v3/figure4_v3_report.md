# MRAGE Figure 4 V3 修改与验收报告

## 设计与交付

当前分支：`codex/mrage-figure34-plotting`。V2 基准为 `5b5a0521b40d8b15dbbcff6e03588dd5a387f041`。本轮只重设计 Figure 4；Figure 3 图形、预览、审计数据、绘图函数及相关代码保持不变，captions.md 的 Figure 3 段落保持原样。V2 的 18 个相关文件逐字节保存在 `archive/figure4_v2/`，哈希清单为该目录的 archive_manifest.json。

当前 `figure4.pdf` / `figure4.svg` / `figure4.png` 为 V3，图幅 **7.1 × 3.2 inches**。PNG 为 **4260 × 1920，600 DPI**。采用 Times New Roman、STIX 数学字体、白底、低饱和色系，标题/数据集 9.5 pt、子区域标题与轴标签 8.5 pt、最低文字 7.5 pt。

## 复现命令

从仓库根目录运行：

```bash
python experiments/mrage_figure34_mechanism/figures/plot_figure4_v3.py
python experiments/mrage_figure34_mechanism/figures/qa_figure4_v3.py
```

第一条只生成 Figure 4 V3，并校验 Figure 3 受保护文件。第二条使用已有 PyMuPDF/Pillow 复核导出、几何数值并生成预览与 V2/V3 对比。主绘图继续使用已有 Matplotlib、NumPy、Pandas，无安装或新实验。

`plot_figure34.py` 和 `qa_figure34.py` 原样保留，为 Figure 3 与 Figure 4 V2 的既有复现代码；本轮请使用上面的 V3 单图命令。原 data_validation.json/export_qa_report.json 为 V2 执行证据；V3 独立证据为 `figure4_v3_data_validation.json`、`figure4_v3_export_qa.json` 及相应 execution/qa 日志。

## 视觉变化与取舍

- 两个主面板比例 1.1:1，Grocery 上、Reddit-S 下；每个主面板内并排设置 Text target / Visual target 区域，既明确目标模态，也给每个 seed 标签留足行距。
- (a) 16 条水平哑铃分别连接私有与协同阶段的真实专家均值。空心圆表示 Private，实心圆表示 Collaborative，统一图例；E2/E4 的线宽 2.4 pt，E1/E3 为 1.25 pt。保留四专家及全部 32 个端点。共享横轴 0–90%，最大端点约 80.47%，端点完整显示。接近零的两个圆点边缘会略超出轴框，现设置 clip_on=False；全部 32 个圆点均在页面内且真实坐标不变。根据实际渲染保留清爽的无数值/误差线版本。
- 专家色直接导入 Figure 3(b) 的 EXPERT_COLORS：E1 #BBC4CD、E2 #477BA7、E3 #4F9B91、E4 #CD904D，不另建配色定义。E1/E3 的小变化可能导致空心与实心点部分接近或重叠，其真实位置保留。
- (b) 每个目标模态有一条 Mean 粗柱和 seed 42/43/44 三条细柱。平均柱高 0.59，seed 柱高 0.28，平均柱与细柱间额外留空，形成层级。Mean 标签加粗；仅对均值中 ≥15% 的色段显示整数百分比，seed 不标百分比。
- 来源固定 Same-node→Semantic neighbor→None，颜色分别 #477BA7 / #CD904D / #B2B7BD，共享轴 0–100%。细柱不加白色描边，避免覆盖极小的 None 色段；没有人为扩张小段宽度。Mean/seed 通过柱高与左侧标签区分，来源图例统一置于底部。
- 相同 100 DPI 的 `qa/figure4_v2_v3_comparison.png` 保留 V2/V3 实际高度差；另外提供当前 PDF 彩色预览、710 px 阅读预览与灰度图。

## 数据与统计一致性

原始机制数据固定为 Grocery / Reddit-S，训练种子 42/43/44，Validation split seed 42。未修改 CSV、NPZ、统计结果、模型、主表或 Figure 3；未训练、推理或开展任何新实验。

(a) 仅读 figure4a_plot_data.csv 的 `cross_active_validation`，直接使用 private_mean_weight_mean_seed 和 collaborative_mean_weight_mean_seed ×100。另用 collaborative_routing_per_seed.csv 分别独立核对两个阶段的三 seed 均值和样本标准差；配对 delta/SD 继续保存在原始文件中。水平连接线显示阶段间变化，不作因果或性能收益解释。

(b) 仅读 figure4b_plot_data.csv 与 late_source_per_seed.csv 的 `all_validation`。按 source 字段明确映射，均值柱使用 mean_weight_mean_seed，逐 seed 柱使用各自 mean_weight，均直接 ×100。48 个色段（12 个均值段、36 个 seed 段）均经实际 Matplotlib 矩形宽度与左端点复核；权重和在原始浮点精度内为 1，没有二次归一化、舍入修补、seed 筛除或随机抖动。Grocery seed42 的来源波动完整保留。此处是 softmax 来源权重组成，不是硬选择频率。

## 实际验收

已实际执行绘图与 QA，并查看最终彩色 PDF 渲染、阅读尺寸、灰度和 V2/V3 等比例对照。E2 增加、E4 下降通过空心/实心端点与较粗连接线更直接；来源均值与逐 seed 分配可同时读取，两个数据集的主来源差异及 Grocery 的波动清楚呈现。此版视觉选择为 V3，最终论文排版可继续由研究者审阅。

- 14 个只读输入的哈希在绘图前后不变，且匹配上游验收 manifest。
- Figure 3 的 21 个受保护文件逐字节不变；Figure 3 图注段落相同；V2 归档 18/18 哈希通过。
- 16 条哑铃 / 32 个端点及 48 个来源色段，实际几何与 CSV 完整精度数据一致；三个 seed 齐全。
- PDF 字体嵌入，无 Type 3 字体、无栅格图像；SVG 保留可编辑文字、无栅格图像。文字在页内，重叠检查为 0；三格式图幅一致，PNG 600 DPI 校验通过。

本轮按用户授权推送当前绘图分支，不将图片插入论文。推送后另存本地远端提交及文件树核验记录。
