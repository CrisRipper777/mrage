> 当前正式版本为 Figure 4 V4，默认 plot_figure34.py 已指向最新均值简化版；Figure 3 保持不变。请参阅 [V4 报告](figure4_v4_report.md)。以下为历史记录。

> 当前正式版本为 Figure 4 V3.1，默认 plot_figure34.py 已转发到新版；Figure 3 保持不变。请参阅 [V3.1 修改与入口报告](figure4_v31_report.md)。以下为历史绘图记录。

> 当前版本：Figure 3 保持 V2 不变；Figure 4 已重新设计为 V3，详见 [Figure 4 V3 报告](figure4_v3_report.md) 与单图复现命令。以下为原 V2 绘图记录，完整备份同时保存在 archive/figure4_v2/。

# MRAGE Figure 3 / Figure 4 — v2 绘图报告

本轮为视觉优化。研究者已认可 v1 的科学内容；数据、seed、scope、统计定义及五个面板类型保持不变。未训练、推理或开展新实验，未修改模型、实验原始 CSV 或论文主表。

## 版本与复现

当前绘图分支：`codex/mrage-figure34-plotting`；v1 基准提交：`ff6c12c1d5e9dc20839e70fb9f7b1a6f5c1dd8a9`。原始机制分析提交：`dcb13c6376320434a8a0d19c709ec1d7561ebf61`。本地为文件快照，使用连接的 GitHub 工具提交，按预期 head 非强制更新。

`archive/v1/` 原样保存 v1 的 30 个文件，`archive_manifest.json` 记录其 SHA256。根目录的 `figure3.*`、`figure4.*` 为最终 v2；`qa/*_v1_v2_comparison.png` 使用相同 100 DPI 并排展示，保留实际高度差。

从仓库根目录运行：

```bash
python experiments/mrage_figure34_mechanism/figures/plot_figure34.py
python experiments/mrage_figure34_mechanism/figures/qa_figure34.py
```

第二条为可选导出/比较检查，使用已安装的 PyMuPDF、Pillow。主绘图仅使用 Matplotlib、NumPy、Pandas，无环境安装。

## 视觉调整及取舍

- Figure 3：7.1 × 3.4 in（原 3.65，高度减少约 6.8%）。面板比例 1.05:1:1.35，略增加 (c) 的宽度，压缩行间与页脚留白。
- 3(a)：保留 [-0.8,0.8] 蓝橙色域、48 个真实有符号系数与两位小数；增加细灰关系分组线及 k=0 等阶数刻度。Semantic 高阶仍为不可用，不画为零。
- 3(b)：E1 调浅为 #BBC4CD；E1→E4 顺序和 ≥12% 的整数百分比标注规则不变，不重新归一化或修正舍入和。
- 3(c)：采用 v2 point-range 样式。Q05–Q95 为带小端帽的细线；Q25–Q75 为透明度 0.24 的模态色矩形、配不透明边框；Text/Visual 中位数为空心圆/菱形。图例使用对应形状及端帽。共享轴 [-0.4,0.6]，间隔 0.2，保留灰色零虚线；真实显示范围 [-0.251724,0.495404] 完整位于轴内。
- Figure 4：7.1 × 2.8 in（原 3.1，高度减少约 9.7%）。收紧标题和绘图区间距，两组页脚图例按视觉中心对齐。
- 4(a)：零线减为 0.55 pt 深灰、alpha=0.85，保留 [-50,50] pp 与配对 SD。压缩版中继续不添加可选数值标签，避免与误差线竞争。
- 4(b)：改为 Text target / Visual target；散点 clip_on=False。36 个点的纵坐标不变，其中 6 个近零点的边缘超出轴框但仍在页面内，现可完整显示；保留 Grocery 的真实波动。
- Times New Roman、STIX mathtext、白底和其余配色保持一致。标题/数据集 9.5 pt，轴标签 8.5 pt，最低刻度/标注 7.5 pt；未缩小字体。captions.md 从 240 词精简为 119 词，保留必要统计定义，移除实现与协议细节。

## 完整统计口径

固定 Grocery / Reddit-S，training seeds 42/43/44，Validation split seed 42。所有输入直接读 CSV 完整精度，10 个 CSV 和 3 个报告均匹配原 manifest 的 SHA256；连同 manifest 共 14 个只读输入绘图前后不变。

| 面板 | 输入、scope 和统计量 |
|---|---|
| 3(a) | figure3a_plot_data.csv 的 effective_alpha_mean_seed；与 expert_coefficients_per_seed.csv 的三 seed 均值/样本 SD 独立核对；只绘制 available=True 的 Physical 0–3 阶、Semantic 0–1 阶 |
| 3(b) | figure3b_plot_data.csv，common_supported_validation；mean_weight_mean_seed ×100；与 private_routing_per_seed.csv 核对；每组权重和距 1 最大误差约 4.57e-10 |
| 3(c) | figure3c_plot_data.csv，common_supported_validation，T-P/V-P、Physical、order_available=True、阶数 0–3；每个 seed 的 q05/q25/median/q75/q95 各自等权平均，48 条 seed 记录得到 16 组区间；无节点合并、KDE、普通 Tukey boxplot 重算、CI 或跨 seed SD 替换 |
| 4(a) | figure4a_plot_data.csv，cross_active_validation；delta_mean_seed ×100，delta_std_seed ×100；用 collaborative_routing_per_seed.csv 的同 seed collaborative-private 配对差核对，SD 为 ddof=1；不相加两个阶段 SD；均值±SD 范围约 [-38.29731,45.92742] pp |
| 4(b) | figure4b_plot_data.csv + late_source_per_seed.csv，all_validation；按 source 明确映射 same_node / semantic_neighbor / none，均值及逐 seed 值 ×100；12 柱、36 点；仅固定横向错位，无纵向抖动或额外误差线；softmax 权重不是硬选择频次 |

## 验收与视觉选择

`export_qa_report.json` 确认：30 个 v1 文件哈希不变；六个面板显示值审计 CSV 与 v1 逐字节相同；统计读取、聚合及校验函数 AST 不变；36 个 seed 点的纵坐标与 CSV 一致。原始数据、节点分位数和 SD 未重新估计。

实际打开最终彩色 PDF、阅读尺寸预览、灰度图及 v1/v2 对比。选择 v2：区间矩形与空心形状在阅读尺寸下更易识别，灰度时圆/菱形仍可区分；布局更紧凑，未降低字号。所有 PDF 文本边界在页内、重叠检查为 0；字体嵌入，无 Type 3 或栅格对象；SVG 保留可编辑文字。PNG 为 600 DPI，Figure 3 为 4260×2040，Figure 4 为 4260×1680；三格式图幅一致。

本轮不重新运行完整机制实验验收体系。完整实验定义继续见上游机制报告；v1 长版绘图报告保留在 archive/v1/plotting_report.md。v2 按用户明确授权提交并推送，未插入论文；最终排版视觉仍可由研究者审阅。
