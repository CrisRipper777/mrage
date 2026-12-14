# MRAGE Figure 4 V4 最终简化报告

## 当前交付与视觉选择

Figure 4 正式版本为 V4：**7.1 × 3.2 inches**，左右宽度 1.2:1，四个共享绘图区，Grocery 上、Reddit-S 下，左右同一数据集行严格对齐。Times New Roman、STIX mathtext、白底和原学术配色保持一致。标题/数据集 9.5 pt，轴标签 8.5 pt，最低文字 7.5 pt，没有为缩小版面降低字号。

V3.1 基准提交为 `7d137fffca594973cf5c72d91ad57395db02d067`，其 25 个相关文件原样保存在 `archive/figure4_v31/`，附 SHA256 清单。已查看 V4 彩色 PDF、710 px 阅读预览、灰度图和相同 100 DPI 的 V3.1/V4 对照（qa/figure4_v31_v4_comparison.png）；选择 V4 作为本轮正式结果。

## 修改

- (b) 删除全部 seed 42/43/44 的辅助条带和文字标签，只保留两数据集 × Text/Visual 的四条 100% 均值堆叠柱。柱高设为 0.8，使均值成为清晰主体；每行两柱相对于绘图区中点对称居中。
- 横轴标题改为 **Mean source weight (%)**。来源顺序固定 Same-node→Semantic neighbor→None，配色仍为 #477BA7 / #CD904D / #B2B7BD。均值中 ≥10% 的主要色段独立四舍五入标注整数百分比，小段不强制标注；实际宽度使用原始完整精度值，没有扩张小段或为凑 100% 改数。
- (a) 保留全部四专家、十六条 T/V 哑铃、直接 T/V 标签及共享 0–100% 轴。Private 为空心圆，Collaborative 为实心菱形，E2/E4 连接线略粗；端点真实坐标不变，标记不被轴框裁切。E1 主色仍为 #BBC4CD，仅边框改为略深的同色系 #8E9CAA，以提高小尺寸辨识度；其余专家配色直接沿用 Figure 3(b)。
- 图高由 3.7 减至 3.2 inches，左侧略增宽。T/V 的字体和标记大小保持不变，实际渲染未发生文字重叠。没有增加数值标注、误差线、散点或其他统计图。
- Figure 4 图注采用研究者提供的简化版本，不再提及 thin strips / individual seed allocations；Figure 3 图注段落原样保留。

## 数据一致性

输入仍为已验收的 Grocery / Reddit-S，训练种子 42/43/44，Validation split seed 42。

(a) 读取 figure4a_plot_data.csv 的 cross_active_validation，直接使用 private_mean_weight_mean_seed 和 collaborative_mean_weight_mean_seed ×100，保留 16 条哑铃的 32 个真实端点。V4 几何与 V3.1 审计表按 dataset/target/expert 键核对完全一致。

(b) 直接使用 figure4b_plot_data.csv 的 all_validation / mean_weight_mean_seed ×100，只绘制四个三 seed 等权均值。12 个 Matplotlib 矩形的宽度、左端点和来源映射均与原 CSV 以及 V3.1 均值记录一致，四个 None 来源均保留且宽度为真实值。读取 late_source_per_seed.csv 仅用于核验每个均值均由 42/43/44 三个 seed 等权计算，没有从均值计算中移除 seed42，也没有二次归一化。

删除的是正文辅助图形，逐 seed CSV、NPZ、实验报告及已归档图片均保留，未删除或修改原始实验记录。14 个只读输入在绘图前后 SHA256 不变；未训练、推理、开展新实验或修改论文主表。

Figure 3 的 21 个受保护图形/审计等文件逐字节不变；make_figure3、数据读取、聚合校验与字体设置函数 AST 和原版相同。共享脚本只改变正式入口目标，Figure 3 的绘图函数与输出没有改动。

## 复现与入口检查

从仓库根目录运行任一正式入口（只生成 Figure 4 V4）：

```bash
python experiments/mrage_figure34_mechanism/figures/plot_figure34.py
python experiments/mrage_figure34_mechanism/figures/plot_figure4_v4.py
```

数值、导出及对照检查：

```bash
python experiments/mrage_figure34_mechanism/figures/qa_figure4_v4.py
```

历史 V3.1 默认写入隔离目录 figures/historical/figure4_v31_reproduction/，并拒绝将 output-dir 设为正式 figures 目录：

```bash
python experiments/mrage_figure34_mechanism/figures/plot_figure4_v31.py
```

已实际运行默认入口和历史 V3.1 入口，后者执行后正式 V4 PNG 以及 Figure 3 哈希保持不变。此前 V2/V3 的历史输出隔离规则保持不变。日志保存为 figure4_v4_default_entry_log.txt、figure4_v4_historical_v31_log.txt。历史测试生成的临时复现图不纳入本次提交和复现包。

## 验收结果

- 四个绘图区；16 条哑铃、32 个端点；4 条均值柱、12 个来源段；没有 seed 条带或 seed 文字标签。
- 均值的三个 seed 参与情况复核通过，None 未遗漏，原始文件哈希不变。
- V3.1 归档 25/25 哈希通过，Figure 3 受保护文件及图注段落不变。
- PDF 为单页，常规/粗体字体嵌入，无 Type 3 或栅格对象；SVG 保留可编辑文字且没有栅格图像；PNG 为 4260×1920、600 DPI，三格式图幅一致。
- 最低字号 7.5 pt，全部文字位于页面内，文本框重叠数为 0；灰度及实际宽度预览已检查，主要分配与 T/V 变化可读。

证据文件：figure4_v4_data_validation.json、figure4_v4_export_qa.json、figure4_v4_audit/ 及执行/QA 日志。本轮按授权推送当前分支，不插入论文。
