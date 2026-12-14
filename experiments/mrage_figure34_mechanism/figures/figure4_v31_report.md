# MRAGE Figure 4 V3.1 布局与验收报告

## 当前结果

正式 Figure 4 为 V3.1：**7.1 × 3.7 in**，四个绘图区（V3 为八个），左右面板宽度 1:1，Grocery 上、Reddit-S 下。对应数据集的左右绘图区严格对齐。Times New Roman、白底和原配色保留，标题 9.5 pt、轴标签 8.5 pt、最低标注/刻度 7.5 pt。PNG 为 **4260 × 2220，600 DPI**，PDF/SVG 保持矢量。

V3 基准提交：`1f534554687d15954be5f01c6e0c6d63719d7f40`。V3 的 22 个图形、脚本、图注及检查文件原样保存在 `archive/figure4_v3/`，含 SHA256 清单。本轮无新实验、模型训练、推理或原始数据修改。

## 视觉调整

- (a) 每个数据集只有一个共享坐标轴，四个专家各有一组上下 T/V 哑铃，专家名只显示一次。T/V 直接写在各条左侧，无额外模态图例。Private 为空心圆（4.5 pt），Collaborative 为实心菱形（3.6 pt）；真实端点未移动。E2/E4 线宽 2.1 pt，E1/E3 为 1.1 pt，专家色直接导入 Figure 3(b)。组间使用浅灰细分隔线。
- 两个数据集共享 0–100% 轴及 0/25/50/75/100 刻度。保持端点 clip_on=False，检查所有标记仍在页内。对接近的端点通过形状、尺寸区分。未添加可选 delta 标签，避免八条哑铃的端点、连接线和标注相互争夺空间。
- (b) Text 与 Visual 上下排列，共享完整横轴。均值主柱高 0.55，seed 微型条高 0.15，厚度比 **3.67:1**；主柱与辅助条之间留空，seed 间距小于 V3。去掉重复 Mean 标签，Text/Visual 与主柱直接对齐，42/43/44 标记紧邻各 seed 条。
- 来源固定 Same-node→Semantic neighbor→None，配色 #477BA7 / #CD904D / #B2B7BD；均值段 ≥10% 时独立四舍五入为整数百分比，seed 不标百分比。几何长度始终使用完整精度原始权重；小段未扩宽、未补零、未重新归一化。
- 删除四个模态子区域标题及重复坐标轴，每个面板只保留一组底部轴标题和统一图例；上行不重复显示横轴数字。图高增加用于有效数据区域和行标签，未缩小字体。Figure 3 图注段落保持不变。

## 数据核验

沿用 `figure4a_plot_data.csv` 的 cross_active_validation，以 private_mean_weight_mean_seed / collaborative_mean_weight_mean_seed ×100 直接绘制。沿用 `figure4b_plot_data.csv`、`late_source_per_seed.csv` 的 all_validation，以均值及三个 seed 的真实权重 ×100 绘制；保留 Grocery seed42。训练种子仍为 42/43/44。

实际 Matplotlib 几何检查覆盖 16 条哑铃、32 个端点、48 个来源段。按 dataset/target/expert 或 source/seed 键排序后，显示值与 V3 完整精度审计表完全一致；读取旧审计 CSV 使用 round-trip 浮点解析，避免文本往返的最后一位误差。所有权重和只做浮点一致性验证，没有二次归一化或为凑 100% 改数。

14 个只读输入的 SHA256 在执行前后不变。Figure 3 的 21 个图形/审计等受保护文件逐字节不变；make_figure3、数据读取与统计校验、字体设置函数 AST 均与 V3 相同。共享脚本仅改变默认入口与历史输出路径，Figure 3 绘图函数和现有输出均未修改。

## 正式入口与历史复现

当前正式入口（两条任选其一，均只生成 Figure 4 V3.1）：

```bash
python experiments/mrage_figure34_mechanism/figures/plot_figure34.py
python experiments/mrage_figure34_mechanism/figures/plot_figure4_v31.py
```

检查与生成对照预览：

```bash
python experiments/mrage_figure34_mechanism/figures/qa_figure4_v31.py
```

历史入口已实际执行验证，输出与正式目录隔离：

```bash
# 写入 figures/historical/figure34_v2_reproduction/
python experiments/mrage_figure34_mechanism/figures/plot_figure34.py --historical-v2
# 写入 figures/historical/figure4_v3_reproduction/
python experiments/mrage_figure34_mechanism/figures/plot_figure4_v3.py
```

V2 历史入口拒绝把 output-dir 设置为正式 figures 目录。历史测试后的正式 Figure 3 哈希和 V3.1 PNG 哈希保持不变。相关成功输出保存在 `figure4_v31_default_entry_log.txt`、`figure4_v31_historical_v2_log.txt`、`figure4_v31_historical_v3_log.txt`。历史测试生成的临时复现图不纳入本轮提交或复现包，已归档版本作为正式对照。

## 导出与视觉选择

已实际查看最终 PDF 彩色渲染、710 px 阅读预览、灰度图和等像素密度 V3/V3.1 对照（qa/figure4_v3_v31_comparison.png）。选择 V3.1：有效横向空间明显增加，同专家 T/V 上下对照更直接，空心圆与实心菱形更容易区分；右侧粗主柱形成视觉重点，Grocery 逐 seed 波动仍可读取。无需通过缩小字号压缩布局。

PDF 字体嵌入、无 Type 3 或栅格对象，SVG 保留可编辑文字且无栅格图像；三格式图幅一致。所有文本在页内，文本框重叠数为 0。最低字号 7.5 pt，PNG 600 DPI 验证通过。机器可读证据为 `figure4_v31_data_validation.json`、`figure4_v31_export_qa.json`；数值审计为 `figure4_v31_audit/`。

图注保留 Private/Collaborative 物理传播阶段的准确含义，T/V 表示目标模态，来源权重为 softmax 分配。描述阶段间变化，不解释为独立因果效应或性能收益。本轮按用户授权推送当前分支，不插入论文。
