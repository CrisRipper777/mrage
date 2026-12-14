# MRAGE Figure 3 / Figure 4 绘图交付报告

## 交付状态与来源

正式 Figure 3、Figure 4 已从真实 CSV 实际生成，并完成数值一致性、矢量导出和视觉检查。最终图形待研究者审查。未将图片插入论文，未运行模型、训练、推理、新实验或完整机制验收体系，未修改实验 CSV、统计报告、模型代码或主表。研究者随后明确授权创建绘图分支、提交和推送；图形的最终论文插入认可仍单独保留为待审。

固定来源：`CrisRipper777/mrage`，提交 `dcb13c6376320434a8a0d19c709ec1d7561ebf61`，实验分支 `codex/mrage-figure34-mechanism`。Grocery / Reddit-S × training seeds 42 / 43 / 44；split seed 42。

**实际远端绘图分支：`codex/mrage-figure34-plotting`。** 通过已连接的 GitHub 工具从指定验收提交建立。提交采用原始完整 base tree，仅新增绘图交付文件和来源清单，更新分支时校验预期 head 且不使用 force。本地 `D:/yhf/小论文/mrage` 是此前 Figure 1 的文件快照，不是 Git checkout。`git ls-remote` 连接 GitHub 失败，无法在当前环境从原提交建立忠实的 Git 分支。改用平台已连接的 GitHub 文件工具，固定在上述提交读取必需文件；本地逐字节重建并验证全部 14 个文件的 Git blob SHA，同时验证实验 manifest 中的 SHA256。来源清单为实验目录的 `source_snapshot.json`。本交付保留文件快照，不伪造本地 Git 历史；远端分支的父提交、完整树差异与新增 blob SHA 在发布后复核。

## 复现

从仓库根目录（本次为 `D:/yhf/小论文/mrage`）执行：

```bash
python experiments/mrage_figure34_mechanism/figures/plot_figure34.py
```

已有环境中使用 Python、Matplotlib、NumPy、Pandas，无新增依赖或环境安装。绘图脚本以自身路径定位数据，可在其他工作目录运行。文件缺失、哈希不符、seed 缺失、键映射错误、统计不一致或轴范围裁切时会报错。

可选导出复核（使用本环境已有的 PyMuPDF 和 Pillow）：

```bash
python experiments/mrage_figure34_mechanism/figures/qa_figure34.py
```

实际环境版本、字体路径和源脚本 SHA256 见 `data_validation.json`。`execution_log.txt`、`export_qa_log.txt` 保留本次成功执行输出。

## 图形与样式

| 项目 | Figure 3 | Figure 4 |
|---|---|---|
| 尺寸 | 7.1 × 3.65 inches | 7.1 × 3.1 inches |
| PNG | 4260 × 2190 px，600 DPI | 4260 × 1860 px，600 DPI |
| 字体 | Times New Roman，STIX mathtext | Times New Roman，STIX mathtext |
| 字号 | 标题/数据集 9.5 pt；轴标签 8.5 pt；刻度/标注最低 7.5 pt；常规图例 8 pt | 同左 |
| 格式 | `figure3.pdf` / `.svg` / `.png` | `figure4.pdf` / `.svg` / `.png` |

主要颜色：Text 蓝 `#477BA7`，Visual 橙 `#CD904D`；E1 灰蓝 `#9CA9B8`、E2 蓝 `#477BA7`、E3 青 `#4F9B91`、E4 橙 `#CD904D`。来源依次为 Same-node 蓝、Semantic neighbor 橙、None 灰 `#B2B7BD`。热图使用负系数橙 `#CA8744` → off-white `#FAFAF7` → 正系数蓝 `#34698F`，固定范围 [-0.8, 0.8]；颜色表达正负而非专家身份。

## 数据读取与统计核对

已阅读 `README.md`、`mechanism_report.md`、`validation_report.md`、`manifest.json`。所有绘图几何直接读取 CSV 完整精度值，报告中舍入数字未录入代码。`data_validation.json` 为实际执行的机器可读记录；`audit/` 保存各面板实际显示的完整精度值表，作为派生审计文件，不覆盖原数据。

| 面板 | 实际输入与处理 | 核对结果 |
|---|---|---|
| 3(a) | `figure3a_plot_data.csv`；64 条记录，48 个可用系数单元格 | 全部可用均值/SD 与 `expert_coefficients_per_seed.csv` 的三 seed 统计一致；16 条 Semantic 高阶记录为 NA 且不绘制；保留符号、无绝对值或再次归一化 |
| 3(b) | `figure3b_plot_data.csv`，仅 `common_supported_validation`，32 段 | 与 `private_routing_per_seed.csv` 一致；各柱权重和距 1 最大误差约 4.57e-10；直接乘 100，无二次归一化；专家固定 E1→E4；只标注 ≥12% 的段 |
| 3(c) | `figure3c_plot_data.csv`；主 scope、Physical、T-P/V-P、可用阶数 0–3，共 48 个 seed 记录 | 每个分位数分别等权平均，得到 16 组区间；逐 seed 和平均后的分位数顺序均正确；不合并节点，不连接阶数中位数，不做 KDE；细线 Q05–Q95、粗线 Q25–Q75、点为中位数 |
| 4(a) | `figure4a_plot_data.csv`，仅 `cross_active_validation`，16 根柱 | 直接使用 `delta_mean_seed` / `delta_std_seed` ×100；用 `collaborative_routing_per_seed.csv` 按 seed 配对 private/collaborative 独立核对，均值及样本 SD(ddof=1) 一致；未相加两个阶段的 SD |
| 4(b) | `figure4b_plot_data.csv` + `late_source_per_seed.csv`，仅 `all_validation` | 12 个来源均值柱、36 个真实 seed 点；按 source 名称明确映射，不依赖原文件顺序；每根柱均等于对应三个 seed 的实际算术均值；无 SD 误差条、无纵向抖动、无堆叠或硬选择频次解释 |

3(c) 逐 seed Q05/Q95 的真实极值约 [-0.253532, 0.496498]；实际绘制的 seed 平均分位数约 [-0.251724, 0.495404]，两数据集共享 [-0.6, 0.6]。这些区间为节点分布分位数的 seed 平均，不能解释为置信区间或跨 seed SD。

4(a) 均值±样本 SD 的整体范围约 [-38.297310, 45.927415] pp，两数据集共享 [-50, 50]，无误差线被截断。4(b) 保留 Grocery 的全部来源权重差异，不筛除 seed。

全部 14 个只读输入（10 CSV、3 个报告、manifest）在绘图前后 SHA256 完全一致。本次只验证用于绘图的记录与映射；没有重新运行机制分析原有的 108 项完整实验测试，也没有重新计算 NPZ 节点统计。NPZ 的原始验收证据保留在上游验证报告中。

## 导出与视觉 QA

最终 PDF 已实际打开并渲染检查；两图均仅一页，Times New Roman 常规/粗体字体嵌入，无 Type 3 字体，无栅格图像对象。热图、色条、线、柱体、文字均为矢量。SVG 无栅格 image 节点，分别保留 145 / 40 个可编辑 text 节点。SVG 在另一台机器忠实显示需要安装相同字体；PDF 已嵌入字体。

PNG 600 DPI 元数据与像素尺寸核对通过，白底；PDF/SVG/PNG 图幅一致，未使用各格式独立的 tight 裁剪。PDF 与 PNG 在统一像素尺寸比较的平均 RGB 绝对差分别约 2.22 / 1.58（0–255 标度，主要为字体和线条抗锯齿）。最小 PDF 文字 7.5 pt，文字边界均在页内，文本框相交检查为 0。完整结果见 `export_qa_report.json`。

实际查看最终彩色 PDF 预览、710 px 宽的 100 DPI 阅读预览，以及灰度版本：热图符号与数字清楚，堆叠标签未重叠，区间和中位数可分辨，正负柱及误差线完整，seed 点均保留。灰度下固定位置、固定顺序、数字和图例可辅助识别，蓝/青/灰的区分仍以彩色版本更好。原始配色按任务书保持不变。阅读预览只用于辅助检查，屏幕缩放不等于实体打印尺寸。

与 Figure 1 的共同语言为衬线字体、蓝橙主色、白底、弱网格、左侧竖排数据集标签、顶部面板标题与底部共享图例。没有目标会议的具体模板；现阶段核对任务书的双栏全宽规格，不宣称通过某个特定会议的投稿格式认证。

## 视觉调整

1. Figure 3 高度从建议 3.3 增至 3.65 inches，Figure 4 从 2.8 增至 3.1 inches，为区间图例和来源图例留出独立底部空间，避免缩小字体。
2. 面板标题换成两行并调整行距；Figure 3 保持 1.05:1:1.25 宽度比例，Figure 4 为 1:1。所有数据集行统一对齐。
3. 热图 Physical 与 Semantic 之间留空隙；只在顶部统一写关系名称。单元格按背景亮度计算黑/白文字的对比度选择。
4. 3(b) 专家图例为从左到右 E1→E4，3(c) 模态与统计区间分成两行图例。4(b) 图例按阅读顺序排列来源和 seed 标记。
5. 4(a) 不加可选的数值标注，保留清晰的柱体、零线和误差条；调整左侧纵轴标题，消除与数据集名称靠近的问题。
6. 全矢量色条相邻色块设置同色边缘，消除部分 PDF 渲染器产生的细白缝。

## 审查状态

结果图生成与本地 QA 已完成；正式论文插入与最终用户认可仍为待审。Git 发布按研究者后续明确指示执行，不改变图形和 CSV。复现包保留 `experiments/mrage_figure34_mechanism/` 相对路径，不包含模型或训练数据，也不包含上游节点 NPZ（本绘图脚本不依赖 NPZ）。

下一步：研究者审查最终 Figure 3 / Figure 4，确定是否接受并插入论文。Git 分支发布已单独获得授权。
