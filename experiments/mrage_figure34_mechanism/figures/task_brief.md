# MRAGE Figure 3 / Figure 4 正式论文绘图任务

## 1. 任务目标

请基于 MRAGE 已完成并通过验收的机制分析实验数据，开发可复现的 Python 绘图脚本，实际生成可用于英文 CCF C / EI 学术会议论文的 Figure 3 和 Figure 4。

本次任务仅涉及正式学术绘图，不开展任何新实验，不重新训练模型，不修改机制分析的原始数据、统计结果、模型代码或论文主表。

要求绘图科学准确、紧凑、直观、美观，具有成熟的计算机科学学术论文风格。

参考已经完成的 Figure 1 的视觉语言：Times New Roman 风格衬线字体、低饱和度蓝橙配色、纯白背景、简洁坐标轴、清晰的数据标注、多面板横向排版。

## 2. Git 分支与数据来源

当前实验分支：

`origin/codex/mrage-figure34-mechanism`

已验收实验数据对应 Commit：

`dcb13c6376320434a8a0d19c709ec1d7561ebf61`

建议从该分支创建独立绘图分支：

`codex/mrage-figure34-plotting`

实验目录：

`experiments/mrage_figure34_mechanism/`

数据目录：

`experiments/mrage_figure34_mechanism/data/`

开始绘图之前，请阅读：

- `README.md`
- `mechanism_report.md`
- `validation_report.md`
- `manifest.json`

上述文件位于实验目录下。

所有绘图数据必须直接读取现有 CSV 或 NPZ 文件，不得将实验报告中的四舍五入数值手工录入绘图代码。

本次统一使用 Grocery、Reddit-S 两个数据集，以及训练种子 42、43、44。

不添加其他数据集，不筛除表现不符合预期的 seed，不调整真实结果以获得更美观的图。

## 3. 全局绘图规范

采用 Python + Matplotlib + NumPy + Pandas。原则上不引入不必要的绘图依赖。

### 3.1 字体

优先使用 Times New Roman。

若服务器没有该字体，使用 STIXGeneral 或其他视觉相近的可用衬线字体，并在最终绘图报告中注明。

数学符号采用 STIX mathtext。

参考字号：

- 子图标题：9.5–10 pt，bold。
- 数据集名称：9–10 pt，bold。
- 坐标轴标签：8.5–9 pt。
- 刻度与数字标注：7.5–8 pt。
- 图例：8 pt。

在最终双栏论文尺寸下保证可读性，不要依赖高分辨率图片放大后才能读清数据。

### 3.2 配色

全局采用以下低饱和度学术配色：

- Muted Blue: `#477BA7`
- Warm Orange: `#CD904D`
- Muted Teal: `#4F9B91`
- Slate Gray: `#9CA9B8`
- Positive coefficient: `#34698F`
- Negative coefficient: `#CA8744`
- Neutral Gray: `#B2B7BD`
- Text and Axis: `#26313B`
- Grid: `#E5E7EB`
- Background: `#FFFFFF`

专家颜色固定为：

- E1：Slate Gray。
- E2：Muted Blue。
- E3：Muted Teal。
- E4：Warm Orange。

模态颜色固定为：

- Text：Muted Blue。
- Visual：Warm Orange。

跨模态来源颜色固定为：

- Same-node：Muted Blue。
- Semantic neighbor：Warm Orange。
- None：Neutral Gray。

Figure 3(a) 的发散色系用于表达系数正负，而不是专家身份。

各图例必须明确颜色在当前面板中的具体含义。

### 3.3 通用风格

- 纯白背景。
- 移除不必要的上、右坐标轴边框。
- 热力图单元格之间使用细白色分隔线。
- 网格线浅灰，弱化视觉存在感。
- 零线可使用较深灰色虚线。
- 误差线使用细深灰线。
- 不使用阴影、3D、渐变柱体、装饰性外框。
- 不嵌入完整 Figure Caption。
- 不使用夸张的大标题。
- 保证面板标题、坐标轴、图例和数据标签不重叠。
- 各面板保持足够留白，但避免大面积无效空白。

## 4. Figure 3：Analysis of Adaptive Graph Experts

Figure 3 包含三个面板：

(a) Multi-order expert profiles

(b) Context-dependent expert preferences

(c) Node-wise adaptive filtering

### 4.1 整体布局

采用横向三个主面板、纵向两个数据集的布局。

第一行数据集：Grocery。

第二行数据集：Reddit-S。

三个面板推荐宽度比例约为：

`1.05 : 1.00 : 1.25`

即第三个面板应获得相对较大的横向空间。

建议总尺寸约为 `7.1 × 3.3 inches`，可根据实际布局适当增加高度，但优先保持紧凑。

采用 Matplotlib GridSpec 或嵌套 GridSpec 实现精确布局。

两个数据集名称可以在整张图左侧使用垂直加粗标签统一标注，类似 Figure 1，不必在每个小面板重复写数据集名称。

三个面板的标题位于顶部，各自共享的图例、色条和横轴标签尽量统一放置在底部。

### 4.2 Figure 3(a)：有符号专家系数热力图

数据文件：

`data/figure3a_plot_data.csv`

核心字段：

- `dataset`
- `relation`
- `expert_label`
- `order`
- `available`
- `effective_alpha_mean_seed`
- `effective_alpha_std_seed`

绘图类型：Annotated Diverging Heatmap。

每个数据集绘制一个 4×6 的系数矩阵：

行：E1、E2、E3、E4。

列：

- Physical：0、1、2、3。
- Semantic：0、1。

Physical 与 Semantic 列之间增加适当的横向间隔，以区分两种关系。

Semantic 的二、三阶不可用，不绘制对应单元格，也不要将 NA 当成学习得到的零系数。

两个数据集共享相同的发散颜色范围：

`vmin=-0.8, vmax=0.8`

使用以零为中心的颜色映射：

Negative Orange → Off-white → Positive Blue。

各单元格显示真实系数，保留两位小数。

根据背景亮度自动选择白色或深灰文字，保证可读性。

不要对数值取绝对值，不要重新归一化，不要改变正负符号。

不使用最佳值描边或最优专家标记。

在整个面板底部放置一个共享横向 colorbar：

`Effective coefficient`

推荐刻度：−0.8、−0.4、0、0.4、0.8。

本面板不额外绘制跨 seed 误差线，避免增加视觉负担。

### 4.3 Figure 3(b)：100% 水平堆叠柱状图

数据文件：

`data/figure3b_plot_data.csv`

只使用主统计口径：

`scope == common_supported_validation`

核心字段：

- `dataset`
- `context`
- `expert_label`
- `mean_weight_mean_seed`

绘图类型：Horizontal 100% Stacked Bar Chart。

每个数据集绘制四条水平堆叠柱：

T-P、T-S、V-P、V-S。

每条柱子由 E1、E2、E3、E4 四个专家组成。

专家始终按 E1 → E2 → E3 → E4 的固定顺序排列，不允许依据当前上下文的权重大小重新排序。

采用规定的四专家配色。

横轴将原始 `[0,1]` 路由权重转换为百分比：

`Mean routing weight (%)`

范围固定为 0–100，推荐刻度 0、25、50、75、100。

使用原始完整精度数据绘制各段，不对平均权重进行二次归一化。仅允许正常浮点误差。

对占比不低于约 12% 的色块，在内部标注整数百分比。小于该阈值的色块可以不标注，避免拥挤。

可以将每条柱中占比最大的专家数值加粗，但不要添加“best expert”等暗示性能最优的标签。

堆叠色块之间添加细白色分隔线。

底部使用一组共享图例，顺序 E1、E2、E3、E4。

本面板的核心科学表达是共享专家池在不同模态—关系上下文中的分配比例，而不是专家最优性或专业化因果解释。

### 4.4 Figure 3(c)：节点级双层分位数区间图

数据文件：

`data/figure3c_plot_data.csv`

只使用：

- Grocery、Reddit-S。
- T-P、V-P。
- `scope == common_supported_validation`。
- Physical 传播阶数 0、1、2、3。
- `order_available == True`。

核心字段：

- `dataset`
- `seed`
- `context`
- `order`
- `q05`
- `q25`
- `median`
- `q75`
- `q95`

绘图类型：

Dual-layer Quantile Interval Plot。

不使用传统小提琴图或核密度估计，不将不同训练 seed 的节点直接合并。

对于每个 dataset × context × order，将三个 seed 的 q05、q25、median、q75、q95 分别进行等权算术平均。

最终绘制：

- 细线：平均 Q05 至平均 Q95。
- 粗线：平均 Q25 至平均 Q75。
- 中心圆点或菱形：平均中位数。

这些是跨 seed 平均的节点分布统计量，不是均值置信区间，也不是跨 seed 标准差。

每个传播阶数下分别绘制 Text–Physical 和 Visual–Physical，两者在横轴上进行适当错位，避免遮挡。

Text 使用蓝色，Visual 使用橙色。

建议：

- 细线线宽约 0.9–1.2 pt。
- 粗线线宽约 3.5–5 pt。
- 中位数标记约 3–4 pt。
- 中位数标记可带细白边，以提升识别度。

横轴：

`Propagation order`

刻度：0、1、2、3。

纵轴：

`Routing-weighted coefficient`

必须保留有符号系数。

两个数据集采用相同的纵轴范围和刻度。

建议先尝试 `[-0.6, 0.6]`，如果真实 Q05/Q95 超出范围，则统一扩大纵轴，禁止裁切真实区间。

增加 y=0 的灰色虚线。

不同传播阶数的中位数之间不连接折线。

共享图例中标明：

- Text。
- Visual。
- Thick interval: Q25–Q75。
- Thin interval: Q05–Q95。
- Marker: Median。

图例可以采用紧凑的自定义 legend handles 表达，避免占用过多空间。

不要把该量命名为完整模型的 Effective Frequency Response 或 Information Contribution。

准确术语为 `Routing-weighted filtering coefficient`。

### 4.5 Figure 3 图注建议

Figure 3: Analysis of modality–relation adaptive graph experts. (a) Effective filtering coefficients of shared experts under physical and semantic relations. (b) Mean expert routing weights across modality–relation contexts. (c) Node-wise distributions of routing-weighted filtering coefficients under physical relations. Thick and thin intervals denote the interquartile and 5th–95th percentile ranges, respectively, with markers indicating medians. All statistics are computed separately for each of three training seeds and then averaged.

图注不直接嵌入图片，另存于 caption 文件中。

## 5. Figure 4：Analysis of Cross-modal Propagation

包含两个面板：

(a) Cross-modal routing redistribution

(b) Cross-modal source preferences

### 5.1 整体布局

采用两个横向主面板、两个纵向数据集的布局。

- 左侧：Figure 4(a)。
- 右侧：Figure 4(b)。
- 上方数据集：Grocery。
- 下方数据集：Reddit-S。

两个主面板宽度约为 `1 : 1`。

建议整体尺寸约为 `7.1 × 2.8 inches`，必要时适当增加高度。

每个主面板内部共享坐标轴范围、图例和标签。

尽可能与 Figure 3 的数据集顺序、字体、面板标题位置和对齐方式保持一致。

### 5.2 Figure 4(a)：带正负方向的分组柱状图

数据文件：

`data/figure4a_plot_data.csv`

只使用主统计口径：

`scope == cross_active_validation`

核心字段：

- `dataset`
- `target_modality`
- `expert_label`
- `delta_mean_seed`
- `delta_std_seed`

绘图类型：

Grouped Diverging Bar Chart。

直接读取 Private → Collaborative 的配对路由权重变化：

`delta_mean_seed`

将其乘以 100 转换为百分点。

对应误差线：

`delta_std_seed × 100`

这是三个训练种子的配对变化样本标准差。必须直接使用这一列，不能用 Private 与 Collaborative 的各自标准差相加来计算误差。

横轴为 E1、E2、E3、E4。

每个专家绘制 Text、Visual 两个并列柱。

Text：蓝色。

Visual：橙色。

正值从零线向上绘制，负值从零线向下绘制。

不使用颜色区分增加与减少，因为正负方向已经由柱体位置体现。

纵轴：

`Routing change (pp)`

两个数据集统一采用 `[-50, 50]`，确保所有柱体和误差线均完整显示。

推荐刻度：−50、−25、0、25、50。

使用较清晰的零线。

各柱增加细线误差条和小端帽。

不强制对所有柱体标注具体数值。

如果版面允许，可仅对 E2、E4 的主要变化标注带正负号的数值，保留一位小数；若标注造成拥挤，则全部取消。

共享图例：Text、Visual。

本面板不重复绘制 Private 与 Collaborative 的绝对路由权重，因为 Figure 3(b) 已经展示 Private 阶段的路由比例。

TV 指标不需要单独绘图。

### 5.3 Figure 4(b)：来源均值柱状图 + 逐 seed 散点

数据文件：

`data/figure4b_plot_data.csv`

以及：

`data/late_source_per_seed.csv`

仅使用：

`scope == all_validation`

绘图类型：

Grouped Bar Chart with Individual Seed Markers。

每个数据集包含两个目标模态分组：

Text、Visual。

每个目标模态包含三种来源，固定顺序为：

1. Same-node。
2. Semantic neighbor。
3. None。

请注意原始 CSV 中的来源顺序可能不同，必须根据 `source` 字段明确映射，不允许按照列位置盲目赋值。

映射关系：

- `same_node` → Same-node。
- `semantic_neighbor` → Semantic neighbor。
- `none` → None。

柱体使用 `figure4b_plot_data.csv` 中的 `mean_weight_mean_seed`。

各 seed 的实际权重从 `late_source_per_seed.csv` 中的 `mean_weight` 读取。

将柱高与逐 seed 数据统一乘以 100，转换为百分比。

每根柱子上叠加 seed 42、43、44 的三个真实节点平均权重散点。

散点采用深灰色，细白色描边，大小适中。

可以在横轴方向使用固定的小幅错位，使三个散点均可识别。不要在纵轴方向人为加入随机抖动。

柱状图与散点应明确区分：

- 柱高表示三 seed 均值。
- 散点表示各 seed 的真实统计值。

本面板不再叠加标准差误差线，因为散点已展示 seed 间变化。

纵轴：

`Source weight (%)`

固定为 0–100，推荐刻度 0、25、50、75、100。

使用规定的三来源配色。

共享图例：

Same-node / Semantic neighbor / None。

另增加一个黑色圆点的图例项：

`Individual seed`

不要绘制为 100% 堆叠柱状图，以免掩盖 Grocery 来源权重的真实种子间差异。

不要将 Source weight 表述为 Selection frequency，因为 MRAGE 使用的是 softmax 来源权重，而非硬性来源选择。

### 5.4 Figure 4 图注建议

Figure 4: Analysis of cross-modal context-enhanced propagation. (a) Changes in expert routing weights from private to collaborative physical propagation. Error bars denote sample standard deviations of paired changes over three training seeds. (b) Source weights of semantic-guided refinement across target modalities. Bars denote three-seed means, while individual markers represent seed-specific mean source weights.

图注单独保存，不嵌入图像。

## 6. 数据完整性要求

绘图前检查所有必要文件是否存在。

正确选择主 scope，禁止将主、备 scope 重复混合计算。

检查两个数据集均存在，所需三 seed 齐全。

检查 Figure 3(a) 的真实系数符号与 Semantic 阶数可用性。

检查 Figure 3(b) 各上下文专家平均权重之和近似为 1。

检查 Figure 3(c) 各分位数顺序：

`Q05 <= Q25 <= Median <= Q75 <= Q95`

检查 Figure 4(a) 使用的是配对变化均值和配对变化标准差。

检查 Figure 4(b) 每个来源柱体的均值与对应三个 seed 的实际均值一致。

不需要重复运行完整机制实验验收体系，但必须确保本次绘图代码没有引入新的数据映射或统计错误。

如果发现实际 CSV 字段名与任务书存在细微差异，可以依据真实文件调整读取代码，但不得改变上述统计定义。

## 7. 建议输出目录

新建独立绘图目录：

`experiments/mrage_figure34_mechanism/figures/`

建议包含：

- `plot_figure34.py`
- `figure3.pdf`
- `figure3.svg`
- `figure3.png`
- `figure4.pdf`
- `figure4.svg`
- `figure4.png`
- `captions.md`
- `plotting_report.md`

如果项目已有更合适的脚本管理规范，也可以将绘图脚本放入 `scripts/`，但要在报告中注明。

正式绘图脚本应当能够从仓库根目录通过一条命令完整复现 Figure 3 和 Figure 4。

建议提供命令：

`python experiments/mrage_figure34_mechanism/figures/plot_figure34.py`

### 7.1 导出规范

PDF：保留矢量文字、线条和柱体，优先采用嵌入字体。

SVG：保留可编辑的矢量结构。

PNG：600 DPI，白色背景。

建议设置：

- `pdf.fonttype = 42`
- `ps.fonttype = 42`
- `svg.fonttype = 'none'`

避免将矢量图整体栅格化。

保证三种格式使用一致的最终图形布局。

不要为了裁剪图片而导致不同格式出现不同的面板范围。

## 8. 实际绘图与视觉迭代

不要只编写绘图代码而不执行。

必须实际运行脚本、生成图片，并查看 PNG 或 PDF 渲染效果。

重点检查：

1. 三个 Figure 3 面板是否视觉均衡。
2. Figure 3(a) 的数字是否清晰、颜色正负方向是否正确。
3. Figure 3(b) 堆叠色块是否易于识别，标签是否拥挤。
4. Figure 3(c) 的区间和中位数是否清晰，Text 与 Visual 是否重叠。
5. Figure 4(a) 正负柱是否完整，零线是否明确，误差线是否被裁切。
6. Figure 4(b) 三个真实 seed 散点是否容易区分。
7. 两个数据集的行间距是否一致。
8. 两张图是否符合 Figure 1 的学术风格。
9. 将图片缩小到论文实际尺寸后，所有关键文字是否仍然可读。

允许根据真实渲染效果自主调整面板尺寸、字体、间距、柱宽、图例位置和颜色明度，追求最终视觉质量。

不需要机械拘泥于本任务书中的像素或尺寸建议。

但是不要擅自更改图形表达的核心统计定义，不要删除真实数据以改善图形观感。

如果某个标注过于拥挤，可以减少非必要数字标签，优先保证图形的直观性。

## 9. 最终交付

完成后给出：

- 实际使用的分支名称。
- 绘图脚本路径与复现命令。
- Figure 3 和 Figure 4 的 PNG、PDF、SVG 文件路径。
- 实际字体、图幅尺寸和主要配色。
- 数据读取及统计一致性检查结果。
- 最终渲染预览。
- 相对于本任务书做出的视觉调整及理由。

不需要扩展机制分析实验，不需要修改已有论文结果。

先完成绘图和视觉质量检查，保留全部可复现文件，等待研究者审查最终图形后再决定是否提交并推送绘图分支。

本次任务的成功标准是：生成真实数据驱动、科学表达正确、视觉风格统一、在双栏会议论文中清晰可读的正式 Figure 3 和 Figure 4。