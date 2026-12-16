# MRAGE Figure 2 — 正式框架图绘制任务书

## 目标
从 `origin/codex/mrage-figure34-plotting` 新建绘图分支（建议 `codex/mrage-figure2-architecture`），以 `Figure2_MRAGE_design_v0.svg` / PNG 为构图参考，制作成熟的会议论文矢量框架图。V0 是设计草案，不是美术定稿；不要机械复制其全部文字及边框。不得修改模型、配置、实验结果或已定稿 Figure 1/3/4。

## 科学主线
One core mechanism: **Modality–Relation Adaptive Graph Experts** (A).
One complementary mechanism: **Cross-modal Context Enhancement** (B), comprising topology-guided collaboration and semantic-guided selective refinement. 两种操作同属 B，不要画成三个等权创新模块。

## 代码依据
读取 `src/models/mrage.py` 中 `SharedExpertBank`, `GraphAwareRouter`, `JointViewContribution`, `_basis`, `_filter`, `_collaborative_stage`, `_early_cross`, `_late`, `Model.forward`；与正式 Figure 3/4 的颜色规范及图注核对。当前设计核查的源码 blob SHA 为 `23cb86591281ab8827f38e9d11ab2d1f40316f77`。如代码不同，以实际正式版本为准并报告差异，不擅自更改模型。

## 构图
采用一张横向双栏全宽图，紧凑上方 overall pipeline + 下方 A（宽）与 B（窄）局部展开。A/B 是模块索引而非三个阶段编号。上方采用 Text（蓝）、Visual（橙）两条表示状态路径：
- 输入多模态属性图；原始观察拓扑 P、分别基于两种原始模态特征构造的固定语义 KNN 图 S_T/S_V。保持同一节点集合；可用同位置不同边的拓扑小图。分别投影 X_m -> H_m。
- Private 编码：每一模态分别调用 AGE(P,0)、AGE(S_m,0)；关系贡献调节并保留 H_m，产生 U_m^pri。两种关系不是相继传播。
- B 中的物理贡献更新产生 U_m^col；语义细化产生 F_m；融合 F_T/F_V -> Z -> NC/LP。文本与视觉方向对称执行，明确跨阶段源端状态，避免长距离交叉线，可用命名端口（source states）及清楚的图注替代。

### A — 核心区域（重点展开）
1. 两类关系下的多阶传播基：Physical B0–B3，Semantic B0–B1（默认配置）。零阶 LN，邻域支持掩码留在正文。一次调用只使用对应关系的一组基。
2. 只画一个四专家共享池。E1–E4 使用 Figure 3(b)/4(a) 的实际正式颜色。每个专家展示有符号多阶系数小条形（清晰的零线），与轻量残差变换（MLP + LN）。系数依据关系有效阶数截断并绝对值归一化；Semantic 的 2/3 阶是无效，不是学习得到的零。图中系数示意可根据真实初始化轮廓画，不应标注为训练结果。不要命名为低通、高通、带通。
3. Router 与专家响应分支并行：输入 H_i, B1_i, B1_i−H_i, modality embedding, relation embedding, optional cross-context C_i；输出四权重中的 Top-2 softmax 权重。Private C=0，collaborative C 非零。全部四专家输出仍被计算，只对组合稀疏化，不宣称稀疏计算加速。
4. 显示同一上下文两个示例节点不同的 Top-2 权重条，且各行仅两个非零专家，示意非实测；其中一个节点的权重与右侧四专家乘权求和匹配。不要画成路由先于专家计算的硬选择机制。
5. Relation-aware integration：两个独立 sigmoid 强度调节 P/S 贡献（非 softmax），可在上方简写为 Relation mix + H；正文给出 U_m^pri = H_m + D_{m,P}^pri + D_{m,S}^pri。

### B — 辅助区域（整体统一背景）
- Topology-guided collaboration：另一模态初始 H_source -> cross projection -> P aggregation -> RMS alignment -> C。C 同时注入目标物理 B1 + beta*C 及 shared Router（其 first-neighbor 输入是修改后 B1）。B0/B2/B3 保持原基，不重新递推。重用同一 AGE 和 Router；计算新的物理贡献，再用 U_m^col = U_m^pri + D_{m,P}^col − D_{m,P}^pri 更新，保持原语义贡献；D 已包含对应尺度与关系强度。不能误画为 U_m^pri 输入 AGE、物理响应重复累加、使用对侧 collaborative 表示或重新建专家池。
- Semantic-guided selective refinement：目标 U_m^col 为 query/selector/残差基；源模态 U_source^pri 为 key 及 same-node 候选；语义 attention value 由投影后的 0.7 H_source + 0.3 U_source^pri 构造，邻域使用 S_source。候选 Same-node / Semantic neighbor / None 以软权重分配，None 不是实体特征也不是硬三选一；经接受权重、channel gate、norm bound 后作为残差加到目标 U_m^col。源码中的细节留在正文，图上不必完全展开。

## 视觉与交付
- 从已定稿 Figure 3/4 脚本/样式文件提取实际字体与配色，不猜测精确色值；V0 暂用蓝 #477BA7、橙 #CD904D、青绿 #4F9B91、灰 #9CA9B8。
- 白底、低饱和浅色分区、正交/短箭头、适量图节点和二维特征矩阵。减少重复标题、模块边框和长文字。用 A 引用标记强调共享调用，和数据流箭头明确区分。图例只保留必要项。符号使用同一论文变量系统，保证数学上下标无缺字。
- 双栏图宽约 7.1 in；高度按可读性取约 3.7–4.2 in。最终缩放后主要标签目标 7.5–9 pt，标题 9–11 pt，不能用缩小字号来容纳所有实现细节。V0 的部分细字偏小，请优先优化信息密度。
- 导出可编辑 SVG、矢量 PDF、600 DPI PNG、710 px 阅读尺寸 PNG，以及可复现绘图脚本、caption.md、简短设计/QA报告。检查数学标记、可读性、无裁切、无重叠、PDF矢量与字体嵌入。不要引入虚构数据，示意权重明确标注 illustrative。保留 V0 或 V1 历史版本，不覆盖 Figure 1/3/4。完成后 commit/push 新分支并报告文件路径、commit SHA、实际导出尺寸及尚存问题。

## 推荐图注
**Figure 2: Overview of MRAGE.** MRAGE combines modality–relation adaptive graph experts (A) with cross-modal context enhancement (B). A shared bank of multi-order graph filtering experts is reused across physical and modality-specific semantic relations, with context-conditioned node-wise routing controlling their weighted combination. Topology-guided collaboration conditions both the first-order physical propagation basis and expert routing, while semantic-guided refinement selectively incorporates cross-modal information through controlled residual updates. The enhanced modality representations are fused into unified node embeddings. Expert profiles and node-level routing weights shown in the schematic are illustrative.
