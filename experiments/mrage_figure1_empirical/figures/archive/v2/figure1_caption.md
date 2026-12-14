**Figure 1: Empirical observations behind MRAGE.** (a) Filtering utility varies across modality–relation contexts, with the best filter in each row highlighted in bold and gold. (b) Best fixed-filter accuracy and post-hoc union coverage reveal complementary node-level prediction patterns. (c) Cross-modal gains over the intra-modal baseline vary with information sources and target modalities. T/V denote text/visual modalities, P/S denote physical/semantic relations, and arrows indicate source-to-target modalities. Results are averaged over three seeds on three illustrative datasets; error bars in (c) represent sample standard deviations of paired gains.

Notes to retain in the manuscript's main text or experimental description:

- Union coverage is computed post hoc from the correct predictions of all candidate filters using validation labels. It is not deployed-router accuracy or an actual MRAGE performance improvement.
- Best fixed-filter accuracy selects the best fixed candidate within each seed before averaging across seeds 42, 43, and 44. Standard deviations use ddof = 1; the error bars in (c) are SDs of paired gains.
- Panels (a,b) use common-supported validation nodes; (c) uses physical-supported validation nodes.
- Toys, Grocery, and Reddit-S are illustrative datasets selected after all five datasets were evaluated, not a random sample. Neighborhood gains are positive in 6/10 dataset–target combinations across the full experiment, so universal effectiveness or superiority over Same-node must not be claimed.
- V → T means visual auxiliary information for a text target; T → V means text auxiliary information for a visual target. The arrows do not denote learned directional routing. Within each group, upper/lower bars denote Same-node/Neighborhood.
