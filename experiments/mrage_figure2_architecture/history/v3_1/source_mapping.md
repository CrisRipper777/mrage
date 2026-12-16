# Figure 2 V3.1: source-locator index

This publication index links visible Figure 2 elements to their verification locations. It contains source identities and drawing constants, without reproducing model source or a detailed implementation narrative. The detailed read-only audit is retained locally outside this publication package.

Verified model blob: `23cb86591281ab8827f38e9d11ab2d1f40316f77`.
Formal style blob: `79b0396590199162df6208b50f09918ed2ff7c8e`.
Formal reference commit: `ab029a619a40f524392a8c340063e78690824f5e`.

| Visible Figure 2 element | Source locator |
|---|---|
| Inputs and modality projections | `Model.forward`, `self.projectors` |
| Relation-specific bases | `Model._basis` |
| Shared expert bank and initialization profiles | `SharedExpertBank.__init__`, `coefficients`, `forward` |
| Shared router | `GraphAwareRouter.forward`, `Model._filter` |
| Node-specific weighted output | `Model._filter`, `_m_filter_impl` |
| Per-modality relation integration | `JointViewContribution.forward`, `Model.forward` |
| Topology-guided collaboration | `Model._early_cross`, `_collaborative_stage` |
| Physical contribution update | `Model._collaborative_stage` |
| Selective refinement and its candidate ports | `Model._late` |
| Final modality fusion | `Model.forward` |
| NC / LP task endpoints | `src/models/mrage.py`, `src/models/mrage_lp.py` |
| V3-derived layout and illustrative strips | `draw_figure2_v3_1.py` |
| Scientific review records | `qa/scientific_checklist.json` |
| Typed diagram ports and edges | `qa/dataflow_audit.json` |

Drawing constants: expert colors E1 `#BBC4CD`, E2 `#477BA7`, E3 `#4F9B91`, E4 `#CD904D`; text modality `#477BA7`; visual modality `#CD904D`; context accent `#4F9B91`; ink `#26313B`. Fonts: Times New Roman with STIX math glyphs.

V3.1 directly refines the reproduced V3 overview-plus-A/B layout. Matching pi_i labels identify the same node-i routing vector at the Router output and weighted operator input; node j is a separate illustrative example. Relation integration remains exclusively in the upper overview. The figure remains review-ready; final manuscript insertion awaits author review. No model, configuration, experimental results, Figure 1, Figure 3 or Figure 4 was changed.
