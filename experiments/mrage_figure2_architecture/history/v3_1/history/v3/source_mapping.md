# Figure 2 V3: scientific source map

Formal base: `CrisRipper777/mrage`, `codex/mrage-figure34-plotting`, commit `ab029a619a40f524392a8c340063e78690824f5e`.
Model blob: `23cb86591281ab8827f38e9d11ab2d1f40316f77`, exactly the blob named in the supplied drawing brief. There is no model-version discrepancy.

The formal model and style sources were inspected read-only, their Git blob identities checked, and Figure 2 constants extracted with AST locally. The delivery contains only `sources/model_figure_constants.json`, `sources/formal_style.json` and source locators. It does not copy full model or Figure 3/4 plotting scripts. The formal style source blob is `79b0396590199162df6208b50f09918ed2ff7c8e`. The diagram does not import or run the model.

| Drawing element | Verified source locator | Meaning / intentional compression |
|---|---|---|
| Raw features → modality projections | `Model.forward`: `raw`, `h`, `self.projectors` | The graph thumbnails use the same five vertex positions; their edges are explanatory examples. The semantic relations are fixed raw-feature KNN graphs, not rebuilt from hidden states. |
| P and S calls in parallel | `Model.forward`: independent `relation in (physical, semantic)` loop | One call consumes one relation's bases. P is not followed by S propagation. |
| Basis B0–B3 vs B0–B1 | `_basis`; constructor `physical_hops=3`, `semantic_hops=1` | B0 is layer normalization of H. Semantic orders 2/3 are unavailable, not learned zeros. Support masking is left to the text. |
| One E1–E4 bank | `SharedExpertBank.__init__`, `coefficients`, `forward` | Exactly one parameter bank across modalities, relations and stages. The coefficient mini bars show physical-relation, absolute-sum-normalized actual initialization. Each mini bar chart has a zero baseline. |
| Res. MLP + LN | `SharedExpertBank.forward` | For expert e: `q_e = sum_k alpha_e,k B_k`; `LN(q_e + eta * MLP_e(q_e))`, followed by support masking. This is a residual bottleneck transform, not a plain MLP chain. |
| Shared Router branch | `GraphAwareRouter.forward`; `_filter` | Inputs are H_i, B1_i, B1_i−H_i, modality embedding e_m, relation embedding e_r and C_i. Private C=0; collaborative C may be nonzero. Router and expert responses are drawn as parallel functional branches, not a claim about execution scheduling. |
| Top-2 weighted sum | `_filter`, `_m_filter_impl` | All four expert outputs are computed. Top-2 logits are softmaxed, other combination weights are zero. No sparse-computation speedup is claimed. |
| Two node bars | Explicit schematic constants in `draw_figure2_v3.py` | Same-context illustrative rows: i=(0,.6,0,.4), j=(.35,0,.65,0). Each has exactly two nonzero weights and sum one. Row i matches the E2/E4 terms of the upper weighted sum. Colors identify experts. These are not observed router outputs. |
| Relation mix + H | `JointViewContribution.forward`; `Model.forward` | Two independent strengths `s_P,s_S = 2 sigmoid(logits)`, not a P/S softmax. With D including its scale and strength, `U_m^pri = H_m + D_m,P^pri + D_m,S^pri`. V2 suppresses the strength formula in the drawing; the additive P/S contributions include these independent scales. |
| Topology-guided collaboration | `_early_cross`, `_collaborative_stage` | Other modality's INITIAL H_s → cross projection → P aggregation → RMS alignment yields C. Reuse the target modality's original H_m and physical bases. Only B1 is changed to B1+beta C; B0/B2/B3 are not repropagated. The router's first-neighbor input is this changed B1, and C is also passed explicitly. |
| Physical contribution replacement | `_collaborative_stage` | `U_m^col = U_m^pri + D_m,P^col − D_m,P^pri`. D includes rho and the corresponding joint-view strength. Original semantic contribution is retained. Upri is not passed into AGE, and the source is not the opposite Ucol. |
| Semantic-guided selective refinement | `_late` | Query, selector and residual base are target Ucol. Key and same-node source are opposite Upri. Attention values are `phi(0.7 H_s + 0.3 U_s^pri)` and the neighborhood is S_s. The same-node candidate is separately `phi(U_s^pri)`. |
| Same-node / Semantic nbr. / None | `_late`: `source_weights`, `p_accept`, `candidate_cond` | These are soft source weights. None is an abstention option, not a feature vector or hard switch. `p_accept = p_sem + p_same`; the conditional candidate is normalized by p_accept before acceptance and gating. |
| Controlled residual to F | `_late`: `gate`, `unbounded`, `scale`, final return | Acceptance, learned channel gate, cross scale and relative norm bound control the residual. F=Ucol+Delta. Source availability masks, late dropout and other implementation details remain in the manuscript. |
| Fusion → NC / LP | `Model.forward`: concatenation and residual fusion; `src/models/mrage_lp.py` | The NC base class has LP support false; the existing LP subclass sets it true and shares the final encoder. NC/LP means downstream tasks. The figure does not claim identical full-graph sampling protocols. |

## Exact formal style

- Figure 3(b)/4(a) expert colors: E1 `#BBC4CD`, E2 `#477BA7`, E3 `#4F9B91`, E4 `#CD904D`. The V0 E1 color `#9CA9B8` was corrected to the formal E1 color.
- Text modality `#477BA7`; visual modality `#CD904D`; B context accent `#4F9B91`; text `#26313B`.
- Font selection follows the formal renderer: Times New Roman, then STIXGeneral, Liberation Serif, DejaVu Serif. Actual local output: Times New Roman plus STIX math glyphs. PDF fonts are embedded.
- Pale panel fills and the line color are new diagram design choices, not claimed as formal data-series colors.

## Rendering approval and stage status

This is a bounded direct Figure 2 task. The user's request to draw according to the supplied detailed brief authorizes its specified overview + A/B decomposition, location, source basis and vector-rendering route. No extra rendering approval was requested. No result panels or image-generation route were used. No manuscript file was edited. Final insertion remains pending author review of the rendered output; no paper stage is marked passed.

## V3 graphical and data-flow mapping

The single Current basis port means one modality–relation context per call: P OR S_m, not a fused basis and not a router over relation types. Its bus fans out to every expert. All four candidate response vectors are opaque and drawn before combination. The Node-wise Router is shared across modalities, relations and stages; the condition bundle summarizes the exact inputs specified in the table above.

Weighted mixture contains the full sum_e pi_i,e r_i,e operation. All four expert responses enter; node i's weights enter a separate control port. RI=(0,.6,0,.4), RJ=(.35,0,.65,0). Only node i controls R_i. A single residual-transform annotation denotes common form, not tied per-expert parameters.

Physical bases show recurrence, not exact hop shells. Semantic higher orders remain unavailable. The signed profiles show actual physical initialization; semantic calls truncate/re-normalize as in coefficients(). Fixed RGB fills replace transparency and stacked rear grids.

Upper Physical update is the entire contribution-replacement operation, not a claim that Upri is input to AGE. Its source port is the opposite initial H_s. Upper Selective refinement explicitly references H_s, U_s^pri, S_s; its input/target is U_m^col. The lower Shared AGE (A) call contains its router condition and first-order basis condition, with original H_m and P bases input separately. Only B1 changes. D_P^col is produced by that call. The difference formula replaces the private physical contribution and retains D_S.

In late refinement, same-node identities match i; source semantic edges are distinct from message arrows. Open blue nodes denote target Ucol. Two actual candidate vectors use solid feature paths into allocation/combination, whereas None is a soft-control option only. The three-color source strip is a weight/control object, not a feature representation. The weighted conditional candidate c_m is normalized by acceptance as in _late and feeds the controlled update. The Σ glyph is shorthand for this weighted candidate combination; it does not override conditional normalization/masking. Gated & bounded update includes acceptance, cross scale, channel gate and the relative norm bound. Its Delta port is then added to target Ucol. The .35/.50/.15 source strip is purely illustrative, not Figure 4 statistics.

No Q/K/V projection, 0.7/0.3 blend, RMS alignment, normalization or support-mask semantics are changed; they remain specified in the exact table. Filled trapezoids only project pre-extracted features. Modality fusion includes the actual learned residual transform, not just concatenation. NC/LP glyphs show task types, not observed class/edge outcomes.

