# Figure 2 V3 — visual clarity, data flow and layout

## V2 Issues Identified

Reopened V1/V2 actual renders, PDF preview, code, mappings, manifest and QA. V2 vec(alpha=.7), mat(alpha=.6) and low-alpha support rings weakened contrast and caused rear-grid ghosting. Router weights ended on Sigma despite separate multiplication nodes. Physical/semantic inputs entered at different bank rows, suggesting expert subsets. An external Router feeding an A badge obscured shared-operator reuse. The late source strip appeared to be the only feature input. Delta, residual base and final output were crowded. P/S, f and Soft lacked functional meaning; condition ports and local spacing were uneven.

## V3 Changes

Remote source blobs match V1/V2: model `23cb86591281ab8827f38e9d11ab2d1f40316f77`, LP adapter `c9dbe4becd5b408535ec5d706c022a3cafe5feca`. Relevant actual methods were reread in the local read-only source audit. Formal Figure 1/3/4 previews were checked. The available DiP framework was viewed for visual grammar. Local CAME/MvCGE page images were analysis pages, so they are not claimed as inspected architecture diagrams. No copied algorithms/art or new experiments are introduced.

V2 was completely archived under history/v2 before edits, using its verified V2 PDF for the canonical archive filename. V1/V0 are preserved. The original V2 renderer and primitives remain available. New draw_figure2_v3.py is self-contained and the default entry invokes it.

### Functions and scientific objects

- matrix(), vec(), graph(), arrow(), weightbar(), contrast(), overview(), adaptive(), enhancement() and export() implement the new drawing.
- All scientific shapes are opaque. Pale surfaces are fixed RGB blends. Matrices have an opaque rear plate/front grid, with only the rear top/right edge exposed. Layer order: background/boundaries, topology/rear plates, links, foreground objects, arrowheads/operators, labels.
- Weak concentric rings became a clear physical B0→B1→B2→B3 recurrence row. Observed topology and Feature KNN are separately labelled. Semantic bases remain B0/B1, with no false zero coefficients.
- One Current basis: P or S_m interface represents one modality–relation call. One bus fans out to all four experts; it neither fuses P/S nor assigns relation-specific subsets.
- Expert rows have equal 28-pt spacing and common coefficient axes/scales. Restored Filter coefficients and Expert responses headings distinguish 45-pt coefficient baselines from 24 × 9 pt opaque output vectors.
- A single Residual transform annotation points to the transform column; the MLP/LN parameters remain separate for each expert.
- contrast() chooses white or dark ink by actual luminance. E2 uses white labels; the other expert colors use the higher-contrast option. Formal palette values are retained.

### Computational paths and labels

Weighted mixture replaces four disconnected multiplier nodes plus a Sigma target. Its explicit sum_e pi_i,e r_i,e receives all four responses, while a short dashed pi_i route supplies the weights. E2/E4 are nonzero for node i. Node j remains a separate E1/E3 example and never enters R_i. The shared node-wise Router and its node/neighborhood, modality, relation and C input object are explicit.

Projection uses filled trapezoids, independent of arrowheads. Upper calls say AGE(P), AGE(S_T), AGE(S_V). Relation mix retains the original-H residual. Physical update/Selective refinement have opposite-state references; Modality fusion replaces f. NC has classified node pairs and LP a candidate edge.

B has a real Shared AGE (A) call containing both basis-conditioning and Router-conditioning rows. C has two dashed inputs. Original H_m/P bases enter separately, and D_P^col exits the same call. The difference formula expresses physical replacement and semantic retention without an old-contribution→new-contribution causal arrow.

Late refinement has a common-node enclosure with matching i labels, source semantic topology plus candidate arrows, and a null option. Two actual candidate vectors enter allocation/combination on solid paths. None has only a control path. The three-color strip supplies weights. An allocated conditional candidate c_m visibly exits allocation and enters Gated & bounded update; it is not a probability vector used as a feature. Delta is a labelled residual value port on the output path, followed by the target-Ucol bypass and F_m vector.

### Grid and dimensions

Final canvas **7.1 × 4.7 in**, PDF **511.2 × 338.4 pt**, 600 DPI PNG **4260 × 2820 px**, reading view **710 × 470 px**. The added 0.5 in is a deliberate clarity tradeoff to retain short labels and separate feature/control/residual paths without shrinking them.

A/B align at y=100/330; titles align at y=110 with 9.5-pt style. Widths 300/189 pt yield **61.3% / 38.7%** of lower effective width, with 10-pt gap. Overview uses about 28% of canvas height. Side margins are 6/6.2 pt. Main labels 7.5–9 pt, secondary headings 8.5–9, auxiliary labels about 7–7.4. Times New Roman/STIX match formal figures. Main arrows .9–1 pt, local arrows .85–.95, topology .75, boundaries .6–.75; unified arrowheads.

## Scientific QA

All 26 supplied criteria are itemized in qa/scientific_checklist.json with code locators. Source mappings retain exact normalized signed coefficients, basis limits, independent scaled-sigmoid relation strengths, full expert computation, shared router, correct early/late states, B1-only direct conditioning, physical replacement, semantic retention, source-modality neighborhoods, soft None, gated/bounded residual and final-state fusion.

qa/dataflow_audit.json records feature/control edges. Assertions check four response inputs and a distinct routing_i control into Weighted mixture, no node-j edge to R_i, and no None feature edge into update. No model, configuration, experiment, result or Figure 1/3/4 is edited.

## Visual QA and revisions after rendering

Actually inspected large color, 710 px, grayscale, actual PDF rasterization and equal-width V2/V3 comparison. The first V3 render exposed upper header/source overlap, a condition-label overflow, a candidate-bus/text conflict and an overhanging Delta label. They were corrected by:
1. single-line upper headings and separated source references;
2. a real shared condition input object instead of a floating label/arrow;
3. an explicit candidate/weight combination block with separate feature and control ports;
4. routing allocated candidate output below the allocation border, away from Ucol;
5. placing Delta on its true output value port;
6. adding local semantic topology edges and maintaining grayscale identities;
7. verifying byte-identical formal/versioned PDF outputs.

Final export checks cover text overflow/overlap, full opacity, vector-only PDF, embedded fonts, resolution, archive integrity and current-version consistency. These supplement the actual visual review; they are not treated as proof of aesthetics alone.

## Remaining author judgement

V3 is **review-ready**, not manuscript-final. The main author choice is accepting 4.7-in height; a substantially shorter figure would require rethinking information layout, not reducing fonts. No venue-specific compliance is claimed. Detailed Q/K/V, RMS, masks and normalization remain in source_mapping/Methods. Schematic product, tasks, layouts, initialization profiles and weights do not claim measured results.

Measured label contrast ratios: E1 7.502, E2 4.507, E3 5.479, E4 4.854. E3 uses deeper #101820 text because the original main ink gave only 4.057; the formal expert fill is unchanged. All four now meet 4.5:1 with their chosen foregrounds.
