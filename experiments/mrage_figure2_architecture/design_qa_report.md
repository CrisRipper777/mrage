# Figure 2 V4 — integrated architecture and spatial refinement

## Layout Redesign

The independent upper overview has been removed entirely. Input → A → B → Fusion/tasks is now one architecture. A and B directly perform the pictured computations; the V3 overview() is never called. There is one projection pair, one complete expert bank, one router, one relation integration, one collaborative AGE reuse, one controlled refinement and one final fusion. The former four repeated private AGE call boxes and duplicated state pipeline are gone.

The generic (m,r) interface is one independent call per modality–relation context, not feature fusion. The visible A result is integrated separately for each modality, then becomes distinct blue/orange U_T^pri and U_V^pri ports. B has two complementary mechanisms in one parent. Its helper computations feed the actual physical-update/refinement path at the lower part of that same parent; this is not an additional complete model overview.

Canvas: **7.1 × 4.2 in**, reduced from V3's 4.7-in height without reducing the main functional label target. The permitted 4.2-in upper range was retained to avoid crowding the paired state and candidate/control ports. PNG **4260 × 2520 px at 600 DPI**, reading view **710 × 420 px**.

Four content widths are approximately 55 / 223 / 152 / 40 pt (input/A/B/output). Excluding gaps, shares are **11.7% / 47.4% / 32.3% / 8.5%**. Input/output are deliberately compact/open, giving the expert bank more width. A/B start at y=4 and end at 298, with coordinated title baselines. Between-region gaps are 8, 10 and 11 pt; side margins about 6 pt. Output is aligned to the actual final-state exit rather than filled with decorative content.

## Content Simplification

Preserved V3's coffee/text attributes, multimodal topology, opaque matrices/vectors, exact expert palette and physical initialization profiles, candidate responses, two same-context Top-2 strips, physical cross-context graph, same-node/semantic-neighbor/null choices, source strip and task glyphs.

Removed the separate overview, repeated AGE/state chains, tall Weighted mixture explanation box, full-width condition-input box and extra residual-detail frames. A compact Sigma_pi plus named pi_i input is explicitly a weighted operation. Node j has no connection to node i's result. Only one complete E1–E4 pool is drawn.

The named B^(m,r) interface selects one current relation and fans out to all four experts. A per-modality relation-integration expression visibly adds H_m, D_P and D_S. Independent scaled-sigmoid relation intensities are included in D, never drawn as two-way probabilities. Generic m is independently evaluated for T and V; the paired outputs are not copies or a concatenation of modalities.

B retains the short B1 conditioning and physical-replacement formulas. The physical update uses new D_P^col from the collaborative Shared AGE call, original H_m/P bases and U_m^pri as separate roles. It retains the private semantic term. The difference equation is the replacement explanation; there is no duplicate before/after vector table or old-physical→new-physical arrow.

Two real late candidate vectors and the three-way source strip independently enter the gated/bounded refinement. None has no feature vector. Target U_T/V^col ports explicitly supply the residual additions; F_T/F_V are the only inputs of Modality fusion. Both directions are named, without claiming all direction-specific projection parameters are tied.

## Visual Refinement

The expert pool uses a 43-pt common coefficient baseline (V3: 45), 29-pt row spacing (V3: 28), and 22 × 8 pt response vectors (V3: 24 × 9). The core glyphs remain comparable in size, rather than shrinking the entire old figure to fit. Main headings are 9–9.5 pt, functional labels generally 7.5–8.7, auxiliary labels 7–7.3. Opaque V3 glyphs, Times New Roman/STIX, contrast-aware IDs and formal Figure 3/4 colors are unchanged.

After the first actual render, the following issues were repaired:
1. Removed a source-allocation / D_P^col reference-label overlap by moving the named physical-contribution input below its operator.
2. Increased T/V state-row separation from 18 to 28 pt so state labels no longer touch the other modality's vectors.
3. Replaced the long router control line, which crossed the relation-integration column, with matching pi_i reference ports and a short dashed input into Sigma_pi.
4. Routed the generic response around its R label and ended it downward toward relation integration.
5. Removed a duplicate arrowhead on each A→B path.
6. Made the per-modality integration scope explicit, while preserving H_m as an additive term.
7. Tightened/raised the output task cluster to restore bottom margin.
8. Explicitly marked C=0 for the private calls.

Actually opened the high-resolution color output, rasterized actual PDF, 710 px view, grayscale and equal-width V3/V4 comparison. The bank remains the first visual center; A and B now form the only model path. Input and output remain quieter than the mechanisms, with no artificial background panels filling their spare area. A segment/label intersection preflight found no unrelated text crossing above its 1.2-pt reporting threshold; this supplements, rather than replaces, visual inspection.

## Scientific QA

Model blob `23cb86591281ab8827f38e9d11ab2d1f40316f77` and LP adapter blob `c9dbe4becd5b408535ec5d706c022a3cafe5feca` match V1/V2/V3 at the current parent commit. Prior exact mappings and actual code were checked. All **29** V4 checklist items are recorded with source locators. They cover integrated architecture, one bank/shared router, signed coefficients, order limits, independent contexts, all expert computation, weighted Top-2, two node examples, initial residual/nonprobabilistic relation strengths, both A outputs, early/late source states, B1-only conditioning, physical replacement/semantic retention, soft None, gated/bounded residual, both B outputs, final fusion/tasks and illustrative status.

V3 was completely archived before changes. Archive SHA-256 checks protect all prior artifacts. No model, configuration, training, experiment, result or Figure 1/3/4 is changed. Final formal/versioned V4 PDFs are byte-identical, pure vector with embedded fonts; SVG remains editable and scientific shapes remain opaque. There is no extra experiment or measured schematic output.

## Remaining Author Judgement

V4 is **review-ready**, not manuscript-final. The tradeoff is using 4.2 rather than forcing 3.5–3.9 in: compact generic-context and named-state ports preserve legibility and avoid duplicate pipelines. The explanatory generic m/r representation must be read as independent invocations, not early modality fusion. The publication source_mapping.md contains a bounded source-locator index; the detailed implementation audit is retained locally outside the publication package. No venue-specific compliance is asserted.
