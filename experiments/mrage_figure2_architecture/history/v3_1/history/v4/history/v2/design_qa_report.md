# MRAGE Figure 2 V2 — scientific architecture visual redesign

## Scope and scientific source

Parent: `866d5d2222b40247739fa6a8bd92ace6c32d3865`, branch `codex/mrage-figure2-architecture`. Remote model blob `23cb86591281ab8827f38e9d11ab2d1f40316f77` and LP adapter blob `c9dbe4becd5b408535ec5d706c022a3cafe5feca` still match V1. Previously read source and V1 mappings remain valid. The actual V1 vector/raster outputs and formal Figure 1/3/4 previews were inspected. No model, configuration, experiment, result or protected figure is edited. No new training or inference.

V1 output, renderer, constants, caption, source map, QA and manifest were archived before redesign into `history/v1/`. V0 remains in `history/v0/`. Only Figure 2 constants are packaged, not full unrelated source scripts.

## V1 issues and layout selection

V1 relied on repeated boxes, implementation sentences, four residual-transform labels, a router-input formula and three late-stage input lines. Expert outputs were visually weak. The KNN phrase beneath all relation thumbnails risked applying to P.

Two layout concepts were compared during planning: a single horizontal mechanisms row, and a compact overview above a larger A/smaller B. The single-row idea left too little space for readable candidate glyphs and expert responses. The hierarchical option was selected. A shorter-height layout would crowd the two B operations, so the permitted 4.2-in height was retained; no unrendered compact layout is claimed to have passed QA.

## Main redesign

- Removed the standalone MRAGE title, large upper tinted containers, repeated sentences, explicit routing percentages, normalization formulas, B0 LayerNorm, detailed router inputs and Q/K/V prose.
- The overview now uses pre-extracted feature matrices, projection glyphs, independent P/S_m calls, initial-H residual addition, compact B operations, final modality matrices, fusion, Z and NC/LP task glyphs.
- Added a multimodal graph with text and schematic cup attributes. No modality encoder or claimed dataset image is introduced.
- The shared bank uses large signed physical initialization profiles with explicit zero lines and four 22 × 9 pt candidate response vectors. Baseline width grows from roughly 32 to 46 pt; coefficient scale from 9 to 22 pt.
- Repeated transform labels become one annotation, denoting common form, not shared MLP parameters.
- A graphical node/neighborhood, T/P and C input conditions a parallel node-wise Router. Two same-context strips show different expert pairs. Only node i conditions the displayed combination; all four responses exist.
- Observed P is clearly separated from feature-KNN S_T/S_V. Physical bases show B0–B3, semantic B0/B1 only. Faint physical supports are conceptual, not exact hop shells.
- Early cross becomes a source H_s physical neighborhood, context C, separate basis/router conditioning, reused A and two additive contribution rows. Only physical contribution changes.
- Late cross becomes three parallel source glyphs, a blue/orange/gray soft strip, a gated/bounded update and explicit target-Ucol residual addition. None is abstention.
- Technical details moved to source_mapping.md; they were not removed from the scientific account.

## Final dimensions and hierarchy

7.1 × 4.2 in; PDF 511.2 × 302.4 pt; PNG 4260 × 2520 px at 600 DPI (PNG metadata approximately 599.9988). Reading preview 710 × 420 px.

A occupies 321 × 210 pt; B 171 × 210 pt, a 1.88:1 area ratio. Approximate canvas shares: A 43.6%, B 23.2%, overview 25%. Main labels 7.5–9 pt; A title 10, B title 9. Auxiliary labels 7–7.2; only four coefficient-order digits are 6.8 pt. Font: Times New Roman with STIX math, matching the formal style.

Exact expert/modality/source colors are retained. IDs, P/S symbols, source names and glyph types supplement color.

## Text burden and density

`qa/text_comparison.json` compares both versions using the same lexical rule: strip LaTeX command names, then count alphabetic runs including variable letters. This is a reproducible burden proxy, not a linguistic readability score. Text objects are counted separately. The lexical burden falls by about 40%; many retained text objects are necessary short state labels replacing long explanations.

## Scientific and visual QA

The 21 supplied scientific criteria were reviewed against unchanged source and V1 mapping; see `qa/scientific_checklist.json`. All pass: one bank; signed coefficients; correct orders; all four responses; node-wise Top-2; independent relation strengths and initial residual; correct early source and first-order-only modification; explicit router conditioning; physical replacement; semantic retention; correct late states and source relation; soft None; controlled residual; final-state fusion; downstream tasks; illustrative graphics.

Opened and reviewed the actual color output, 710 px output, grayscale output and rasterized actual PDF. Checked core-bank prominence, signed profiles, node-specific weights, A reuse, three source meanings, state references, arrowheads, arithmetic and final-size legibility. Local arrow/text issues identified during drafting were corrected. The grouping backgrounds and boundaries are lighter and fewer than V1, while graphical objects carry more information.

Automatic preflight reports no glyph warning, canvas clipping, box overflow or text-bbox overlap candidate. PDF has zero raster image objects and embedded fonts; SVG retains editable text. The verifier checks actual files, illustrative weight declarations and full V1 archive integrity. Automated checks supplement manual review.

## Remaining author judgement

The tradeoff is retaining 4.2-in height for readable source glyphs/state references. Schematics and weights do not represent new observations. Projection/RMS, masks, coefficient normalization, complete router inputs and Q/K/V details belong in Methods/source mapping. V2 is **review-ready**, not manuscript-final, awaiting author review for later insertion.

## Local file handling

The old local figure2.pdf is held open by a reader. It was preserved rather than forcibly closing the reader. The verified V2 is also available as figure2_v2.pdf; remote figure2.pdf and the review ZIP are normalized to those same V2 bytes. The export audit records whether the local canonical copy succeeded. This is a filename-availability limitation, not a rendering or scientific-QA failure.
