# Figure 2 V1 — design and QA report

## Outcome

Created one explanatory architecture figure with a compact upper pipeline and lower A/B details. A is wider (306 pt), B narrower (186 pt). B uses one unified background and two internal operation labels. No model, configuration, experimental result or formal Figure 1/3/4 file was edited. The supplied V0 is retained under `history/v0/`.

The source model blob exactly matches the brief (`23cb86591281ab8827f38e9d11ab2d1f40316f77`). The Figure 3/4 palette was read from the formal renderer rather than inferred from V0. In particular, E1 was changed from V0's slate to the actual formal `#BBC4CD`.

## Scientific checks

- P and S are separate calls with the same original H, followed by independent scaled-sigmoid relation strengths and an H residual.
- Exactly one four-expert bank is shown. Router and response paths are parallel. All expert outputs are calculated; only the combination is Top-2. Bars show signed physical initialization coefficients and a zero baseline; they are not training outcomes or named frequency-band filters.
- Semantic bases are only orders 0/1. Orders 2/3 are unavailable, not learned zeros. The coefficient truncation and absolute-sum normalization are explicit; details are in `source_mapping.md`.
- The two illustrative node rows use the same context and different expert pairs. Node i uses E2=.6 and E4=.4, matching the weighted sum. Segment expert labels supplement color for grayscale readability.
- C is derived from opposite INITIAL H through projection, P aggregation and RMS alignment. It modifies only B1 and conditions the shared router. The contribution replacement formula retains the semantic contribution and avoids physical double counting.
- Refinement states the target Ucol query/residual, opposite Upri key/same-node source, source S neighborhood and the projected 0.7 H + 0.3 Upri attention value. None is a soft abstention option. Acceptance, channel gating and norm bounding precede a residual update to F.
- NC/LP output is supported at the architecture level: the separate existing `mrage_lp.py` subclass enables sampled LP and shares the encoder. No LP experiment was run for this drawing.

## Export and visual QA

- Physical size: 7.1 × 4.2 inches; PDF 511.2 × 302.4 pt.
- Submission PNG: 4260 × 2520 px, 600 DPI (PNG metadata approximately 599.9988 because pixels-per-meter is integer).
- Reading preview: 710 × 420 px. Also delivered a larger preview, a PDF-rendered preview and grayscale preview.
- Actual fonts: Times New Roman and STIX math. Main labels 7.5–8.5 pt; titles 9–10.5 pt. Auxiliary references / footnotes 6.5–7.1 pt. No dense implementation paragraph was added to the figure to meet the size constraint.
- SVG retains editable text; PDF contains no raster image objects. All PDF fonts are embedded.
- The final renderer's automatic audit reports zero missing-glyph warnings, canvas clipping, box-text overflows and text-bbox overlap candidates.
- Manually inspected the full color figure, the 710 px reading view, grayscale view and the rasterized actual PDF. Checked graph node consistency, coefficient signs/zero baselines, source/target stage labels, arrow endpoints, A/B hierarchy, superscripts/subscripts, panel spacing and footer boundaries.
- `verify_figure2.py` independently opens the delivered SVG/PDF/PNG files, checks the extracted constants’ recorded source identities, dimensions, fonts, colors and routing declarations. The full source blob identities were checked during the read-only local extraction audit. It does not run training or assert experimental performance.

## Deliberate limits / remaining review

- Graph layouts, feature matrices and routing weights are schematic. Only coefficient mini profiles derive from actual initialization, and these too are labelled illustrative. No mechanism outcome or metric is claimed.
- The framework compresses support masks, source availability, training dropout, rho/gamma scales and the full selector inputs. `source_mapping.md` records the exact semantics and should be used with the Methods equations.
- Circled A is a shared-operator reference, not a dataflow stage. Dashed arrows indicate conditioning/weights, not feature flow or execution order.
- The target venue was not specified; physical dimensions follow the brief, without claiming venue-specific compliance. Another machine may need Times New Roman/STIX to edit the SVG with identical typography; the PDF is self-contained.
- This is a reviewable V1. Final author approval for manuscript insertion remains pending. No manuscript insertion or paper-stage acceptance is claimed.

## Version control

Publish under `codex/mrage-figure2-architecture`, based on `ab029a619a40f524392a8c340063e78690824f5e` of `codex/mrage-figure34-plotting`. Only additions under `experiments/mrage_figure2_architecture/` are permitted in this delivery. The verified resulting commit and file-tree comparison are recorded in the local `delivery_status_figure2.json` after publication.

## Publication scope adjustment

Automatic approval review rejected upload of the complete Figure 3/4 plotting script because it exceeded the Figure 2-only scope. The rejected full script is not included in the published tree. The same conservative boundary is applied to model snapshots: only independently useful Figure 2 constants, recorded source blob identities and a source map are shipped. Full read-only audit copies remain outside this delivery directory locally. This change preserves all figure content and reproducibility while excluding unrelated plotting code and dataset details.
