# MRAGE Figure 1: empirical motivation

This directory contains the reproducible three-panel motivation figure, visually refined as V2. Only plotting code, documentation, figures, and QA records are changed or added. No training, original model/configuration edits, CSV/NPZ edits, or changes to Tables 2–4 / Figure 3 are part of this work. V1 is preserved byte-for-byte in `archive/v1`, from commit `0ca17acfa0d93f028c83afae8ef3b700cd2ee06a`; its manifest also covers the original scripts and QA files.

## Source and statistics

- Repository: https://github.com/CrisRipper777/mrage
- Experiment data snapshot: `22dbf5006e25711a9d55e59dcf3532ca6a85a476`. V2 plotting parent: `0ca17acfa0d93f028c83afae8ef3b700cd2ee06a`.
- Plot branch: `codex/mrage-figure1-plot`.
- Inputs: `../data/figure1a_plot_data.csv`, `figure1b_plot_data.csv`, `figure1c_plot_data.csv`.
- Audit inputs: `filter_probe_metrics.csv`, `node_filter_coverage.csv`, `cross_modal_probe_metrics.csv`, `cross_modal_deltas.csv`, and `../manifest.json`.
- Only `aggregation_level == per_dataset` rows are selected. Display order is **Toys, Grocery, Reddit-S** in all panels. Movies and ele-fashion remain in the original files.
- (a,b): `common_supported_validation`; (c): `physical_supported_validation`. Neither pooled nor `all_validation` rows enter the figure.
- All means and sample standard deviations are loaded directly from the existing summary CSVs; independent read-only validation checks their agreement with seeds **42, 43, 44**, with **ddof = 1**. No statistical values are hard-coded into the plotting source.

Panel (a) shows 48 absolute accuracy percentages, with one decimal place. Columns are Self/F1, Smooth/F2, Diff./F3, Multi-hop/F4. All datasets use the same **0–100%** color normalization. Exact unrounded row maxima receive bold text and a gold outline; genuine exact ties would all be highlighted. Text ink is selected by relative-luminance contrast. The CSV percentages are not multiplied by 100 again.

Panel (b) contains 12 dumbbells. Proportion-valued fixed-filter accuracy and union coverage are multiplied by 100 for display; the supplied gap is already in pp. Best fixed-filter accuracy selects the best fixed candidate **within each seed** before aggregating over seeds. Open slate circles and filled teal circles identify the two endpoints. A separate **Gap (pp)** column avoids annotation collisions for narrow gaps. The endpoint SDs remain in the source CSVs and are checked, but are not drawn. The horizontal point axis remains 55–100%, without an axis break.

Panel (c) contains 12 gain bars and preserves six intra-modal records as audited zero references. Bar widths and error bars use `delta_vs_intra_pp_mean` and `delta_vs_intra_pp_std` directly in pp. The errors are **paired gain SDs**, not absolute accuracy SDs or across-dataset uncertainty. Zero-height baseline bars are omitted. **V → T** denotes visual auxiliary information for the text target, and **T → V** text auxiliary information for the visual target. These are source-to-target modality labels, not learned directional routing or a new experiment. Upper/lower bars consistently denote Same-node/Neighborhood, including in grayscale.

All required plotted metrics are finite. Structurally inapplicable NaNs in unused `delta_neighbor_minus_same` fields are preserved in the input and are not imputed or used. Each complete key set is checked; duplicate rows, missing seeds, illegal accuracy ranges, negative SDs, inconsistent deltas, or manifest hash mismatches stop execution.

## Scientific interpretation

Union coverage is the label-informed, post-hoc union of correct predictions of candidate filters. It is not deployable routing accuracy, attainable performance, or measured MRAGE improvement. These three datasets were chosen for illustration after all five datasets were evaluated, not randomly sampled. The figure cannot support claims of universally positive cross-modal gains or neighborhood superiority. In the full five-dataset experiment, neighborhood gains are positive in 6/10 dataset–target combinations; the plot does not reselect data based on a runtime threshold. See `figure1_caption.md` for an explicit caption with these boundaries.

## Visual design and outputs

- Combined canvas: **7.2 × 3.2 inches** (182.88 × 81.28 mm); scale uniformly to 175–180 mm if needed for a paper template. Minimum exported text remains 7 pt; important annotations remain 7.2–7.3 pt, axis labels 8 pt, panel titles 8.5 pt. At 180 mm width these remain about 6.9 pt or larger.
- Installed font used for this delivery: **Times New Roman**, from `C:/Windows/Fonts/times.ttf`. The script checks font availability before rendering and falls back in order to Nimbus Roman, Liberation Serif, STIXGeneral, DejaVu Serif. Record the actual selected font in `validation_report.json` after each run. SVG keeps editable text and needs the chosen font installed for identical appearance; PDF embeds TrueType font subsets.
- Blue `#4477AA`, teal `#2A9D8F`, orange `#CC8844`, slate `#64748B`, connector `#9AC9BE`, grid `#E2E8F0`, highlight `#C68139`, ink `#20252B`, white background.
- Sequential heatmap: `#F3F7FB`, `#DCE8F4`, `#B9D2E9`, `#87AED1`, `#5487B8`, `#326499`, `#23486F`.
- Combined outputs: `figure1.pdf` (preferred for paper), `figure1.svg` (editable), `figure1.png` (4320 × 1920 pixels, 600 DPI).
- Standalone outputs: `figure1a/b/c.pdf` and `.png`, each **3.2 × 3.2 inches**, with full dataset/context/direction labels and legends; PNG dimensions are 1920 × 1920.
- PDF and SVG are vector exports, including the colorbar; the PDF is not an embedded bitmap. Fonts use type 42 export, with no Type 3 fonts. All filenames preserve the full canvas rather than using a variable tight crop.
- Only the supplied reference's visual grammar is adapted: serif typography, muted academic colors, fine axes, and aligned panels. Its original values, panel claims, artwork, and textures are not reused.

V2 reduces canvas height by **8.57%**, while increasing the main plotting-region height from **1.9775 to 2.08 inches**. The body occupies **65%** of the canvas height, versus **56.5%** in V1. Titles are single-line, vertically aligned: `(a) Context-dependent filtering`, `(b) Node-wise filter coverage`, `(c) Cross-modal gains`. Two continuous **#D9E0E6, 0.55 pt** separators run through the blank dataset gaps across the combined figure; independent panels have matching local separators. Row alignment is retained exactly.

Heatmap best-value borders are **0.9 pt**, and the combined Best filter legend is removed; the standalone heatmap retains that legend. The colorbar is repositioned into the compact footer. Dumbbell connectors are **1.8 pt**, open fixed markers remain **4.5 pt**, filled union markers are **4.9 pt**, and **7.3 pt** gap values are bold. The two-row full-label legend is retained to avoid crowding the narrow panel. Axis labels are `Coverage (%)` and `Gain over intra-modal (pp)`. Panel (c) retains its **0–13.5 pp** range and ticks 0,3,6,9,12, preserving label clearance beyond error caps. All data positions, normalization, error values, colors and numerical formatting remain unchanged. No extra bar outlines were needed after actual render inspection.

## Reproduce

Use an existing Python environment with Matplotlib, pandas, NumPy. The actual local command, from the repository root, was:

```shell
python scripts/plot_mrage_figure1.py --dpi 600
```

Defaults produce the same selection and outputs, including when invoked from another current directory. Supported arguments are `--input-dir`, `--output-dir`, `--datasets`, `--dpi`, `--formats`, `--font-family`. The Agg backend supports headless operation. A server with the research environment can instead use:

```shell
conda run -n yhf_env env PYTHONPATH=. python scripts/plot_mrage_figure1.py --datasets Toys Grocery Reddit-S --dpi 600
```

Local export audit used the already-installed PyMuPDF and Pillow (optional QA dependencies):

```shell
python scripts/qa_mrage_figure1.py
```

`validation_report.json` records source hashes, selected scopes, sample counts, seed agreement, actual font, environment versions, dimensions, output hashes, and unchanged-input checks. `export_qa_report.json` verifies PDF dimensions, embedded fonts, absence of raster images/Type 3 fonts, text bounds, PNG size/DPI, editable SVG text, and PDF/PNG rasterization agreement. V2 additionally verifies the entire V1 archive, unchanged displayed numeric values in all four PDFs, unchanged CSV-loading/validation function syntax trees, directional labels, and no reduction of minimum text size. `qa/` contains actual PDF renderings, a **720 × 320** reading-size preview, a grayscale view, a standalone-panel montage, and **`figure1_v1_v2_comparison.png`**. The comparison uses the same pixel density and figure width, preserving the physical height difference. These automated checks accompany direct visual inspection; they do not replace it.

Git CLI cloning could not connect from the execution host. The exact input files were obtained through the connected GitHub tool, verified by Git blob SHA against the specified experiment commit, and additionally checked against the experiment manifest SHA256 hashes. V2 continues on the same plotting branch with an expected-head, non-force update. Publishing changes only plotting artifacts, adds the V1 archive/comparison, and is followed by a remote diff/source-tree audit; no existing local checkout or uncommitted research work is overwritten.

The delivered files are ready for author review. Manuscript insertion remains an author decision; this plotting task does not certify earlier research stages or journal-specific formatting requirements beyond the supplied brief.
