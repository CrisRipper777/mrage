# MRAGE Figure 1: empirical motivation

This directory contains the reproducible three-panel motivation figure. Only new plotting code, documentation, figures, and QA records are added. No training, original model/configuration edits, CSV/NPZ edits, or changes to Tables 2–4 / Figure 3 are part of this work.

## Source and statistics

- Repository: https://github.com/CrisRipper777/mrage
- Data snapshot / parent commit: `22dbf5006e25711a9d55e59dcf3532ca6a85a476`.
- Plot branch: `codex/mrage-figure1-plot`.
- Inputs: `../data/figure1a_plot_data.csv`, `figure1b_plot_data.csv`, `figure1c_plot_data.csv`.
- Audit inputs: `filter_probe_metrics.csv`, `node_filter_coverage.csv`, `cross_modal_probe_metrics.csv`, `cross_modal_deltas.csv`, and `../manifest.json`.
- Only `aggregation_level == per_dataset` rows are selected. Display order is **Toys, Grocery, Reddit-S** in all panels. Movies and ele-fashion remain in the original files.
- (a,b): `common_supported_validation`; (c): `physical_supported_validation`. Neither pooled nor `all_validation` rows enter the figure.
- All means and sample standard deviations are loaded directly from the existing summary CSVs; independent read-only validation checks their agreement with seeds **42, 43, 44**, with **ddof = 1**. No statistical values are hard-coded into the plotting source.

Panel (a) shows 48 absolute accuracy percentages, with one decimal place. Columns are Self/F1, Smooth/F2, Diff./F3, Multi-hop/F4. All datasets use the same **0–100%** color normalization. Exact unrounded row maxima receive bold text and a gold outline; genuine exact ties would all be highlighted. Text ink is selected by relative-luminance contrast. The CSV percentages are not multiplied by 100 again.

Panel (b) contains 12 dumbbells. Proportion-valued fixed-filter accuracy and union coverage are multiplied by 100 for display; the supplied gap is already in pp. Open slate circles and filled teal circles identify the two endpoints. A separate **Gap (pp)** column avoids annotation collisions for narrow gaps. The endpoint SDs remain in the source CSVs and are checked, but are not drawn. The horizontal point axis starts at 55%, without an axis break.

Panel (c) contains 12 gain bars and preserves six intra-modal records as audited zero references. Bar widths and error bars use `delta_vs_intra_pp_mean` and `delta_vs_intra_pp_std` directly in pp. The errors are **paired gain SDs**, not absolute accuracy SDs or across-dataset uncertainty. Zero-height baseline bars are omitted. Text and Visual identify the **target** modalities. Upper/lower bars consistently denote Same-node/Neighborhood, including in grayscale.

All required plotted metrics are finite. Structurally inapplicable NaNs in unused `delta_neighbor_minus_same` fields are preserved in the input and are not imputed or used. Each complete key set is checked; duplicate rows, missing seeds, illegal accuracy ranges, negative SDs, inconsistent deltas, or manifest hash mismatches stop execution.

## Scientific interpretation

Union coverage is the label-informed, post-hoc union of correct predictions of candidate filters. It is not deployable routing accuracy, attainable performance, or measured MRAGE improvement. These three datasets were chosen for illustration after all five datasets were evaluated, not randomly sampled. The figure cannot support claims of universally positive cross-modal gains or neighborhood superiority. In the full five-dataset experiment, neighborhood gains are positive in 6/10 dataset–target combinations; the plot does not reselect data based on a runtime threshold. See `figure1_caption.md` for an explicit caption with these boundaries.

## Visual design and outputs

- Combined canvas: **7.2 × 3.5 inches** (182.88 × 88.90 mm); scale uniformly to 175–180 mm if needed for a paper template. Minimum exported text is 7 pt; important annotations use 7.2–7.3 pt, axis labels 8 pt, panel titles 8.5 pt. At 180 mm width these remain about 6.9 pt or larger.
- Installed font used for this delivery: **Times New Roman**, from `C:/Windows/Fonts/times.ttf`. The script checks font availability before rendering and falls back in order to Nimbus Roman, Liberation Serif, STIXGeneral, DejaVu Serif. Record the actual selected font in `validation_report.json` after each run. SVG keeps editable text and needs the chosen font installed for identical appearance; PDF embeds TrueType font subsets.
- Blue `#4477AA`, teal `#2A9D8F`, orange `#CC8844`, slate `#64748B`, connector `#9AC9BE`, grid `#E2E8F0`, highlight `#C68139`, ink `#20252B`, white background.
- Sequential heatmap: `#F3F7FB`, `#DCE8F4`, `#B9D2E9`, `#87AED1`, `#5487B8`, `#326499`, `#23486F`.
- Combined outputs: `figure1.pdf` (preferred for paper), `figure1.svg` (editable), `figure1.png` (4320 × 2100 pixels, 600 DPI).
- Standalone outputs: `figure1a/b/c.pdf` and `.png`, each **3.2 × 3.5 inches**, with full dataset/context/target labels and legends.
- PDF and SVG are vector exports, including the colorbar; the PDF is not an embedded bitmap. Fonts use type 42 export, with no Type 3 fonts. All filenames preserve the full canvas rather than using a variable tight crop.
- Only the supplied reference's visual grammar is adapted: serif typography, muted academic colors, fine axes, and aligned panels. Its original values, panel claims, artwork, and textures are not reused.

The final layout differs from the initial suggestions in three ways: it uses the allowed maximum 7.2 × 3.5 inch canvas for readable rows; the dumbbell gap uses a separate numeric column; and panel (c) extends to **13.5 pp**, retaining ticks 0,3,6,9,12, to leave room for the +10.4 label beyond its error cap. It still starts at zero and does not truncate any bar. Panel widths are adjusted for the gap column and target labels, while all dataset blocks share the same vertical coordinates.

## Reproduce

Use an existing Python environment with Matplotlib, pandas, NumPy. The actual local command, from the repository root, was:

```shell
python scripts/plot_mrage_figure1.py --input-dir experiments/mrage_figure1_empirical/data --output-dir experiments/mrage_figure1_empirical/figures --datasets Toys Grocery Reddit-S --dpi 600 --formats pdf svg png
```

Defaults produce the same selection and outputs, including when invoked from another current directory. Supported arguments are `--input-dir`, `--output-dir`, `--datasets`, `--dpi`, `--formats`, `--font-family`. The Agg backend supports headless operation. A server with the research environment can instead use:

```shell
conda run -n yhf_env env PYTHONPATH=. python scripts/plot_mrage_figure1.py --datasets Toys Grocery Reddit-S --dpi 600
```

Local export audit used the already-installed PyMuPDF and Pillow (optional QA dependencies):

```shell
python scripts/qa_mrage_figure1.py
```

`validation_report.json` records source hashes, selected scopes, sample counts, seed agreement, actual font, environment versions, dimensions, output hashes, and unchanged-input checks. `export_qa_report.json` verifies PDF dimensions, embedded fonts, absence of raster images/Type 3 fonts, text bounds, PNG size/DPI, editable SVG text, and PDF/PNG rasterization agreement. `qa/` contains actual PDF renderings, a reading-size preview, a grayscale view, and a standalone-panel montage. These automated checks accompany direct visual inspection; they do not replace it.

Git CLI cloning could not connect from the execution host. The exact input files were obtained through the connected GitHub tool, verified by Git blob SHA against the specified commit, and then additionally checked against the experiment manifest SHA256 hashes. A new remote branch was created at the exact parent commit. Publishing adds only the listed new plotting artifacts onto that immutable base tree, followed by a remote diff and source-tree audit; no existing local checkout or uncommitted research work is overwritten.

The delivered files are ready for author review. Manuscript insertion remains an author decision; this plotting task does not certify earlier research stages or journal-specific formatting requirements beyond the supplied brief.
