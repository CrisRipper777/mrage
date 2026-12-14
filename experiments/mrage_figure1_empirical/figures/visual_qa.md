# Figure 1 visual review

Status: **PASS for delivery / awaiting author review for manuscript insertion**.

The final `figure1.pdf` was rendered through PyMuPDF at 200 DPI and directly viewed. The 720 × 320 reading-size preview, grayscale rendering, and all three independent panels were also viewed. The reading-size image approximates 7.2 inch width at 100 screen pixels per inch; physical publication size is determined by the vector PDF, not a monitor's scaling.

- All three dataset blocks align across panels. Heatmap and dumbbell context rows share identical y coordinates; text/visual target groups stay within the corresponding blocks.
- All four filters remain visible. The global color scale is 0–100%. Best cells are selected from unrounded CSV means, and bold numbers/gold borders remain visible without adding symbols.
- Dark/white heatmap text is legible against its cell background. Gold highlight borders and bold numerals support grayscale reading.
- All 12 dumbbells and their separate gap values are legible. Open/filled endpoint markers remain distinct in grayscale. Narrow Reddit-S gaps do not collide with numeric annotations.
- All 12 gain bars begin at zero, and labels sit beyond their paired-SD error-bar caps. Upper/lower ordering, different luminance, and numeric values support grayscale interpretation.
- Panel titles use the same font, size, weight, and single-line structure. Legends, colorbar, axis labels, and data labels do not overlap. No text is clipped.
- The vector colorbar's adjacent patches use matching edge colors, removing thin seams observed in the first PDF preview.
- The standalone panels carry complete dataset and context/target labels plus their own legend/colorbar. They can be read independently.
- Four PDFs contain embedded Times New Roman regular/bold font subsets, no Type 3 fonts, and no raster image objects. All plots, including colorbars, are vector paths. Minimum text size is 7 pt.
- PDF/PNG mean absolute RGB rasterization differences at 200 DPI are below 3.4/255 for all four figures; direct inspection confirms matching content. Renderer antialiasing differences are expected.

The production script passed all data checks. Additional in-memory negative checks correctly rejected a duplicate heatmap key, a missing coverage seed, an infinite coverage value, an altered paired-gain SD, and an incomplete selected key set. These checks did not write altered values to any CSV or render them.

Input files retained their original bytes and matched the experiment manifest SHA256 before and after rendering. The source files were also checked against Git blob hashes at the specified data commit. Original experiment, model, and configuration entries are retained when the plotting files are refined; the publication step additionally checks the final remote tree and diff.

Interpretive limits are stated in the caption and README: post-hoc union coverage is not MRAGE performance, and the three post-experiment illustrative datasets do not establish universal cross-modal gains. No paper-stage acceptance is inferred from completion of this bounded plotting task.

## V2 refinement comparison

The actual V1/V2 PDF comparison, V2 reading-size preview, grayscale image, and independent-panel montage were viewed. V2 is selected at 7.2 × 3.2 inches: canvas height falls by 8.57%, but the main region increases from 1.9775 to 2.08 inches, occupying 65% rather than 56.5% of the page height. Important font sizes are unchanged. No 3.1-inch squeeze was needed after the 3.2-inch layout met the space/readability goals.

Single-line titles and removal of the combined Best filter legend reduce footer/header demand; the independent heatmap retains its key. Gold borders remain clear at 0.9 pt. Two 0.55 pt #D9E0E6 lines cross only the blank dataset gaps and keep all panels aligned. Dumbbell connectors are 1.8 pt, fixed open markers 4.5 pt, union markers 4.9 pt; bold 7.3 pt gap values remain distinct. Full two-row endpoint legends are retained because they are legible without abbreviations in the narrow panel. Cross-modal direction labels V → T / T → V match the original source/target columns; the axis explicitly states the intra-modal baseline. No bar outline was needed.

The export audit confirms every displayed number is unchanged in all four PDFs, archive bytes are unchanged, and syntax trees of the CSV loader and numerical validator match V1. The added read-only method audit confirms 36 within-seed best-filter selections, all 12 source/target mappings, and the documented 6/10 positive neighborhood combinations across all five datasets. Original data are unchanged. The shortened caption retains scope, selection, and post-hoc-coverage caveats in separate main-text notes rather than omitting them.

## V3 colormap-only refinement

The final YlGnBu PDF preview, 720 × 320 reading-size view, independent panels, full three-version side-by-side comparison, focused heatmaps, both YlGnBu border trials, and grayscale views were directly inspected. The selected candidate retains the 7.2 × 3.2 inch canvas and all V2 axes, titles, dividers, legends and type sizes. YlGnBu gives visible yellow/green–cyan–blue separation without changing linear 0–100% normalization. #E6A44E at 0.9 pt is more visible across the best cells than the old border; unrounded maxima remain bold, and black/white annotation ink reaches minimum contrast 4.661:1. Values and redundant best-value cues remain readable in grayscale.

The three requested variants and an additional border trial were actually rendered from the same data. The legacy reference matches archived V2 pixels exactly. All variant (b,c) regions match V2 pixels exactly, and final standalone (b,c) PDF/PNG files match V2 bytes exactly. The final PDF rendering equals the reviewed YlGnBu candidate. Pure black/white text is the only annotation-ink change. No new compact key was inserted into the combined footer, and the union legend stays unchanged; the caption already explains its post-hoc status.

Both V1 and V2 archives are intact. Existing data checks and source-integrity checks pass, as do actual rendered-value/highlight/color audits for all 48 cells in every alternative. PDFs remain vector paths with embedded Times New Roman, and SVG text remains editable. The preceding V2 comparison describes the archived layout refinement; the current candidate is V3.
