# Figure 1 visual review

Status: **PASS for delivery / awaiting author review for manuscript insertion**.

The final `figure1.pdf` was rendered through PyMuPDF at 200 DPI and directly viewed. The 720 × 350 reading-size preview, grayscale rendering, and all three independent panels were also viewed. The reading-size image approximates 7.2 inch width at 100 screen pixels per inch; physical publication size is determined by the vector PDF, not a monitor's scaling.

- All three dataset blocks align across panels. Heatmap and dumbbell context rows share identical y coordinates; text/visual target groups stay within the corresponding blocks.
- All four filters remain visible. The global color scale is 0–100%. Best cells are selected from unrounded CSV means, and bold numbers/gold borders remain visible without adding symbols.
- Dark/white heatmap text is legible against its cell background. Gold highlight borders and bold numerals support grayscale reading.
- All 12 dumbbells and their separate gap values are legible. Open/filled endpoint markers remain distinct in grayscale. Narrow Reddit-S gaps do not collide with numeric annotations.
- All 12 gain bars begin at zero, and labels sit beyond their paired-SD error-bar caps. Upper/lower ordering, different luminance, and numeric values support grayscale interpretation.
- Panel titles use the same font, size, weight, and two-line structure. Legends, colorbar, axis labels, and data labels do not overlap. No text is clipped.
- The vector colorbar's adjacent patches use matching edge colors, removing thin seams observed in the first PDF preview.
- The standalone panels carry complete dataset and context/target labels plus their own legend/colorbar. They can be read independently.
- Four PDFs contain embedded Times New Roman regular/bold font subsets, no Type 3 fonts, and no raster image objects. All plots, including colorbars, are vector paths. Minimum text size is 7 pt.
- PDF/PNG mean absolute RGB rasterization differences at 200 DPI are below 3.1/255 for all four figures; direct inspection confirms matching content. Renderer antialiasing differences are expected.

The production script passed all data checks. Additional in-memory negative checks correctly rejected a duplicate heatmap key, a missing coverage seed, an infinite coverage value, an altered paired-gain SD, and an incomplete selected key set. These checks did not write altered values to any CSV or render them.

Input files retained their original bytes and matched the experiment manifest SHA256 before and after rendering. The source files were also checked against Git blob hashes at the specified data commit. All original remote entries are retained when the new figure files are added; the publication step additionally checks the final remote tree and diff.

Interpretive limits are stated in the caption and README: post-hoc union coverage is not MRAGE performance, and the three post-experiment illustrative datasets do not establish universal cross-modal gains. No paper-stage acceptance is inferred from completion of this bounded plotting task.
