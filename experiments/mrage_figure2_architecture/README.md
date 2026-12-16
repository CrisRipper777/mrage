# MRAGE Figure 2 V3.1 — Simplified and Balanced Layout

Current version: **V3.1**, status: **review-ready**. Methods architecture figure; manuscript insertion awaits author review.

Run from the repository root:

```powershell
python experiments/mrage_figure2_architecture/draw_figure2.py
python experiments/mrage_figure2_architecture/verify_figure2.py
```

The default entry invokes the self-contained `draw_figure2_v3_1.py`, copied directly from the reproduced `history/v3/draw_figure2_v3.py`. It does not import V4. The canvas stays 7.1 × 4.7 in with the V3 overview, two modality paths, and lower A/B hierarchy. Only local aggregation, surrounding boxes, spacing and visual weight were refined.

- `figure2.pdf` and `figure2_v3_1.pdf` are byte-identical vector PDFs with embedded fonts.
- `figure2.svg` keeps editable text; `figure2.png` is 600 DPI; `figure2_reading_size.png` is 710 × 470 px.
- `qa/figure2_pdf_preview.png` is rasterized from the actual PDF; grayscale and V3/V3.1 and V3/V4/V3.1 comparisons are included.
- The caption, bounded source-locator index, 25-item scientific checklist and execution/file/data-flow checks accompany the figure.
- Complete V1–V4 packages remain under `history/`, including their original manifests. Versioned older files are historical, not current defaults.
- Scientific profiles and illustrative weights are unchanged. No model execution, training, new result data, or Figure 1/3/4 edits are involved.

See `design_qa_report.md` for measured changes and review limitations.
