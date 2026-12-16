# MRAGE Figure 2 V4 — integrated architecture, review-ready

```powershell
python experiments/mrage_figure2_architecture/draw_figure2.py
python experiments/mrage_figure2_architecture/verify_figure2.py
```

Existing packages: Python, matplotlib, numpy, Pillow, PyMuPDF. No training, inference, installation or network request.

- `draw_figure2_v4.py` defines the integrated layout and imports the unchanged opaque glyph primitives from `draw_figure2_v3.py`. The V3 overview/body renderers are not called.
- `figure2.pdf` and `figure2_v4.pdf` are byte-identical vector PDFs with embedded fonts.
- `figure2.svg`: editable text/vectors. PNG: 600 DPI, 4260 × 2520 px. Size: 7.1 × 4.2 in.
- Reading view: 710 × 420 px. Color, grayscale, actual PDF and V3/V4 side-by-side previews are in `qa/`.
- Caption, source-locator index, 29-item scientific checklist, data-flow and geometry/file checks accompany the figure.
- `history/v3/` preserves the complete V3 delivery and its nested histories. Earlier V1/V2/V0 archives remain intact.
- `sources/` contains only Figure 2 constants and source locators.

Only the default/current figure2 outputs and versioned V4 PDF are formal V4 deliverables. Older version-labelled scripts/PDFs are retained for traceability. State is **review-ready**, pending author review for manuscript insertion.
