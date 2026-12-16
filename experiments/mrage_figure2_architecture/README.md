# MRAGE Figure 2 V3 — review-ready

```powershell
python experiments/mrage_figure2_architecture/draw_figure2.py
python experiments/mrage_figure2_architecture/verify_figure2.py
```

Existing dependencies: Python, matplotlib, numpy, Pillow, PyMuPDF. No training, inference, installation or network request.

- `draw_figure2_v3.py`: self-contained composition, opaque vector primitives, data/control audit and exports. Default entry is `draw_figure2.py`.
- `figure2.pdf` and `figure2_v3.pdf`: byte-identical vector PDFs with embedded fonts.
- `figure2.svg`: editable text/vectors. `figure2.png`: 600 DPI, 4260 × 2820 px. Size 7.1 × 4.7 in.
- `figure2_reading_size.png`: 710 × 470 px.
- `qa/figure2_v2_v3_comparison.png`: equal-width side-by-side comparison. Color, grayscale and actual PDF previews are also in `qa/`.
- Caption, source mapping, design review, 26-item checklist and export verification accompany the outputs.
- `history/v2/`: complete V2 delivery, including its correct canonical V2 PDF and sources/QA. V1/V0 are also preserved.
- `sources/`: Figure 2-only constants and source locators; no full model or protected plotting scripts.

Version-labelled V2 assets are historical, not the default output. Current formal figure2.pdf is V3 and matches figure2_v3.pdf. V3 is **review-ready**, not manuscript-final. No manuscript insertion has occurred.
