# MRAGE Figure 2 V2 — review-ready

The Methods overview emphasizes **shared multi-order graph experts + context-conditioned node-wise routing**. Cross-modal enhancement is one subordinate parent region with two operations.

Run from the repository root:

```powershell
python experiments/mrage_figure2_architecture/draw_figure2.py
python experiments/mrage_figure2_architecture/verify_figure2.py
```

Existing dependencies: Python, matplotlib, numpy, Pillow, PyMuPDF. No training, inference, network request or installation.

- `draw_figure2_v2.py`: composition/exports; `vector_primitives.py`: shared vector primitives and layout audit. `draw_figure2.py` is the default V2 entry.
- `figure2.svg`, `figure2.pdf`, `figure2.png`: editable SVG, vector PDF with embedded fonts, 600 DPI PNG (4260 × 2520 px), 7.1 × 4.2 in.
- `figure2_reading_size.png`: 710 × 420 px.
- `qa/figure2_v1_v2_comparison.png`, `qa/figure2_grayscale.png`, `qa/figure2_pdf_preview.png`: comparison at equal width, grayscale, actual PDF preview.
- `caption.md`, `source_mapping.md`, `design_qa_report.md`: caption, exact scientific mapping and review.
- `sources/`: Figure 2-only constants and source locators; no full model or protected-figure scripts.
- `history/v1/`: complete prior V1 delivery, independently reproducible there. Unchanged V0 remains in `history/v0/`.

V2 is **review-ready**, not manuscript-final. It has not been inserted into a manuscript. SVG editing elsewhere may require Times New Roman/STIX; the PDF embeds fonts.

## Local PDF reader lock

If the old local figure2.pdf is open in a reader, the renderer writes figure2_v2.pdf and reports canonical_pdf_updated=false. The remote canonical figure2.pdf and the review ZIP use the verified V2 bytes. The old local file is preserved until its reader is closed; this does not block V2 rendering or publication.
