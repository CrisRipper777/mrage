# MRAGE Figure 2 — architecture V1

Figure 2 belongs in the Methods section at the initial MRAGE overview. It communicates one core mechanism (A) and one complementary mechanism (B), with the latter's two operations kept on a single background.

## Files

- `figure2.svg`: editable text and vector shapes.
- `figure2.pdf`: vector publication file with embedded fonts.
- `figure2.png`: 600 DPI, 4260 × 2520 px.
- `figure2_reading_size.png`: 710 × 420 px reading preview.
- `draw_figure2.py`: reproducible local Python renderer.
- `caption.md`: proposed publication caption and manuscript callout.
- `source_mapping.md`: source-to-drawing semantics, exact colors, illustrative-value declarations.
- `design_qa_report.md`, `qa/export_qa.json`, `qa/layout_audit.json`: human and machine QA.
- `sources/`: Figure 2-only model/style constants and provenance; full source scripts are excluded.
- `history/v0/`: unmodified user-provided design history, including the original brief.

## Reproduce

From the repository root:

```powershell
python experiments/mrage_figure2_architecture/draw_figure2.py
```

Uses existing Python packages: matplotlib, numpy, Pillow, PyMuPDF. No training, model inference, downloads, credentials or additional installations are required. All destinations stay in this Figure 2 directory. Re-running does not touch Figures 1/3/4.

Both final vectors are 7.1 × 4.2 in. Main labels are 7.5–8.5 pt; panel titles are 9–9.5 pt. Auxiliary references and footnotes are smaller. Math uses STIX and remains vector; SVG text may require the named fonts on another computer, while the PDF embeds them.

The output is ready for author review. Insertion into the manuscript has not been performed.
