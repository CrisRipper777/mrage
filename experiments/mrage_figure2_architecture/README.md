# MRAGE Figure 2 V3.3 — Conceptual Simplification

Status: final-review-ready; manuscript insertion awaits author review.

```powershell
python experiments/mrage_figure2_architecture/draw_figure2.py
python experiments/mrage_figure2_architecture/measure_refinement_density.py
python experiments/mrage_figure2_architecture/verify_figure2.py
```

Default entry: draw_figure2_v3_3.py. Standard PDF equals figure2_v3_3.pdf. The overall layout and core expert graphics are retained while lower B is abstracted into one refinement group. Full/local Final Patch comparisons and actual object-density metrics are in qa/. Detailed source checks stay local. Earlier versions remain in Git and existing archives; the new archive copies version essentials only.
