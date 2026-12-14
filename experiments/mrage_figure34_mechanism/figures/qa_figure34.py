#!/usr/bin/env python3
"""Inspect exported files using already-installed PyMuPDF/Pillow; no network."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageOps
import pymupdf as fitz


def main():
    root = Path(__file__).resolve().parent
    qa = root / "qa"
    qa.mkdir(exist_ok=True)
    report = {"status": "PASS", "exports": {}}
    validation = json.loads((root / "data_validation.json").read_text())
    for name in ("figure3", "figure4"):
        with fitz.open(root / f"{name}.pdf") as doc:
            assert len(doc) == 1
            page = doc[0]
            size = [page.rect.width/72, page.rect.height/72]
            assert np.allclose(size, validation["dimensions_inches"][name], atol=1e-5)
            assert not page.get_images(full=True), "Raster objects in vector PDF"
            fonts = []
            for font in page.get_fonts(full=True):
                xref, _, kind, family = font[:4]
                assert "Type3" not in kind and "Type 3" not in kind
                assert doc.extract_font(xref)[3], "Font is not embedded"
                fonts.append({"name": family, "type": kind, "embedded": True})
            spans = [s for b in page.get_text("dict")["blocks"] if "lines" in b
                     for line in b["lines"] for s in line["spans"] if s["text"].strip()]
            assert min(s["size"] for s in spans) >= 7.49
            for s in spans:
                x0, y0, x1, y1 = s["bbox"]
                assert x0 >= 0 and y0 >= 0 and x1 <= page.rect.width and y1 <= page.rect.height, s["text"]
            # Actual text rectangles must not overlap; includes dataset/axis labels and legends.
            overlaps = []
            for i, a in enumerate(spans):
                for b in spans[i+1:]:
                    inter = fitz.Rect(a["bbox"]) & fitz.Rect(b["bbox"])
                    if not inter.is_empty and inter.width > .5 and inter.height > .5:
                        overlaps.append([a["text"], b["text"], list(inter)])
            assert not overlaps, f"Overlapping PDF text: {overlaps}"
            text = page.get_text()
            assert all(s in text for s in ("Grocery", "Reddit-S", "(a)", "(b)"))
            assert "Figure 3:" not in text and "Figure 4:" not in text
            if name == "figure3":
                assert all(s in text for s in ("(c)", "Effective coefficient", "Mean routing weight (%)", "Propagation order", "Median"))
            else:
                assert all(s in text for s in ("Routing change (pp)", "Source weight (%)", "Individual seed"))
            pix = page.get_pixmap(matrix=fitz.Matrix(200/72, 200/72), alpha=False)
            pdf_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            pdf_img.save(qa / f"{name}_pdf_preview.png", dpi=(200, 200))
            pdf_img.resize((710, round(710*size[1]/size[0])), Image.Resampling.LANCZOS).save(
                qa / f"{name}_reading_size.png", dpi=(100, 100))
            ImageOps.grayscale(pdf_img).save(qa / f"{name}_grayscale.png", dpi=(200, 200))
            with Image.open(root / f"{name}.png") as im:
                assert im.size == tuple(round(v*600) for v in size)
                assert all(abs(v-600) < .1 for v in im.info["dpi"])
                assert im.convert("RGB").getpixel((0, 0)) == (255, 255, 255)
                small = im.convert("RGB").resize(pdf_img.size, Image.Resampling.LANCZOS)
                mae = float(abs(np.asarray(small, dtype=float)-np.asarray(pdf_img, dtype=float)).mean())
                assert mae < 8, "Inconsistent PDF/PNG layout"
                pixels = list(im.size)
            svg = ET.parse(root / f"{name}.svg").getroot()
            assert not list(svg.iter("{http://www.w3.org/2000/svg}image"))
            texts = list(svg.iter("{http://www.w3.org/2000/svg}text"))
            assert len(texts) > 20, "SVG lacks editable text"
            svg_inches = [float(svg.attrib[k].removesuffix("pt"))/72 for k in ("width", "height")]
            assert np.allclose(svg_inches, size, atol=1e-5)
            report["exports"][name] = {"size_inches": size, "png_pixels": pixels, "png_dpi": 600,
                "fonts": fonts, "minimum_text_pt": min(s["size"] for s in spans),
                "text_bounds_passed": True, "text_overlap_count": len(overlaps),
                "pdf_raster_objects": 0, "svg_raster_objects": 0, "svg_editable_text_nodes": len(texts),
                "pdf_vector_paths": len(page.get_drawings()), "pdf_png_mean_abs_rgb_difference": mae}
    report["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in root.iterdir() if p.suffix in (".pdf", ".svg", ".png")}
    (root / "export_qa_report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
