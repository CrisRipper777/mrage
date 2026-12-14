#!/usr/bin/env python3
"""Inspect exported files using already-installed PyMuPDF/Pillow; no network."""
from __future__ import annotations
import hashlib
import ast
import importlib.util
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
                assert all(s in text for s in ("(c)", "Effective coefficient", "Mean routing weight (%)",
                                               "Propagation order", "Text median", "Visual median", "k=0"))
            else:
                assert all(s in text for s in ("Routing change (pp)", "Source weight (%)", "Individual seed",
                                               "Text target", "Visual target"))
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
    archive = root / "archive/v1"
    baseline = json.loads((archive / "archive_manifest.json").read_text())
    for rel, sha in baseline["sha256"].items():
        assert hashlib.sha256((archive / rel).read_bytes()).hexdigest() == sha, "v1 archive changed"
    for name in (root / "audit").glob("*.csv"):
        assert name.read_bytes() == (archive / "audit" / name.name).read_bytes(), "Displayed statistics changed"
    old_source = ast.parse((archive / "plot_figure34.py").read_text(encoding="utf-8"))
    new_source = ast.parse((root / "plot_figure34.py").read_text(encoding="utf-8"))
    for name in ("load_and_validate", "seed_summary_check", "exact_keys", "close"):
        old = next(n for n in old_source.body if isinstance(n, ast.FunctionDef) and n.name == name)
        new = next(n for n in new_source.body if isinstance(n, ast.FunctionDef) and n.name == name)
        assert ast.dump(old) == ast.dump(new), f"Statistical function changed: {name}"
    spec = importlib.util.spec_from_file_location("figure34_plot", root / "plot_figure34.py")
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)
    selected, _, _, _ = plot.load_and_validate(root.parent)
    plot.set_style()
    fig = plot.make_figure4(selected)
    fig.canvas.draw()
    displayed = []
    extending_below_axis = 0
    for ax in (fig.axes[1], fig.axes[3]):
        for collection in ax.collections:
            assert not collection.get_clip_on(), "Seed markers remain clipped by the axes"
            offsets = np.asarray(collection.get_offsets(), dtype=float)
            displayed.extend(offsets[:, 1])
            centers = collection.get_offset_transform().transform(offsets)
            radius = (np.sqrt(collection.get_sizes()[0])/2 + collection.get_linewidths()[0]/2)*fig.dpi/72
            assert (centers[:, 0]-radius > 0).all() and (centers[:, 0]+radius < fig.bbox.width).all()
            assert (centers[:, 1]-radius > 0).all() and (centers[:, 1]+radius < fig.bbox.height).all()
            extending_below_axis += int((centers[:, 1]-radius < ax.bbox.y0).sum())
    expected = selected["4b_seeds"].mean_weight.to_numpy()*100
    assert len(displayed) == 36 and np.allclose(sorted(displayed), sorted(expected), rtol=0, atol=1e-12)
    plot.plt.close(fig)
    # Equal pixels per inch preserves physical dimensions in the v1/v2 comparison.
    for name in ("figure3", "figure4"):
        images = []
        for source in (archive, root):
            with fitz.open(source / f"{name}.pdf") as doc:
                pix = doc[0].get_pixmap(matrix=fitz.Matrix(100/72, 100/72), alpha=False)
                images.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
        from PIL import ImageDraw, ImageFont
        canvas = Image.new("RGB", (sum(im.width for im in images)+20, max(im.height for im in images)+30), "white")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.truetype(validation["font_file"], 14)
        x = 0
        for label, im in zip(("v1", "v2"), images):
            draw.text((x+8, 3), label, fill="#26313B", font=font)
            canvas.paste(im, (x, 28))
            x += im.width+20
        canvas.save(qa / f"{name}_v1_v2_comparison.png", dpi=(100, 100))
    report["v1_v2_invariance"] = {"archive_files_verified": len(baseline["sha256"]),
        "all_6_display_value_tables_byte_identical": True, "statistical_function_asts_unchanged": True,
        "all_36_seed_marker_y_coordinates_unchanged": True, "seed_markers_with_axis_clip_disabled": 36,
        "seed_markers_extending_below_axis_but_inside_page": extending_below_axis}
    report["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in root.iterdir() if p.suffix in (".pdf", ".svg", ".png")}
    (root / "export_qa_report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
