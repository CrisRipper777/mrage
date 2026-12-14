#!/usr/bin/env python3
"""Optional export QA using already-installed PyMuPDF and Pillow; no network."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import re
from pathlib import Path
import xml.etree.ElementTree as ET
import pymupdf as fitz
from PIL import Image, ImageOps, ImageDraw, ImageFont
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir",type=Path,default=Path(__file__).resolve().parents[1]/"experiments/mrage_figure1_empirical/figures")
    args=parser.parse_args()
    root=args.figure_dir
    qa=root/"qa"
    qa.mkdir(exist_ok=True)
    report={"status":"PASS","exports":{},"automated_checks_only":True}
    previews=[]
    for name in ("figure1","figure1a","figure1b","figure1c"):
        doc=fitz.open(root/f"{name}.pdf")
        assert len(doc)==1
        page=doc[0]
        fonts=[]
        for font in page.get_fonts(full=True):
            xref,extension,kind,basefont=font[:4]
            embedded=bool(doc.extract_font(xref)[3])
            assert embedded and "Type3" not in kind and "Type 3" not in kind
            fonts.append(dict(name=basefont,type=kind,embedded=embedded))
        assert not page.get_images(full=True), "Unexpected raster image in vector PDF"
        assert len(page.get_drawings())>0
        text=page.get_text()
        assert all(label in text for label in ("Toys","Grocery","Reddit-S"))
        if name in ("figure1","figure1c"):
            assert text.count("V → T")==3 and text.count("T → V")==3
        if name=="figure1":
            assert "Best filter" not in text
        if name=="figure1a":
            assert "Best filter" in text
        spans=[s for b in page.get_text("dict")["blocks"] if "lines" in b for l in b["lines"] for s in l["spans"]]
        assert min(s["size"] for s in spans)>=6.5
        for span in spans:
            x0,y0,x1,y1=span["bbox"]
            assert x0>=-.5 and y0>=-.5 and x1<=page.rect.width+.5 and y1<=page.rect.height+.5, span["text"]
        pix=page.get_pixmap(matrix=fitz.Matrix(200/72,200/72),alpha=False)
        pdf_image=Image.frombytes("RGB",[pix.width,pix.height],pix.samples)
        pdf_image.save(qa/f"{name}_pdf_preview.png",dpi=(200,200))
        with Image.open(root/f"{name}.png") as im:
            expected=(round(page.rect.width/72*600),round(page.rect.height/72*600))
            assert im.size==expected
            assert all(abs(v-600)<.1 for v in im.info["dpi"])
            png_small=im.convert("RGB").resize(pdf_image.size,Image.Resampling.LANCZOS)
            mae=float(np.abs(np.asarray(pdf_image,dtype=float)-np.asarray(png_small,dtype=float)).mean())
            assert mae<8, "PDF/PNG rasterizations differ unexpectedly"
            raster_size=list(im.size)
        report["exports"][name]=dict(page_inches=[round(page.rect.width/72,4),round(page.rect.height/72,4)],
            fonts=fonts,raster_images=0,vector_drawing_paths=len(page.get_drawings()),
            png_pixels=raster_size,png_dpi=600,min_text_pt=min(s["size"] for s in spans),
            text_within_page=True,pdf_png_mean_absolute_rgb_difference=round(mae,4))
        if name=="figure1":
            small=pdf_image.resize((720,round(page.rect.height/page.rect.width*720)),Image.Resampling.LANCZOS)
            small.save(qa/"figure1_reading_size.png",dpi=(100,100))
            ImageOps.grayscale(pdf_image).save(qa/"figure1_grayscale.png",dpi=(200,200))
        else:
            previews.append(pdf_image)
        doc.close()
    montage=Image.new("RGB",(sum(i.width for i in previews),max(i.height for i in previews)),"white")
    offset=0
    for im in previews:
        montage.paste(im,(offset,0));offset+=im.width
    montage.save(qa/"standalone_panels.png",dpi=(200,200))
    svg=ET.parse(root/"figure1.svg").getroot()
    assert not list(svg.iter("{http://www.w3.org/2000/svg}image"))
    texts=list(svg.iter("{http://www.w3.org/2000/svg}text"))
    assert len(texts)>80
    report["svg"]={"editable_text_nodes":len(texts),"raster_images":0}
    report["visual_review_required"]=["final-size readability","alignment","overlap","grayscale interpretation"]
    report["pdf_sha256"]={name:hashlib.sha256((root/f"{name}.pdf").read_bytes()).hexdigest() for name in report["exports"]}
    archive=root/"archive/v1"
    if archive.is_dir():
        archived=json.loads((archive/"archive_manifest.json").read_text())
        for relative,sha in archived["sha256"].items():
            assert hashlib.sha256((archive/relative).read_bytes()).hexdigest()==sha,"V1 archive changed"
        old_source=ast.parse((archive/"plot_mrage_figure1.py").read_text(encoding="utf-8"))
        new_source=ast.parse((Path(__file__).resolve().parent/"plot_mrage_figure1.py").read_text(encoding="utf-8"))
        for function in ("load_plot_data","validate_plot_data"):
            old_node=next(n for n in old_source.body if isinstance(n,ast.FunctionDef) and n.name==function)
            new_node=next(n for n in new_source.body if isinstance(n,ast.FunctionDef) and n.name==function)
            assert ast.dump(old_node)==ast.dump(new_node),"CSV loading or numerical validation changed"
        for name in ("figure1","figure1a","figure1b","figure1c"):
            with fitz.open(archive/f"{name}.pdf") as old,fitz.open(root/f"{name}.pdf") as new:
                values=lambda page:sorted(s for s in page.get_text().split() if re.fullmatch(r"[+-]?\d+(?:\.\d+)?",s))
                assert values(old[0])==values(new[0]),"Displayed numeric values changed"
                old_sizes=[s["size"] for b in old[0].get_text("dict")["blocks"] if "lines" in b for l in b["lines"] for s in l["spans"]]
                assert report["exports"][name]["min_text_pt"]>=min(old_sizes)
        font_file=json.loads((root/"validation_report.json").read_text())["font"]["file"]
        font=ImageFont.truetype(font_file,24)
        v1=Image.open(archive/"qa/figure1_pdf_preview.png").convert("RGB")
        v2_preview=root/"archive/v2/qa/figure1_pdf_preview.png"
        v2=Image.open(v2_preview if v2_preview.exists() else qa/"figure1_pdf_preview.png").convert("RGB")
        assert v1.width==v2.width
        header,gap=42,24
        comparison=Image.new("RGB",(v1.width,v1.height+v2.height+2*header+gap),"white")
        draw=ImageDraw.Draw(comparison)
        draw.text((18,8),"V1  |  7.2 × 3.5 inches",font=font,fill="#20252B")
        comparison.paste(v1,(0,header))
        top=header+v1.height+gap
        draw.text((18,top+8),"V2  |  7.2 × 3.2 inches  |  same type sizes",font=font,fill="#20252B")
        comparison.paste(v2,(0,top+header))
        comparison.save(qa/"figure1_v1_v2_comparison.png",dpi=(200,200))
        report["v1_v2"]={"archive_hashes_unchanged":True,"displayed_numeric_values_unchanged":True,
            "csv_loading_and_numerical_validation_unchanged":True,
            "minimum_font_size_not_reduced":True,"v1_canvas_inches":[7.2,3.5],"v2_canvas_inches":[7.2,3.2],
            "v1_main_region_height_inches":1.9775,"v2_main_region_height_inches":2.08,
            "canvas_height_reduction_percent":round((1-3.2/3.5)*100,2),
            "v1_main_region_fraction":.565,"v2_main_region_fraction":.65,
            "comparison_preview":"qa/figure1_v1_v2_comparison.png"}
    v2_archive=root/"archive/v2"
    if v2_archive.is_dir():
        archived=json.loads((v2_archive/"archive_manifest.json").read_text())
        for relative,sha in archived["sha256"].items():
            assert hashlib.sha256((v2_archive/relative).read_bytes()).hexdigest()==sha,"V2 archive changed"
        for name in ("figure1b","figure1c"):
            for suffix in ("pdf","png"):
                assert (root/f"{name}.{suffix}").read_bytes()==(v2_archive/f"{name}.{suffix}").read_bytes(),"Panel b/c export changed"
        comparison=root/"colormap_comparison"
        final_preview=Image.open(qa/"figure1_pdf_preview.png").convert("RGB")
        preferred=Image.open(comparison/"V3-YlGnBu.png").convert("RGB")
        assert np.array_equal(np.asarray(final_preview),np.asarray(preferred)),"Final export differs from YlGnBu candidate"
        review=json.loads((comparison/"comparison_qa.json").read_text())
        assert review["b_c_rendered_pixels_identical_to_v2"]
        report["v3_colormap"]={"final_candidate":"YlGnBu","best_border":"#E6A44E","border_width_pt":.9,
            "linear_normalization":[0,100],"v2_archive_hashes_unchanged":True,
            "panels_b_c_pdf_png_bytes_identical_to_v2":True,"final_pdf_matches_reviewed_candidate":True,
            "minimum_cell_text_contrast":review["variants"]["V3-YlGnBu"]["minimum_text_contrast"],
            "comparison_preview":"colormap_comparison/figure1_colormaps_side_by_side.png"}
    (root/"export_qa_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
