#!/usr/bin/env python3
"""Optional export QA using already-installed PyMuPDF and Pillow; no network."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import pymupdf as fitz
from PIL import Image, ImageOps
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
            small=pdf_image.resize((720,350),Image.Resampling.LANCZOS)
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
    (root/"export_qa_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
