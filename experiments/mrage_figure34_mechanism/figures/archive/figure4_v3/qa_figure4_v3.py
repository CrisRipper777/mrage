#!/usr/bin/env python3
"""Audit V3 geometry, exports, V2 archive, and unchanged Figure 3; no network."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
import pymupdf as fitz
import plot_figure4_v3 as plot

ROOT = Path(__file__).resolve().parent


def main():
    base = plot.base
    validation = json.loads((ROOT/"figure4_v3_data_validation.json").read_text(encoding="utf-8"))
    archive = ROOT/"archive/figure4_v2"
    manifest = json.loads((archive/"archive_manifest.json").read_text(encoding="utf-8"))
    for rel, sha in manifest["sha256"].items():
        assert base.sha256(archive/rel) == sha
    protected = json.loads((ROOT/"figure4_v3_protected_figure3.json").read_text(encoding="utf-8"))
    for rel, sha in protected.items():
        assert base.sha256(ROOT/rel) == sha, rel
    old_caption = (archive/"captions.md").read_text(encoding="utf-8").split("\n\n")[0]
    assert (ROOT/"captions.md").read_text(encoding="utf-8").split("\n\n")[0] == old_caption
    selected, _, _, _ = plot.load_data()
    base.set_style()
    fig, panels = plot.make_figure4(selected)
    fig.canvas.draw()
    audit_a, audit_b = [], []
    for dataset, (left, right) in zip(base.DATASETS, panels):
        for target, ax in zip(base.TARGETS, left):
            assert ax.get_xlim() == (0, 90) and len(ax.lines) == 12
            data = selected["4a"].query("dataset == @dataset and target_modality == @target").set_index("expert_label")
            for i, (expert, color) in enumerate(zip(base.EXPERTS, base.EXPERT_COLORS)):
                endpoints = [float(data.loc[expert, field])*100 for field in
                             ("private_mean_weight_mean_seed", "collaborative_mean_weight_mean_seed")]
                connector, opened, filled = ax.lines[i*3:i*3+3]
                assert np.allclose(connector.get_xdata(), endpoints, rtol=0, atol=1e-12)
                assert np.allclose(opened.get_xdata(), endpoints[:1], rtol=0, atol=1e-12)
                assert np.allclose(filled.get_xdata(), endpoints[1:], rtol=0, atol=1e-12)
                assert opened.get_markerfacecolor() == "white" and filled.get_markerfacecolor() == color
                assert connector.get_color() == color
                for endpoint in (opened, filled):
                    assert not endpoint.get_clip_on()
                    point = ax.transData.transform((float(endpoint.get_xdata()[0]), i))
                    radius = (endpoint.get_markersize()+endpoint.get_markeredgewidth())/2*fig.dpi/72
                    assert point[0]-radius>0 and point[0]+radius<fig.bbox.width
                    assert point[1]-radius>0 and point[1]+radius<fig.bbox.height
                audit_a.append(dict(dataset=dataset,target=target,expert=expert,private_pct=endpoints[0],collaborative_pct=endpoints[1]))
        for target, ax in zip(base.TARGETS, right):
            assert ax.get_xlim() == (0, 100) and len(ax.patches) == 12
            for j, seed in enumerate((None,)+base.SEEDS):
                data = selected["4b"] if seed is None else selected["4b_seeds"].query("seed == @seed")
                data = data.query("dataset == @dataset and target_modality == @target").set_index("source").reindex(base.SOURCES)
                values = data["mean_weight_mean_seed" if seed is None else "mean_weight"].to_numpy(float)*100
                start = 0.0
                for k, (source, value) in enumerate(zip(base.SOURCES, values)):
                    bar = ax.patches[j*3+k]
                    assert abs(bar.get_x()-start) < 1e-12 and abs(bar.get_width()-value) < 1e-12
                    assert abs(bar.get_height()-(.59 if seed is None else .28)) < 1e-12
                    audit_b.append(dict(dataset=dataset,target=target,seed="Mean" if seed is None else seed,source=source,weight_pct=value))
                    start += value
                assert abs(start-100) < 1e-5
    base.plt.close(fig)
    import pandas as pd
    audit = ROOT/"figure4_v3_audit"
    audit.mkdir(exist_ok=True)
    pd.DataFrame(audit_a).to_csv(audit/"dumbbell_endpoints.csv",index=False)
    pd.DataFrame(audit_b).to_csv(audit/"stacked_source_widths.csv",index=False)
    qa = ROOT/"qa"
    report = {"status":"PASS", "figure3_files_unchanged":len(protected), "v2_archive_files_verified":len(manifest["sha256"]),
              "dumbbells_checked":len(audit_a), "source_segments_checked":len(audit_b),
              "all_3_seeds_including_42_present":True, "no_secondary_normalization":True,
              "all_32_endpoint_markers_unclipped_and_inside_page":True,
              "expert_colors_inherited_from_figure3":validation["expert_colors"]}
    with fitz.open(ROOT/"figure4.pdf") as doc:
        assert len(doc) == 1
        page=doc[0]
        assert np.allclose([page.rect.width/72,page.rect.height/72],[7.1,3.2],atol=1e-5)
        assert not page.get_images(full=True)
        fonts=[]
        for xref, ext, kind, family, *_ in page.get_fonts(full=True):
            assert doc.extract_font(xref)[3] and "Type3" not in kind
            fonts.append(dict(name=family,embedded=True,type=kind))
        spans=[s for block in page.get_text("dict")["blocks"] if "lines" in block
               for line in block["lines"] for s in line["spans"] if s["text"].strip()]
        assert min(s["size"] for s in spans) >= 7.49
        for s in spans:
            x0,y0,x1,y1=s["bbox"]
            assert x0>=0 and y0>=0 and x1<=page.rect.width and y1<=page.rect.height,s["text"]
        overlaps=[]
        for i,a in enumerate(spans):
            for b in spans[i+1:]:
                inter=fitz.Rect(a["bbox"])&fitz.Rect(b["bbox"])
                if not inter.is_empty and inter.width>.5 and inter.height>.5:
                    overlaps.append((a["text"],b["text"]))
        assert not overlaps,overlaps
        text=page.get_text()
        assert all(label in text for label in ("Grocery","Reddit-S","Private","Collaborative","Mean routing weight (%)","Source weight (%)","allocation","42","43","44"))
        pix=page.get_pixmap(matrix=fitz.Matrix(200/72,200/72),alpha=False)
        preview=Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
        preview.save(qa/"figure4_pdf_preview.png",dpi=(200,200))
        preview.resize((710,320),Image.Resampling.LANCZOS).save(qa/"figure4_reading_size.png",dpi=(100,100))
        ImageOps.grayscale(preview).save(qa/"figure4_grayscale.png",dpi=(200,200))
        with Image.open(ROOT/"figure4.png") as im:
            assert im.size==(4260,1920) and all(abs(dpi-600)<.1 for dpi in im.info["dpi"])
            small=im.convert("RGB").resize(preview.size,Image.Resampling.LANCZOS)
            mae=float(abs(np.asarray(small,dtype=float)-np.asarray(preview,dtype=float)).mean())
            assert mae<8
        report.update(fonts=fonts,png_pixels=[4260,1920],png_dpi=600,minimum_text_pt=min(s["size"] for s in spans),
                      text_overlap_count=0,text_within_page=True,pdf_png_mean_abs_rgb_difference=mae,pdf_raster_objects=0)
    svg=ET.parse(ROOT/"figure4.svg").getroot()
    assert not list(svg.iter("{http://www.w3.org/2000/svg}image"))
    texts=list(svg.iter("{http://www.w3.org/2000/svg}text"));assert len(texts)>30
    report["svg_editable_text_nodes"]=len(texts)
    report["svg_raster_objects"]=0
    images=[]
    for folder in (archive,ROOT):
        with fitz.open(folder/"figure4.pdf") as doc:
            pix=doc[0].get_pixmap(matrix=fitz.Matrix(100/72,100/72),alpha=False)
            images.append(Image.frombytes("RGB",(pix.width,pix.height),pix.samples))
    canvas=Image.new("RGB",(1440,max(im.height for im in images)+28),"white")
    draw=ImageDraw.Draw(canvas);font=ImageFont.truetype(validation["font_file"],14)
    for x,label,im in zip((0,730),("V2","V3"),images):
        draw.text((x+8,3),label,fill=base.P["text"],font=font);canvas.paste(im,(x,28))
    canvas.save(qa/"figure4_v2_v3_comparison.png",dpi=(100,100))
    report["output_sha256"]={f"figure4.{ext}":base.sha256(ROOT/f"figure4.{ext}") for ext in ("pdf","svg","png")}
    (ROOT/"figure4_v3_export_qa.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
