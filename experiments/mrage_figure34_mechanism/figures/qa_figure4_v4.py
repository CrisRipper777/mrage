#!/usr/bin/env python3
"""Validate V4 geometry, protected Figure 3, exports and equal-scale comparison."""
import ast
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import pymupdf as fitz
from PIL import Image,ImageDraw,ImageFont,ImageOps
import plot_figure4_v4 as plot

ROOT=Path(__file__).resolve().parent


def main():
    base=plot.base;archive=ROOT/"archive/figure4_v31"
    manifest=json.loads((archive/"archive_manifest.json").read_text(encoding="utf-8"))
    for rel,sha in manifest["sha256"].items():assert base.sha256(archive/rel)==sha,rel
    protected=json.loads((ROOT/"figure4_v4_protected_figure3.json").read_text(encoding="utf-8"))
    for rel,sha in protected.items():assert base.sha256(ROOT/rel)==sha,rel
    assert (ROOT/"captions.md").read_text(encoding="utf-8").split("\n\n")[0]==(archive/"captions.md").read_text(encoding="utf-8").split("\n\n")[0]
    old=ast.parse((archive/"plot_figure34.py").read_text(encoding="utf-8"))
    new=ast.parse((ROOT/"plot_figure34.py").read_text(encoding="utf-8"))
    for name in ("make_figure3","load_and_validate","seed_summary_check","set_style"):
        pick=lambda tree:next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        assert ast.dump(pick(old))==ast.dump(pick(new)),name
    selected,hashes,_,_=plot.previous.load_data();base.set_style()
    fig,panels=plot.make_figure4(selected);fig.canvas.draw();assert len(fig.axes)==4
    audit_a=[];audit_b=[]
    for dataset,(a,b) in zip(base.DATASETS,panels):
        assert a.get_xlim()==b.get_xlim()==(0,100)
        assert len(a.lines)==27 and len(b.patches)==6
        assert [label.get_text() for label in a.get_yticklabels()]==list(base.EXPERTS)
        assert len(a.texts)==8 and [t.get_text() for t in a.texts]==["T","V"]*4
        for i,(expert,color) in enumerate(zip(base.EXPERTS,base.EXPERT_COLORS)):
            for j,(target,offset) in enumerate(zip(base.TARGETS,plot.TARGET_OFFSETS)):
                row=selected["4a"].query("dataset == @dataset and target_modality == @target and expert_label == @expert").iloc[0]
                endpoints=[float(row.private_mean_weight_mean_seed)*100,float(row.collaborative_mean_weight_mean_seed)*100]
                y=plot.GROUP_CENTERS[i]+offset;connector,opened,filled=a.lines[(i*2+j)*3:(i*2+j)*3+3]
                assert np.allclose(connector.get_xdata(),endpoints,rtol=0,atol=1e-12)
                assert np.allclose(connector.get_ydata(),[y,y],rtol=0,atol=1e-12)
                assert opened.get_marker()=="o" and filled.get_marker()=="D"
                assert opened.get_markerfacecolor()=="white" and filled.get_markerfacecolor()==color
                for marker,expected in zip((opened,filled),endpoints):
                    assert float(marker.get_xdata()[0])==expected and not marker.get_clip_on()
                    center=a.transData.transform((expected,y));radius=(marker.get_markersize()+marker.get_markeredgewidth())/2*fig.dpi/72
                    assert (center-radius>0).all() and center[0]+radius<fig.bbox.width and center[1]+radius<fig.bbox.height
                audit_a.append(dict(dataset=dataset,target=target,expert=expert,private_pct=endpoints[0],collaborative_pct=endpoints[1]))
        assert [label.get_text() for label in b.get_yticklabels()]==["Text","Visual"]
        for t,(target,y) in enumerate(zip(base.TARGETS,plot.SOURCE_CENTERS)):
            data=selected["4b"].query("dataset == @dataset and target_modality == @target").set_index("source").reindex(base.SOURCES)
            values=data.mean_weight_mean_seed.to_numpy(float)*100;start=0.
            assert data.n_seeds.eq(3).all()
            for k,(source,value) in enumerate(zip(base.SOURCES,values)):
                bar=b.patches[t*3+k]
                assert abs(bar.get_x()-start)<1e-12 and abs(bar.get_width()-value)<1e-12
                assert abs(bar.get_height()-plot.MAIN_HEIGHT)<1e-12
                assert np.allclose(bar.get_facecolor()[:3],base.colors.to_rgb(base.SOURCE_COLORS[k]))
                audit_b.append(dict(dataset=dataset,target=target,seed="Mean",source=source,weight_pct=value));start+=value
            assert abs(start-100)<1e-5
    base.plt.close(fig)
    audit=ROOT/"figure4_v4_audit";audit.mkdir(exist_ok=True)
    for name,rows,keys in (("dumbbell_endpoints",audit_a,["dataset","target","expert"]),
                           ("stacked_source_widths",audit_b,["dataset","target","seed","source"])):
        frame=pd.DataFrame(rows);frame.to_csv(audit/f"{name}.csv",index=False)
        old_frame=pd.read_csv(archive/"figure4_v31_audit"/f"{name}.csv",dtype={"seed":str},float_precision="round_trip")
        if "seed" in old_frame:old_frame=old_frame[old_frame.seed.eq("Mean")]
        pd.testing.assert_frame_equal(frame.astype({"seed":str}) .sort_values(keys).reset_index(drop=True) if "seed" in frame else frame.sort_values(keys).reset_index(drop=True),
                                      old_frame.sort_values(keys).reset_index(drop=True),check_exact=True)
    validation=json.loads((ROOT/"figure4_v4_data_validation.json").read_text(encoding="utf-8"));qa=ROOT/"qa"
    report={"status":"PASS","axes_count":4,"dumbbells_checked":len(audit_a),"endpoints_checked":32,
            "source_segments_checked":len(audit_b),"all_displayed_values_equal_v31":True,"source_mean_bars_checked":4,"source_none_segments_checked":4,"all_3_seeds_reverified_in_means":True,"source_seed_strips_displayed":False,
            "figure3_assets_unchanged":len(protected),"figure3_function_ast_unchanged":True,
            "v31_archive_files_verified":len(manifest["sha256"])}
    with fitz.open(ROOT/"figure4.pdf") as doc:
        assert len(doc)==1;page=doc[0];size=[page.rect.width/72,page.rect.height/72]
        assert np.allclose(size,[7.1,3.2],atol=1e-5) and not page.get_images(full=True)
        fonts=[]
        for xref,ext,kind,family,*_ in page.get_fonts(full=True):
            assert doc.extract_font(xref)[3] and "Type3" not in kind
            fonts.append(dict(name=family,type=kind,embedded=True))
        spans=[s for b in page.get_text("dict")["blocks"] if "lines" in b for l in b["lines"] for s in l["spans"] if s["text"].strip()]
        assert min(s["size"] for s in spans)>=7.49
        for s in spans:
            x0,y0,x1,y1=s["bbox"];assert x0>=0 and y0>=0 and x1<=page.rect.width and y1<=page.rect.height,s["text"]
        overlaps=[]
        for i,a in enumerate(spans):
            for b in spans[i+1:]:
                r=fitz.Rect(a["bbox"])&fitz.Rect(b["bbox"])
                if not r.is_empty and r.width>.5 and r.height>.5:overlaps.append((a["text"],b["text"]))
        assert not overlaps,overlaps
        text=page.get_text()
        assert all(x in text for x in ("Private","Collaborative","Grocery","Reddit-S","Mean source weight (%)"))
        assert not any(x in text.splitlines() for x in ("42","43","44"))
        pix=page.get_pixmap(matrix=fitz.Matrix(200/72,200/72),alpha=False)
        image=Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
        image.save(qa/"figure4_pdf_preview.png",dpi=(200,200))
        image.resize((710,320),Image.Resampling.LANCZOS).save(qa/"figure4_reading_size.png",dpi=(100,100))
        ImageOps.grayscale(image).save(qa/"figure4_grayscale.png",dpi=(200,200))
        with Image.open(ROOT/"figure4.png") as im:
            assert im.size==(4260,1920) and all(abs(dpi-600)<.1 for dpi in im.info["dpi"])
            small=im.convert("RGB").resize(image.size,Image.Resampling.LANCZOS)
            mae=float(abs(np.asarray(small,dtype=float)-np.asarray(image,dtype=float)).mean());assert mae<8
        report.update(fonts=fonts,minimum_text_pt=min(s["size"] for s in spans),text_overlap_count=0,text_within_page=True,
                      png_pixels=[4260,1920],png_dpi=600,pdf_raster_objects=0,pdf_png_mean_abs_rgb_difference=mae)
    svg=ET.parse(ROOT/"figure4.svg").getroot();assert not list(svg.iter("{http://www.w3.org/2000/svg}image"))
    assert np.allclose([float(svg.attrib[k].removesuffix("pt"))/72 for k in ("width","height")],[7.1,3.2])
    report["svg_editable_text_nodes"]=len(list(svg.iter("{http://www.w3.org/2000/svg}text")))
    images=[]
    for folder in (archive,ROOT):
        with fitz.open(folder/"figure4.pdf") as doc:
            pix=doc[0].get_pixmap(matrix=fitz.Matrix(100/72,100/72),alpha=False)
            images.append(Image.frombytes("RGB",(pix.width,pix.height),pix.samples))
    canvas=Image.new("RGB",(1440,max(i.height for i in images)+28),"white")
    draw=ImageDraw.Draw(canvas);font=ImageFont.truetype(validation["font_file"],14)
    for x,label,image in zip((0,730),("V3.1","V4"),images):
        draw.text((x+8,3),label,fill=base.P["text"],font=font);canvas.paste(image,(x,28))
    canvas.save(qa/"figure4_v31_v4_comparison.png",dpi=(100,100))
    for rel,sha in hashes.items():assert base.sha256(ROOT.parent/rel)==sha
    report["output_sha256"]={f"figure4.{ext}":base.sha256(ROOT/f"figure4.{ext}") for ext in ("pdf","svg","png")}
    (ROOT/"figure4_v4_export_qa.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
