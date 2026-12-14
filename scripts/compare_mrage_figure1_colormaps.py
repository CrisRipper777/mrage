#!/usr/bin/env python3
"""Render real-data colormap alternatives without changing Figure 1 geometry."""
from __future__ import annotations
import ast
import json
from pathlib import Path
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont, ImageOps
import matplotlib.pyplot as plt
from matplotlib import colors
import plot_mrage_figure1 as plot


def luminance(rgb):
    rgb=np.asarray(rgb[:3],dtype=float)
    return np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4) @ np.array([.2126,.7152,.0722])


def contrast(first,second):
    a,b=sorted([luminance(first),luminance(second)])
    return float((b+.05)/(a+.05))


def audit_cells(fig,selected,datasets,cmap_name,border):
    ax=fig.axes[0]
    cmap=plot.heatmap_colormap(cmap_name)
    norm=colors.Normalize(0,100)
    fills=[p for p in ax.patches if p.get_fill() and p.get_width()==1]
    highlights=[p for p in ax.patches if not p.get_fill()]
    assert len(fills)==48 and len(highlights)>=12
    text_ratios=[]
    for (dataset,context),y in plot.row_positions(datasets).items():
        rows=selected["a"].loc[lambda d:d.dataset.eq(dataset)&d.context.eq(context)].set_index("filter_id").loc[list(plot.FILTERS)]
        for j,value in enumerate(rows.val_accuracy_pct_mean):
            patch=next(p for p in fills if np.isclose(p.get_x(),j-.5) and np.isclose(p.get_y(),y-.5))
            assert np.allclose(patch.get_facecolor(),cmap(norm(value)))
            text=next(t for t in ax.texts if t.get_position()==(j,y))
            assert text.get_text()==f"{value:.1f}"
            assert (text.get_fontweight()=="bold")==bool(value==rows.val_accuracy_pct_mean.max())
            ink=colors.to_rgb(text.get_color())
            text_ratios.append(contrast(ink,patch.get_facecolor()))
    border_ratios=[]
    for p in highlights:
        assert np.allclose(p.get_edgecolor()[:3],colors.to_rgb(border)) and p.get_linewidth()==.9
        x,y=p.get_x()-.025,p.get_y()-.04
        fill=next(f for f in fills if np.isclose(f.get_x(),x) and np.isclose(f.get_y(),y))
        border_ratios.append(contrast(colors.to_rgb(border),fill.get_facecolor()))
    if cmap_name!="V2-Blues":
        assert min(text_ratios)>=4.5
    return dict(cmap=cmap_name,best_border=border,normalization="linear 0–100%",cells_checked=len(fills),
                best_cells_checked=len(highlights),minimum_text_contrast=round(min(text_ratios),3),
                minimum_border_to_best_cell_contrast=round(min(border_ratios),3))


def labelled_strip(images,labels,font):
    header=46
    out=Image.new("RGB",(sum(im.width for im in images),max(im.height for im in images)+header),"white")
    draw=ImageDraw.Draw(out)
    offset=0
    for image,label in zip(images,labels):
        draw.text((offset+12,9),label,font=font,fill="#20252B")
        out.paste(image,(offset,header))
        offset+=image.width
    return out


def main():
    root=plot.ROOT/"experiments/mrage_figure1_empirical/figures"
    output=root/"colormap_comparison"
    output.mkdir(exist_ok=True)
    datasets=["Toys","Grocery","Reddit-S"]
    frames,selected,manifest=plot.load_plot_data(root.parent/"data",datasets)
    validated=plot.validate_plot_data(frames,selected,manifest,datasets,root.parent/"data")
    font_info=plot.configure_plot_style(None)
    font=ImageFont.truetype(font_info["file"],24)
    old_tree=ast.parse((root/"archive/v2/plot_mrage_figure1.py").read_text(encoding="utf-8"))
    new_tree=ast.parse(Path(plot.__file__).read_text(encoding="utf-8"))
    for name in ("load_plot_data","validate_plot_data","plot_nodewise_dumbbell","plot_cross_modal_bars",
                 "row_positions","setup_rows","draw_dataset_separators","style_value_axis"):
        node=lambda tree:next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        assert ast.dump(node(old_tree))==ast.dump(node(new_tree)),name+" changed"
    baseline=Image.open(root/"archive/v2/qa/figure1_pdf_preview.png").convert("RGB")
    rendered={}
    audits={}
    variants=[("V2-Blues","V2-Blues","#C68139"),("V3-YlGnBu","YlGnBu","#E6A44E"),
              ("V3-Viridis","viridis","#E6A44E"),("YlGnBu-border-C68139","YlGnBu","#C68139")]
    for name,cmap,border in variants:
        fig=plot.build_combined_figure(selected,datasets,cmap,border)
        plot.check_figure_bounds(fig)
        audits[name]=audit_cells(fig,selected,datasets,cmap,border)
        pdf=output/f"{name}.pdf"
        fig.savefig(pdf,metadata={"Title":name,"CreationDate":None,"ModDate":None})
        plt.close(fig)
        with pymupdf.open(pdf) as doc:
            assert not doc[0].get_images(full=True)
            pix=doc[0].get_pixmap(matrix=pymupdf.Matrix(200/72,200/72),alpha=False)
        im=Image.frombytes("RGB",[pix.width,pix.height],pix.samples)
        im.save(output/f"{name}.png",dpi=(200,200))
        assert im.size==baseline.size
        # Entire panels b/c, including their titles, legends and shared separator segments.
        start=round(im.width*.40)
        assert np.array_equal(np.asarray(im)[:,start:],np.asarray(baseline)[:,start:]),name+": b/c changed"
        if name=="V2-Blues":
            assert np.array_equal(np.asarray(im),np.asarray(baseline)),"Legacy reference differs from V2"
        rendered[name]=im
    labels=["V2-Blues  |  reference","V3-YlGnBu  |  preferred","V3-Viridis  |  alternative"]
    main_names=[v[0] for v in variants[:3]]
    full=labelled_strip([rendered[n] for n in main_names],labels,font)
    full.save(output/"figure1_colormaps_side_by_side.png",dpi=(200,200))
    crops=[rendered[n].crop((0,0,round(rendered[n].width*.395),rendered[n].height)) for n in main_names]
    detail=labelled_strip(crops,labels,font)
    detail.save(output/"heatmap_colormaps_side_by_side.png",dpi=(200,200))
    ImageOps.grayscale(detail).save(output/"heatmap_colormaps_grayscale.png",dpi=(200,200))
    border_crops=[rendered[n].crop((0,0,round(rendered[n].width*.395),rendered[n].height))
                  for n in ("YlGnBu-border-C68139","V3-YlGnBu")]
    labelled_strip(border_crops,["YlGnBu  |  border #C68139","YlGnBu  |  border #E6A44E"],font).save(output/"best_border_comparison.png",dpi=(200,200))
    report=dict(status="PASS",variants=audits,body_geometry_unchanged=True,
                b_c_rendered_pixels_identical_to_v2=True,v2_reference_pixels_identical_to_archive=True,
                data_loader_validator_and_b_c_functions_unchanged=True,input_sha256=validated["input_sha256"],
                canvas_inches=[7.2,3.2],font=font_info)
    (output/"comparison_qa.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
