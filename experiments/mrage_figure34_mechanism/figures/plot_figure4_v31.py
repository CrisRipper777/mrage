#!/usr/bin/env python3
"""Historical Figure 4 V3.1 renderer; default output is isolated from formal figures.

python experiments/mrage_figure34_mechanism/figures/plot_figure4_v31.py
"""
import argparse
import json
from pathlib import Path
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import plot_figure4_v3 as previous

base = previous.base
ROOT = Path(__file__).resolve().parent
GROUP_CENTERS = np.arange(4)*1.15
TARGET_OFFSETS = (-.27, .27)
SOURCE_ROWS = ((0, .85, 1.5, 2.15), (3.15, 4, 4.65, 5.3))
MAIN_HEIGHT, SEED_HEIGHT = .55, .15


def make_figure4(s):
    fig = base.plt.figure(figsize=(7.1, 3.7))
    grid = fig.add_gridspec(2, 2, left=.09, right=.985, top=.87, bottom=.17,
                           width_ratios=(1, 1), wspace=.28, hspace=.08)
    panels=[]
    for row, dataset in enumerate(base.DATASETS):
        a, b = fig.add_subplot(grid[row, 0]), fig.add_subplot(grid[row, 1])
        panels.append((a,b))
        base.row_label(fig,a,dataset,x=.018)
        for i,(expert,color) in enumerate(zip(base.EXPERTS,base.EXPERT_COLORS)):
            for target,offset,short in zip(base.TARGETS,TARGET_OFFSETS,("T","V")):
                record=s["4a"].query("dataset == @dataset and target_modality == @target and expert_label == @expert").iloc[0]
                y=GROUP_CENTERS[i]+offset
                private=float(record.private_mean_weight_mean_seed)*100
                collaborative=float(record.collaborative_mean_weight_mean_seed)*100
                a.plot([private,collaborative],[y,y],color=color,
                       linewidth=2.1 if expert in ("E2","E4") else 1.1,
                       solid_capstyle="round",zorder=3)
                a.plot(private,y,marker="o",linestyle="none",markersize=4.5,
                       markerfacecolor="white",markeredgecolor=color,markeredgewidth=1,
                       clip_on=False,zorder=4)
                a.plot(collaborative,y,marker="D",linestyle="none",markersize=3.6,
                       markerfacecolor=color,markeredgecolor=color,markeredgewidth=.55,
                       clip_on=False,zorder=5)
                a.text(-.022,y,short,transform=a.get_yaxis_transform(),ha="right",va="center",
                       fontsize=7.5,clip_on=False)
        a.set(xlim=(0,100),ylim=(4,-.55),xticks=(0,25,50,75,100),
              yticks=GROUP_CENTERS,yticklabels=base.EXPERTS)
        a.tick_params(axis="y",length=0,pad=16)
        base.axis_style(a,"x")
        for boundary in (GROUP_CENTERS[:-1]+GROUP_CENTERS[1:])/2:
            a.axhline(boundary,color=base.P["grid"],linewidth=.35,zorder=1)
        tick_positions=[];tick_labels=[]
        for target,positions in zip(base.TARGETS,SOURCE_ROWS):
            means=s["4b"].query("dataset == @dataset and target_modality == @target").set_index("source").reindex(base.SOURCES)
            raw=s["4b_seeds"].query("dataset == @dataset and target_modality == @target")
            weights=[means.mean_weight_mean_seed.to_numpy(float)*100]
            weights += [raw.query("seed == @seed").set_index("source").reindex(base.SOURCES).mean_weight.to_numpy(float)*100
                        for seed in base.SEEDS]
            for j,(y,values) in enumerate(zip(positions,weights)):
                base.require(abs(values.sum()-100)<1e-5,"Source weights must sum to 100% without normalization")
                start=0.0
                for value,color in zip(values,base.SOURCE_COLORS):
                    b.barh(y,value,left=start,height=MAIN_HEIGHT if j==0 else SEED_HEIGHT,
                           color=color,edgecolor="white",linewidth=.3 if j==0 else 0,zorder=3)
                    if j==0 and value>=10:
                        b.text(start+value/2,y,f"{value:.0f}%",ha="center",va="center",
                               color=base.contrast_text(base.colors.to_rgba(color)),fontsize=7.5,zorder=4)
                    start+=value
            tick_positions.extend(positions)
            tick_labels.extend((target.capitalize(),"42","43","44"))
        b.set(xlim=(0,100),ylim=(5.6,-.3),xticks=(0,25,50,75,100),
              yticks=tick_positions,yticklabels=tick_labels)
        b.tick_params(axis="y",length=0,pad=4)
        for i,label in enumerate(b.get_yticklabels()):
            if i in (0,4):
                label.set_fontweight("bold")
                label.set_fontsize(8)
        base.axis_style(b,"x")
        if row==0:
            a.tick_params(axis="x",labelbottom=False)
            b.tick_params(axis="x",labelbottom=False)
    for col,text in enumerate(("(a) Cross-modal routing\nredistribution","(b) Cross-modal source\nallocation")):
        box=grid[0,col].get_position(fig)
        fig.text((box.x0+box.x1)/2,.978,text,ha="center",va="top",fontsize=9.5,
                 fontweight="bold",linespacing=1.28)
    left,right=(grid[1,i].get_position(fig) for i in range(2))
    for box,label in ((left,"Mean routing weight (%)"),(right,"Source weight (%)")):
        fig.text((box.x0+box.x1)/2,.095,label,ha="center",va="center",fontsize=8.5)
    stage=[Line2D([],[],marker=m,markerfacecolor=face,markeredgecolor=base.P["text"],
                  linestyle="none",markersize=size,label=label)
           for m,face,size,label in (("o","white",4.5,"Private"),("D",base.P["text"],3.6,"Collaborative"))]
    fig.legend(handles=stage,loc="upper center",bbox_to_anchor=((left.x0+left.x1)/2,.051),
               ncol=2,frameon=False,handlelength=1,handletextpad=.4,columnspacing=1.2,borderaxespad=0)
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(base.SOURCE_COLORS,base.SOURCE_LABELS)],
               loc="upper center",bbox_to_anchor=((right.x0+right.x1)/2,.051),
               ncol=3,frameon=False,fontsize=7.5,handlelength=.85,handletextpad=.3,columnspacing=.7,borderaxespad=0)
    return fig,panels


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"historical/figure4_v31_reproduction")
    args=parser.parse_args()
    output=args.output_dir.resolve()
    base.require(output != ROOT.resolve(),"Historical V3.1 cannot overwrite the formal figure directory")
    output.mkdir(parents=True,exist_ok=True)
    protected=json.loads((ROOT/"figure4_v31_protected_figure3.json").read_text(encoding="utf-8"))
    for rel,sha in protected.items():base.require(base.sha256(ROOT/rel)==sha,"Figure 3 changed: "+rel)
    selected,hashes,checks,profile=previous.load_data()
    font=base.set_style()
    fig,panels=make_figure4(selected)
    base.require(len(fig.axes)==4,"V3.1 must have exactly four plotting axes")
    fig.canvas.draw()
    outputs={}
    for ext in ("pdf","svg","png"):
        p=output/f"figure4.{ext}";fig.savefig(p,dpi=600,facecolor="white");outputs[p.name]=base.sha256(p)
    base.plt.close(fig)
    for rel,sha in hashes.items():base.require(base.sha256(ROOT.parent/rel)==sha,"Input changed: "+rel)
    for rel,sha in protected.items():base.require(base.sha256(ROOT/rel)==sha,"Figure 3 changed: "+rel)
    report={"status":"PASS","figure_version":"Figure 4 V3.1","font":font,
            "font_file":base.font_manager.findfont(base.font_manager.FontProperties(family=font)),
            "size_inches":[7.1,3.7],"axes_count":4,"png_dpi":600,"input_sha256":hashes,
            "output_sha256":outputs,"checks":checks,"profile":profile,
            "figure3_protected_files_unchanged":len(protected),"plot_script_sha256":base.sha256(Path(__file__)),
            "expert_colors":dict(zip(base.EXPERTS,base.EXPERT_COLORS)),
            "main_to_seed_height_ratio":MAIN_HEIGHT/SEED_HEIGHT,
            "reproduce":"python experiments/mrage_figure34_mechanism/figures/plot_figure4_v31.py"}
    (output/"figure4_v31_data_validation.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("status","figure_version","size_inches","axes_count","font","figure3_protected_files_unchanged","output_sha256")},indent=2))


if __name__=="__main__":main()
