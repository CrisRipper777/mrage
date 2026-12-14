#!/usr/bin/env python3
"""Reproduce MRAGE Figure 1 from immutable, validation-only experiment CSVs.

No training, statistical re-estimation for plotting, or hard-coded result values.
Seed-level data are read only to audit the supplied means and sample SDs.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd

BASE_COMMIT = "22dbf5006e25711a9d55e59dcf3532ca6a85a476"
ROOT = Path(__file__).resolve().parents[1]
CONTEXTS = ("T-P", "T-S", "V-P", "V-S")
FILTERS = ("F1", "F2", "F3", "F4")
FILTER_NAMES = ("Self", "Smooth", "Diff.", "Multi-hop")
SOURCES = ("same_node", "neighborhood")
TARGETS = ("text", "visual")
AB_SCOPE = "common_supported_validation"
C_SCOPE = "physical_supported_validation"
PALETTE = dict(blue="#4477AA", teal="#2A9D8F", orange="#CC8844",
               slate="#64748B", connector="#9AC9BE", grid="#E2E8F0",
               best="#C68139", text="#20252B")
BLUES = ("#F3F7FB", "#DCE8F4", "#B9D2E9", "#87AED1", "#5487B8", "#326499", "#23486F")
TITLES = {"a": "(a) Context-dependent filtering",
          "b": "(b) Node-wise filter coverage",
          "c": "(c) Cross-modal gains"}
CANVAS_HEIGHT = 3.2
BODY_BOTTOM = .72 / CANVAS_HEIGHT
BODY_HEIGHT = 2.08 / CANVAS_HEIGHT
FILES = ("figure1a_plot_data.csv", "figure1b_plot_data.csv", "figure1c_plot_data.csv",
         "filter_probe_metrics.csv", "node_filter_coverage.csv",
         "cross_modal_probe_metrics.csv", "cross_modal_deltas.csv")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message):
    require(np.allclose(actual, expected, rtol=1e-9, atol=1e-8), message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_plot_data(input_dir, datasets):
    frames = {name: pd.read_csv(input_dir / name) for name in FILES}
    selected = {}
    for letter, scope in zip("abc", (AB_SCOPE, AB_SCOPE, C_SCOPE)):
        frame = frames[f"figure1{letter}_plot_data.csv"]
        selected[letter] = frame.loc[
            frame.aggregation_level.eq("per_dataset") & frame.eval_scope.eq(scope)
            & frame.dataset.isin(datasets)].copy()
    manifest = json.loads((input_dir.parent / "manifest.json").read_text(encoding="utf-8"))
    return frames, selected, manifest


def validate_plot_data(frames, selected, manifest, datasets, input_dir):
    """Fail closed on wrong scope, missing keys, seed drift, or metric mismatch."""
    require(len(datasets) == len(set(datasets)), "Dataset names must be unique")
    require(set(manifest["training_seeds"]) == {42, 43, 44}, "Unexpected training seeds")
    checks = []
    def passed(text):
        checks.append(dict(check=text, status="PASS"))

    specs = {
        "a": (("dataset", "context", "filter_id"),
              list(itertools.product(datasets, CONTEXTS, FILTERS)),
              ("val_accuracy_pct_mean", "val_accuracy_pct_std", "delta_accuracy_vs_self_pp_mean")),
        "b": (("dataset", "context"), list(itertools.product(datasets, CONTEXTS)),
              ("best_global_accuracy_mean", "best_global_accuracy_std", "union_accuracy_mean",
               "union_accuracy_std", "coverage_gap_pp_mean", "coverage_gap_pp_std")),
        "c": (("dataset", "target_modality", "context_source"),
              list(itertools.product(datasets, TARGETS, ("intra",) + SOURCES)),
              ("delta_vs_intra_pp_mean", "delta_vs_intra_pp_std", "val_accuracy_pct_mean", "val_accuracy_pct_std"))}
    for letter, (keys, expected, numeric) in specs.items():
        d = selected[letter]
        require(not d.duplicated(list(keys)).any(), f"Panel {letter}: duplicate key")
        require(set(d[list(keys)].itertuples(index=False, name=None)) == set(expected),
                f"Panel {letter}: incomplete/unexpected combinations")
        require(d.n_seeds.eq(3).all(), f"Panel {letter}: n_seeds != 3")
        require(np.isfinite(d[list(numeric)].to_numpy(dtype=float)).all(), f"Panel {letter}: nonfinite required values")
        for col in numeric:
            if col.endswith("_std"):
                require(d[col].ge(0).all(), f"Panel {letter}: negative SD")
        require(d.std_type_desc.eq("across_seed_sample_std_ddof=1").all(), f"Panel {letter}: wrong SD definition")
        passed(f"Panel {letter}: exact keys, 3 seeds, finite required metrics, sample SD definition")

    a, b, c = (selected[k] for k in "abc")
    for d in (a, c):
        require(d.val_accuracy_pct_mean.between(0, 100).all(), "Accuracy outside [0,100]")
        close(d.val_accuracy_pct_mean, d.val_accuracy_mean * 100, "Percentage conversion mismatch")
        close(d.val_accuracy_pct_std, d.val_accuracy_std * 100, "SD percentage conversion mismatch")
    require(b.best_global_accuracy_mean.between(0, 1).all(), "Fixed accuracy outside [0,1]")
    require(b.union_accuracy_mean.between(0, 1).all(), "Union outside [0,1]")
    require((b.union_accuracy_mean >= b.best_global_accuracy_mean - 1e-12).all(), "Union below fixed filter")
    close(b.coverage_gap_pp_mean, (b.union_accuracy_mean-b.best_global_accuracy_mean)*100,
          "Coverage gap differs from endpoints")
    passed("Legal accuracy ranges; union >= best fixed; gap equals endpoint difference")

    raw_specs = {
        "a": ("filter_probe_metrics.csv", AB_SCOPE, ["dataset", "context", "filter_id"],
              {"val_accuracy_pct": ("val_accuracy", 100), "delta_accuracy_vs_self_pp": ("delta_accuracy_vs_self_pp", 1)}),
        "b": ("node_filter_coverage.csv", AB_SCOPE, ["dataset", "context"],
              {"best_global_accuracy": ("best_global_accuracy", 1), "union_accuracy": ("union_accuracy", 1),
               "coverage_gap_pp": ("coverage_gap_pp", 1)}),
        "c": ("cross_modal_probe_metrics.csv", C_SCOPE, ["dataset", "target_modality", "context_source"],
              {"val_accuracy_pct": ("val_accuracy", 100)})}
    for letter, (filename, scope, keys, metrics) in raw_specs.items():
        raw = frames[filename]
        raw = raw[raw.dataset.isin(datasets) & raw.eval_scope.eq(scope)]
        require(not raw.duplicated(keys+["seed"]).any(), f"{filename}: duplicate seed records")
        for key, row in selected[letter].set_index(keys).iterrows():
            group = raw
            for field, value in zip(keys, key):
                group = group[group[field].eq(value)]
            require(set(group.seed) == {42, 43, 44} and len(group) == 3, f"Missing seeds for {letter} {key}")
            for summary, (metric, scale) in metrics.items():
                vals = group[metric].to_numpy(float)*scale
                require(np.isfinite(vals).all(), f"Nonfinite seed metric {letter} {key}")
                close(row[summary+"_mean"], vals.mean(), f"Mean mismatch {letter} {key} {summary}")
                close(row[summary+"_std"], vals.std(ddof=1), f"Sample SD mismatch {letter} {key} {summary}")
        passed(f"Panel {letter}: supplied means and sample SDs match seeds 42/43/44")

    raw_c = frames["cross_modal_probe_metrics.csv"]
    raw_c = raw_c[raw_c.dataset.isin(datasets) & raw_c.eval_scope.eq(C_SCOPE)]
    raw_delta = frames["cross_modal_deltas.csv"]
    raw_delta = raw_delta[raw_delta.dataset.isin(datasets) & raw_delta.eval_scope.eq(C_SCOPE)]
    require(not raw_delta.duplicated(["dataset", "target_modality", "seed"]).any(), "Duplicate paired deltas")
    for (dataset, target), group in c.groupby(["dataset", "target_modality"]):
        intra = group[group.context_source.eq("intra")].iloc[0]
        close(intra.delta_vs_intra_pp_mean, 0, "Intra reference must equal zero")
        close(intra.delta_vs_intra_pp_std, 0, "Intra reference SD must equal zero")
        node = raw_c[raw_c.dataset.eq(dataset) & raw_c.target_modality.eq(target)]
        wide = node.pivot(index="seed", columns="context_source", values="val_accuracy").sort_index()
        for source in SOURCES:
            row = group[group.context_source.eq(source)].iloc[0]
            paired = (wide[source] - wide["intra"]) * 100
            close(row.delta_vs_intra_pp_mean, row.val_accuracy_pct_mean-intra.val_accuracy_pct_mean,
                  "Cross-modal gain differs from mean accuracy difference")
            close(row.delta_vs_intra_pp_mean, paired.mean(), "Paired gain mean mismatch")
            close(row.delta_vs_intra_pp_std, paired.std(ddof=1), "Paired gain SD mismatch")
            saved = raw_delta[raw_delta.dataset.eq(dataset) & raw_delta.target_modality.eq(target)].set_index("seed").sort_index()
            col = "delta_same_pp" if source == "same_node" else "delta_neighbor_pp"
            require(set(saved.index) == {42, 43, 44}, "Missing cross-modal delta seeds")
            close(saved[col], paired, "Saved cross-modal deltas mismatch")
    passed("Panel c: zero intra references and paired gain mean/SD match raw accuracies and saved deltas")

    for (dataset, context), group in a.groupby(["dataset", "context"]):
        row = b[b.dataset.eq(dataset) & b.context.eq(context)].iloc[0]
        close(group.val_accuracy_pct_mean.max(), row.best_global_accuracy_mean*100,
              "Panel a best mean differs from panel b fixed filter")
    passed("Panels a/b: fixed-filter endpoint agrees with best filter mean")

    hashes = {}
    for filename in FILES:
        path = input_dir/filename
        actual = digest(path)
        require(actual == manifest["data_files_sha256"][filename], f"Manifest SHA256 mismatch: {filename}")
        hashes[filename] = actual
    passed("All seven input CSV SHA256 hashes match experiment manifest")
    return dict(status="PASS", base_commit=BASE_COMMIT, datasets=list(datasets),
                counts=dict(heatmap_cells=len(a), dumbbells=len(b), gain_bars=int(c.context_source.isin(SOURCES).sum()),
                            intra_references=int(c.context_source.eq("intra").sum())),
                scopes=dict(a=AB_SCOPE, b=AB_SCOPE, c=C_SCOPE), seeds=[42,43,44], ddof=1,
                checks=checks, input_sha256=hashes,
                notes=["NaNs in unused neighbor-minus-same columns are structural/not applicable; no required plotted value is missing.",
                       "No imputation, rounding before best-filter selection, statistical tests, or outlier removal."])


def configure_plot_style(requested_font):
    candidates = ([requested_font] if requested_font else []) + ["Times New Roman", "Nimbus Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif"]
    for family in dict.fromkeys(candidates):
        try:
            filename = font_manager.findfont(family, fallback_to_default=False)
            break
        except ValueError:
            continue
    else:
        raise ValueError("No installed serif font found")
    plt.rcParams.update({"font.family": family, "font.size": 7.5, "text.color": PALETTE["text"],
        "axes.labelcolor": PALETTE["text"], "xtick.color": PALETTE["text"], "ytick.color": PALETTE["text"],
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7.5,
        "axes.linewidth": .65, "axes.edgecolor": "#82909E", "xtick.major.width": .6,
        "xtick.major.size": 2.5, "ytick.major.size": 0, "legend.fontsize": 7,
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white"})
    return dict(family=family, file=filename)


def row_positions(datasets):
    return {(dataset, context): i*4.5+j for i,dataset in enumerate(datasets) for j,context in enumerate(CONTEXTS)}


def setup_rows(ax, datasets, contexts=False, dataset_labels=False):
    positions = row_positions(datasets)
    ax.set_ylim((len(datasets)-1)*4.5+3.5, -.5)
    ax.set_yticks(list(positions.values()), list(CONTEXTS)*len(datasets) if contexts else [])
    ax.tick_params(axis="y", length=0, pad=5)
    if dataset_labels:
        for i,dataset in enumerate(datasets):
            ax.text(-.27, i*4.5+1.5, dataset, transform=blended_transform_factory(ax.transAxes, ax.transData),
                    rotation=90, ha="center", va="center", fontsize=8, fontweight="bold", clip_on=False)
    return positions


def draw_dataset_separators(fig, axes, datasets, span=None):
    """Separate blocks at the midpoint of their existing blank half-row gaps."""
    ax = axes[0]
    for i in range(len(datasets)-1):
        boundary = i*4.5+3.75
        if span is None:
            for panel in axes:
                panel.axhline(boundary,color="#D9E0E6",linewidth=.55,zorder=0)
        else:
            y = fig.transFigure.inverted().transform(ax.transData.transform((0,boundary)))[1]
            fig.add_artist(Line2D(span,[y,y],transform=fig.transFigure,
                                  color="#D9E0E6",linewidth=.55,zorder=1))


def heatmap_colormap(name):
    if name == "V2-Blues":
        return colors.LinearSegmentedColormap.from_list("mrage_accuracy", BLUES)
    return matplotlib.colormaps[name]


def plot_filtering_heatmap(fig, ax, frame, datasets, colorbar_rect, standalone=False,
                           cmap_name="YlGnBu", best_border="#E6A44E"):
    positions = setup_rows(ax, datasets, contexts=True, dataset_labels=True)
    cmap = heatmap_colormap(cmap_name)
    norm = colors.Normalize(0,100)
    for (dataset, context), y in positions.items():
        rows = frame[frame.dataset.eq(dataset) & frame.context.eq(context)].set_index("filter_id").loc[list(FILTERS)]
        vals = rows.val_accuracy_pct_mean.to_numpy()
        for j,val in enumerate(vals):
            rgba = cmap(norm(val))
            ax.add_patch(Rectangle((j-.5, y-.5), 1, 1, facecolor=rgba, edgecolor="white", linewidth=.6))
            best = bool(val == vals.max())  # unrounded, exact ties only
            if best:
                ax.add_patch(Rectangle((j-.5+.025,y-.5+.04), .95,.92, fill=False,
                                      edgecolor=best_border, linewidth=.9, zorder=3))
            rgb = np.asarray(rgba[:3])
            linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
            lum = linear @ np.array([.2126,.7152,.0722])
            white_contrast = 1.05/(lum+.05)
            # Legacy reference preserves V2 ink; new palettes maximize black/white contrast.
            dark_ink = PALETTE["text"] if cmap_name == "V2-Blues" else "black"
            dark_rgb = np.asarray(colors.to_rgb(dark_ink))
            dark_lum = np.where(dark_rgb<=.04045,dark_rgb/12.92,((dark_rgb+.055)/1.055)**2.4) @ np.array([.2126,.7152,.0722])
            dark_contrast=(lum+.05)/(dark_lum+.05)
            ink = "white" if white_contrast > dark_contrast else dark_ink
            ax.text(j,y,f"{val:.1f}",ha="center",va="center",fontsize=7.3,
                    color=ink,fontweight="bold" if best else "normal")
    ax.set_xlim(-.5,3.5)
    ax.set_xticks(range(4),FILTER_NAMES)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x",length=0,pad=4,labelsize=7.2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cax = fig.add_axes(colorbar_rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap), cax=cax,orientation="horizontal",ticks=[0,25,50,75,100])
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")  # prevent vector-viewer seams between colorbar cells
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7,length=2,pad=1.8)
    cb.set_label("Accuracy (%)",fontsize=8,labelpad=2)
    if standalone:
        ax.legend(handles=[Patch(facecolor="white",edgecolor=best_border,linewidth=.9,label="Best filter")],
                  loc="upper center",bbox_to_anchor=(.5,-.275),handlelength=1.05,handleheight=.75,borderaxespad=0)


def style_value_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=PALETTE["grid"],linewidth=.5)
    for side in ("top","right","left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x",pad=3)


def plot_nodewise_dumbbell(ax, gap_ax, frame, datasets, standalone=False):
    positions=setup_rows(ax,datasets,contexts=standalone,dataset_labels=standalone)
    setup_rows(gap_ax,datasets)
    gap_ax.set_xlim(0,1)
    gap_ax.axis("off")
    gap_ax.text(.5,1.025,"Gap (pp)",transform=gap_ax.transAxes,ha="center",va="bottom",fontsize=7)
    xmin = min(55, np.floor(frame.best_global_accuracy_mean.min()*100/5)*5)
    ax.set_xlim(xmin,100)
    ticks=np.arange(np.ceil(xmin/10)*10,101,10)
    ax.set_xticks(ticks)
    for (dataset,context), y in positions.items():
        row=frame[frame.dataset.eq(dataset)&frame.context.eq(context)].iloc[0]
        left,right=row.best_global_accuracy_mean*100,row.union_accuracy_mean*100
        ax.plot([left,right],[y,y],color=PALETTE["connector"],linewidth=1.8,solid_capstyle="round",zorder=2)
        ax.plot(left,y,"o",ms=4.5,mfc="white",mec=PALETTE["slate"],mew=1,zorder=4)
        ax.plot(right,y,"o",ms=4.9,mfc=PALETTE["teal"],mec=PALETTE["teal"],mew=.6,zorder=3)
        gap_ax.text(.5,y,f"{row.coverage_gap_pp_mean:+.1f}",ha="center",va="center",fontsize=7.3,fontweight="bold",color="#25675E")
    style_value_axis(ax)
    ax.set_xlabel("Coverage (%)",labelpad=5)
    handles=[Line2D([],[],marker="o",ls="none",mfc="white",mec=PALETTE["slate"],ms=4.5,label="Best fixed filter"),
             Line2D([],[],marker="o",ls="none",mfc=PALETTE["teal"],mec=PALETTE["teal"],ms=4.9,label="Union coverage")]
    ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(.55,-.20),ncol=1,
              handlelength=1.1,handletextpad=.5,labelspacing=.4,borderaxespad=0)


def plot_cross_modal_bars(ax, frame, datasets, standalone=False):
    setup_rows(ax,datasets)
    yticks=[]
    ylabels=[]
    drawn=[]
    for i,dataset in enumerate(datasets):
        for j,target in enumerate(TARGETS):
            center=i*4.5+.5+j*2
            yticks.append(center)
            ylabels.append("V → T" if target=="text" else "T → V")
            for k,source in enumerate(SOURCES):
                row=frame[frame.dataset.eq(dataset)&frame.target_modality.eq(target)&frame.context_source.eq(source)].iloc[0]
                y=center+(-.28 if k==0 else .28)
                value,sd=row.delta_vs_intra_pp_mean,row.delta_vs_intra_pp_std
                ax.barh(y,value,height=.46,color=PALETTE["blue" if k==0 else "orange"],zorder=2,
                        xerr=sd,error_kw=dict(ecolor="#42484F",elinewidth=.7,capsize=1.7,capthick=.7))
                offset=3 if value>=0 else -3
                text=ax.annotate(f"{value:+.1f}",xy=(value+sd if value>=0 else value-sd,y),
                                xytext=(offset,0),textcoords="offset points",ha="left" if value>=0 else "right",
                                va="center",fontsize=7.2,annotation_clip=False)
                drawn.append(text)
    ax.set_yticks(yticks,ylabels)
    ax.tick_params(axis="y",length=0,pad=4,labelsize=7.2)
    values=frame[frame.context_source.isin(SOURCES)]
    minimum=(values.delta_vs_intra_pp_mean-values.delta_vs_intra_pp_std).min()
    maximum=(values.delta_vs_intra_pp_mean+values.delta_vs_intra_pp_std).max()
    # Leave physical space for gain labels beyond the error-bar caps.
    ax.set_xlim(min(0,np.floor(minimum/3)*3),max(12,np.ceil((maximum+2.5)/1.5)*1.5))
    ax.set_xticks(np.arange(ax.get_xlim()[0],ax.get_xlim()[1]+.1,3))
    style_value_axis(ax)
    ax.axvline(0,color="#82909E",linewidth=.7,zorder=1)
    ax.set_xlabel("Gain over intra-modal (pp)",labelpad=5)
    ax.legend(handles=[Patch(facecolor=PALETTE["blue"],label="Same-node"),Patch(facecolor=PALETTE["orange"],label="Neighborhood")],
              loc="upper center",bbox_to_anchor=(.52,-.20),handlelength=1.25,handleheight=.8,
              labelspacing=.4,borderaxespad=0)
    if standalone:
        for i,dataset in enumerate(datasets):
            ax.text(-.30,i*4.5+1.5,dataset,transform=blended_transform_factory(ax.transAxes,ax.transData),
                    rotation=90,ha="center",va="center",fontsize=8,fontweight="bold",clip_on=False)
    return drawn


def build_combined_figure(selected,datasets,cmap_name="YlGnBu",best_border="#E6A44E"):
    fig=plt.figure(figsize=(7.2,CANVAS_HEIGHT))
    bottom,height=BODY_BOTTOM,BODY_HEIGHT
    a=fig.add_axes([.110,bottom,.270,height])
    b=fig.add_axes([.425,bottom,.215,height])
    gap=fig.add_axes([.655,bottom,.060,height])
    c=fig.add_axes([.770,bottom,.217,height])
    for letter,center in zip("abc",(.245,.560,.8685)):
        fig.text(center,.980,TITLES[letter],ha="center",va="top",fontsize=8.5,fontweight="bold",linespacing=1.1)
    plot_filtering_heatmap(fig,a,selected["a"],datasets,[.125,.145,.240,.017],
                          cmap_name=cmap_name,best_border=best_border)
    plot_nodewise_dumbbell(b,gap,selected["b"],datasets)
    plot_cross_modal_bars(c,selected["c"],datasets)
    draw_dataset_separators(fig,[a,b,gap,c],datasets,span=[.110,.987])
    return fig


def build_single_figure(letter,selected,datasets,cmap_name="YlGnBu",best_border="#E6A44E"):
    fig=plt.figure(figsize=(3.2,CANVAS_HEIGHT))
    fig.text(.55,.980,TITLES[letter],ha="center",va="top",fontsize=8.5,fontweight="bold",linespacing=1.1)
    if letter=="a":
        ax=fig.add_axes([.24,BODY_BOTTOM,.72,BODY_HEIGHT])
        plot_filtering_heatmap(fig,ax,selected[letter],datasets,[.30,.145,.60,.017],standalone=True,
                              cmap_name=cmap_name,best_border=best_border)
    elif letter=="b":
        ax=fig.add_axes([.24,BODY_BOTTOM,.57,BODY_HEIGHT])
        gap=fig.add_axes([.85,BODY_BOTTOM,.12,BODY_HEIGHT])
        plot_nodewise_dumbbell(ax,gap,selected[letter],datasets,standalone=True)
    else:
        ax=fig.add_axes([.26,BODY_BOTTOM,.70,BODY_HEIGHT])
        plot_cross_modal_bars(ax,selected[letter],datasets,standalone=True)
    draw_dataset_separators(fig,[ax],datasets)
    return fig


def check_figure_bounds(fig):
    """Check actual rendered text extents, not just save success."""
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    bbox=fig.bbox
    clipped=[]
    for obj in fig.findobj(matplotlib.text.Text):
        if not obj.get_visible() or not obj.get_text():
            continue
        extent=obj.get_window_extent(renderer)
        if extent.width==0 or extent.height==0:
            continue
        if extent.x0 < bbox.x0-1 or extent.y0 < bbox.y0-1 or extent.x1 > bbox.x1+1 or extent.y1 > bbox.y1+1:
            clipped.append(obj.get_text())
    require(not clipped,"Text outside canvas: "+str(clipped))
    return dict(text_within_canvas=True,canvas_inches=fig.get_size_inches().tolist())


def save_figures(selected,datasets,output_dir,dpi,formats,cmap_name="YlGnBu",best_border="#E6A44E"):
    results={}
    for name,fig in [("figure1",build_combined_figure(selected,datasets,cmap_name,best_border))]+[
            (f"figure1{letter}",build_single_figure(letter,selected,datasets,cmap_name,best_border)) for letter in "abc"]:
        results[name]=check_figure_bounds(fig)
        for fmt in formats:
            if fmt=="svg" and name!="figure1":
                continue
            kwargs=dict(dpi=dpi)
            if fmt=="pdf":
                kwargs["metadata"]=dict(Title=f"MRAGE {name}",Subject=f"Real experiment CSVs at {BASE_COMMIT}",CreationDate=None,ModDate=None)
            elif fmt=="svg":
                kwargs["metadata"]={"Date":None}
            fig.savefig(output_dir/f"{name}.{fmt}",**kwargs)
        plt.close(fig)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",type=Path,default=ROOT/"experiments/mrage_figure1_empirical/data")
    parser.add_argument("--output-dir",type=Path,default=ROOT/"experiments/mrage_figure1_empirical/figures")
    parser.add_argument("--datasets",nargs="+",default=["Toys","Grocery","Reddit-S"])
    parser.add_argument("--dpi",type=int,default=600)
    parser.add_argument("--formats",nargs="+",choices=["pdf","svg","png"],default=["pdf","svg","png"])
    parser.add_argument("--font-family",default=None)
    parser.add_argument("--heatmap-cmap",choices=["YlGnBu","viridis","V2-Blues"],default="YlGnBu")
    parser.add_argument("--best-border",default="#E6A44E",help="Heatmap best-value border color only")
    args=parser.parse_args()
    require(args.dpi>0,"DPI must be positive")
    require(colors.is_color_like(args.best_border),"Invalid best-filter border color")
    require(args.output_dir.resolve()!=args.input_dir.resolve(),"Output directory must differ from input directory")
    frames,selected,manifest=load_plot_data(args.input_dir,args.datasets)
    report=validate_plot_data(frames,selected,manifest,args.datasets,args.input_dir)
    font=configure_plot_style(args.font_family)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    report["font"]=font
    report["palette"]=PALETTE
    report["heatmap_colormap"]=args.heatmap_cmap
    report["heatmap_normalization"]=dict(type="linear",vmin=0,vmax=100)
    report["best_filter_border"]=dict(color=args.best_border,linewidth_pt=.9)
    report["render_checks"]=save_figures(selected,args.datasets,args.output_dir,args.dpi,args.formats,
                                        args.heatmap_cmap,args.best_border)
    for filename,sha in report["input_sha256"].items():
        require(digest(args.input_dir/filename)==sha,f"Input changed during rendering: {filename}")
    report["inputs_unchanged_after_render"]=True
    report["environment"]=dict(python=platform.python_version(),matplotlib=matplotlib.__version__,pandas=pd.__version__,numpy=np.__version__,backend=matplotlib.get_backend())
    report["command_argv"]=sys.argv
    report["dpi"]=args.dpi
    report["output_files"]={p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(args.output_dir.glob("figure1*.*")) if p.suffix in {".pdf",".svg",".png"}}
    (args.output_dir/"validation_report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(dict(status=report["status"],counts=report["counts"],font=font,outputs=list(report["output_files"])),indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
