#!/usr/bin/env python3
"""Historical V3 renderer; writes figures/historical/figure4_v3_reproduction/.

python experiments/mrage_figure34_mechanism/figures/plot_figure4_v3.py
The formal Figure 4 renderer is now plot_figure4_v31.py.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import plot_figure34 as base

ROOT = Path(__file__).resolve().parent


def load_data():
    selected, hashes, checks, profile = base.load_and_validate(ROOT.parent)
    raw = pd.read_csv(ROOT.parent / "data/collaborative_routing_per_seed.csv")
    raw = raw[raw.scope.eq(base.CROSS)]
    for stage in ("private", "collaborative"):
        base.seed_summary_check(selected["4a"], raw[raw.stage.eq(stage)],
            ["dataset", "target_modality", "expert_label"], "mean_weight",
            stage+"_mean_weight_mean_seed", stage+"_mean_weight_std_seed")
    endpoints = selected["4a"][["private_mean_weight_mean_seed", "collaborative_mean_weight_mean_seed"]]
    base.require(np.isfinite(endpoints).all().all() and endpoints.ge(0).all().all()
                 and endpoints.le(.9).all().all(), "Dumbbell axis [0,90] clips routing endpoints")
    checks.append("Both private and collaborative endpoint means/SDs independently agree with seeds 42/43/44")
    return selected, hashes, checks, profile


def make_figure4(s):
    fig = base.plt.figure(figsize=(7.1, 3.2))
    grid = fig.add_gridspec(2, 2, left=.077, right=.985, top=.802, bottom=.233,
                           width_ratios=(1.1, 1), wspace=.29, hspace=.38)
    panels = []
    for row, dataset in enumerate(base.DATASETS):
        left = grid[row, 0].subgridspec(1, 2, wspace=.37)
        right = grid[row, 1].subgridspec(1, 2, wspace=.43)
        a_axes = [fig.add_subplot(left[0, i]) for i in range(2)]
        b_axes = [fig.add_subplot(right[0, i]) for i in range(2)]
        panels.append((a_axes, b_axes))
        base.row_label(fig, a_axes[0], dataset)
        for target, ax in zip(base.TARGETS, a_axes):
            data = s["4a"].query("dataset == @dataset and target_modality == @target").set_index("expert_label").reindex(base.EXPERTS)
            for i, (expert, color) in enumerate(zip(base.EXPERTS, base.EXPERT_COLORS)):
                private = float(data.loc[expert, "private_mean_weight_mean_seed"])*100
                collaborative = float(data.loc[expert, "collaborative_mean_weight_mean_seed"])*100
                ax.plot([private, collaborative], [i, i], color=color,
                        linewidth=2.4 if expert in ("E2", "E4") else 1.25,
                        solid_capstyle="round", zorder=3)
                ax.plot(private, i, marker="o", linestyle="none", markersize=4.5,
                        markerfacecolor="white", markeredgecolor=color, markeredgewidth=1, clip_on=False, zorder=4)
                ax.plot(collaborative, i, marker="o", linestyle="none", markersize=3.6,
                        markerfacecolor=color, markeredgecolor=color, markeredgewidth=.6, clip_on=False, zorder=5)
            ax.set(xlim=(0, 90), ylim=(3.55, -.55), xticks=(0, 30, 60, 90),
                   yticks=range(4), yticklabels=base.EXPERTS)
            base.axis_style(ax, "x")
            ax.tick_params(axis="y", length=0, pad=3)
            if row == 0:
                ax.tick_params(axis="x", labelbottom=False)
                ax.set_title(target.capitalize()+" target", fontsize=8.5, pad=6)
        for target, ax in zip(base.TARGETS, b_axes):
            means = s["4b"].query("dataset == @dataset and target_modality == @target").set_index("source").reindex(base.SOURCES)
            records = s["4b_seeds"].query("dataset == @dataset and target_modality == @target")
            positions = (0, 1.25, 2.1, 2.95)
            rows = [means.mean_weight_mean_seed.to_numpy(float)*100]
            rows += [records.query("seed == @seed").set_index("source").reindex(base.SOURCES).mean_weight.to_numpy(float)*100
                     for seed in base.SEEDS]
            for j, (y, weights) in enumerate(zip(positions, rows)):
                base.require(abs(weights.sum()-100) < 1e-5, "Source weights do not sum to 100%")
                start = 0.0
                for weight, color in zip(weights, base.SOURCE_COLORS):
                    ax.barh(y, weight, left=start, height=.59 if j == 0 else .28,
                            color=color, edgecolor="white", linewidth=.3 if j == 0 else 0, zorder=3)
                    if j == 0 and weight >= 15:
                        ax.text(start+weight/2, y, f"{weight:.0f}%", ha="center", va="center",
                                fontsize=7.5, color=base.contrast_text(base.colors.to_rgba(color)), zorder=4)
                    start += weight
            ax.set(xlim=(0, 100), ylim=(3.5, -.55), xticks=(0, 50, 100),
                   yticks=positions, yticklabels=("Mean", "42", "43", "44"))
            ax.tick_params(axis="y", length=0, pad=3)
            ax.get_yticklabels()[0].set_fontweight("bold")
            base.axis_style(ax, "x")
            if row == 0:
                ax.tick_params(axis="x", labelbottom=False)
                ax.set_title(target.capitalize()+" target", fontsize=8.5, pad=6)
    for col, text in enumerate(("(a) Cross-modal routing\nredistribution", "(b) Cross-modal source\nallocation")):
        box = grid[0, col].get_position(fig)
        fig.text((box.x0+box.x1)/2, .978, text, ha="center", va="top", fontsize=9.5,
                 fontweight="bold", linespacing=1.28)
    left_box = grid[1, 0].get_position(fig)
    right_box = grid[1, 1].get_position(fig)
    for box, label in ((left_box, "Mean routing weight (%)"), (right_box, "Source weight (%)")):
        fig.text((box.x0+box.x1)/2, .118, label, ha="center", va="center", fontsize=8.5)
    stage_handles = [Line2D([], [], marker="o", markerfacecolor=face, markeredgecolor=base.P["text"],
                            linestyle="none", markersize=4.5, label=label)
                     for face, label in (("white", "Private"), (base.P["text"], "Collaborative"))]
    fig.legend(handles=stage_handles, loc="upper center", bbox_to_anchor=((left_box.x0+left_box.x1)/2, .067),
               ncol=2, frameon=False, handlelength=1, handletextpad=.4, columnspacing=1.2, borderaxespad=0)
    fig.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(base.SOURCE_COLORS, base.SOURCE_LABELS)],
               loc="upper center", bbox_to_anchor=((right_box.x0+right_box.x1)/2, .067),
               ncol=3, frameon=False, fontsize=7.5, handlelength=.85, handletextpad=.3,
               columnspacing=.7, borderaxespad=0)
    return fig, panels


def main():
    protected = json.loads((ROOT / "figure4_v3_protected_figure3.json").read_text(encoding="utf-8"))
    # The shared CLI now dispatches V3.1; its scientific functions remain unchanged.
    protected.pop("plot_figure34.py", None)
    output = ROOT / "historical/figure4_v3_reproduction"
    output.mkdir(parents=True, exist_ok=True)
    for rel, digest in protected.items():
        base.require(base.sha256(ROOT/rel) == digest, "Protected Figure 3 file changed: "+rel)
    selected, hashes, checks, profile = load_data()
    font = base.set_style()
    fig, _ = make_figure4(selected)
    fig.canvas.draw()
    output_hashes = {}
    for extension in ("pdf", "svg", "png"):
        path = output/f"figure4.{extension}"
        fig.savefig(path, dpi=600, facecolor="white")
        output_hashes[path.name] = base.sha256(path)
    base.plt.close(fig)
    for rel, digest in hashes.items():
        base.require(base.sha256(ROOT.parent/rel) == digest, "Input changed: "+rel)
    for rel, digest in protected.items():
        base.require(base.sha256(ROOT/rel) == digest, "Protected Figure 3 file changed: "+rel)
    report = {"status":"PASS", "figure_version":"Figure 4 V3", "font":font,
              "font_file":base.font_manager.findfont(base.font_manager.FontProperties(family=font)),
              "size_inches":[7.1,3.2], "png_dpi":600, "input_sha256":hashes,
              "output_sha256":output_hashes, "checks":checks, "profile":profile,
              "expert_colors":dict(zip(base.EXPERTS,base.EXPERT_COLORS)),
              "source_colors":dict(zip(base.SOURCES,base.SOURCE_COLORS)),
              "figure3_protected_files_unchanged":len(protected),
              "plot_script_sha256":base.sha256(Path(__file__)),
              "reproduce":"python experiments/mrage_figure34_mechanism/figures/plot_figure4_v3.py"}
    (output/"figure4_v3_data_validation.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":"PASS", "size_inches":report["size_inches"], "font":font,
                      "figure3_protected_files_unchanged":len(protected), "output_sha256":output_hashes},indent=2))


if __name__ == "__main__":
    main()
