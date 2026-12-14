#!/usr/bin/env python3
"""Current CLI: render Figure 4 V4 only; preserve the formal Figure 3.

From the repository root:
    python experiments/mrage_figure34_mechanism/figures/plot_figure34.py
Historical V2 (both figures) requires --historical-v2 and writes under
figures/historical/figure34_v2_reproduction/ by default.
No training, new inference, data rewriting, pooling of nodes, or normalization.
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
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

COMMIT = "dcb13c6376320434a8a0d19c709ec1d7561ebf61"
DATASETS = ("Grocery", "Reddit-S")
SEEDS = (42, 43, 44)
EXPERTS = ("E1", "E2", "E3", "E4")
CONTEXTS = ("T-P", "T-S", "V-P", "V-S")
TARGETS = ("text", "visual")
SOURCES = ("same_node", "semantic_neighbor", "none")
SOURCE_LABELS = ("Same-node", "Semantic neighbor", "None")
COMMON = "common_supported_validation"
CROSS = "cross_active_validation"
ALL = "all_validation"
QUANTILES = ("q05", "q25", "median", "q75", "q95")
P = dict(blue="#477BA7", orange="#CD904D", teal="#4F9B91", slate="#9CA9B8",
         positive="#34698F", negative="#CA8744", neutral="#B2B7BD",
         text="#26313B", grid="#E5E7EB", white="#FFFFFF")
EXPERT_COLORS = ("#BBC4CD", P["blue"], P["teal"], P["orange"])
MODAL_COLORS = (P["blue"], P["orange"])
SOURCE_COLORS = (P["blue"], P["orange"], P["neutral"])
FILES = ("figure3a_plot_data.csv", "figure3b_plot_data.csv", "figure3c_plot_data.csv",
         "figure4a_plot_data.csv", "figure4b_plot_data.csv", "late_source_per_seed.csv",
         "expert_coefficients_per_seed.csv", "private_routing_per_seed.csv",
         "collaborative_routing_per_seed.csv", "run_status.csv")


class CappedRangeHandler(HandlerBase):
    """Draw the same vertical thin interval and two caps in the legend."""
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        x = width/2-xdescent
        lo, hi = -ydescent, height-ydescent
        halfcap = min(width*.22, 2)
        return [Line2D([x, x], [lo, hi], color=P["text"], linewidth=.95, transform=trans),
                Line2D([x-halfcap, x+halfcap], [lo, lo], color=P["text"], linewidth=.8, transform=trans),
                Line2D([x-halfcap, x+halfcap], [hi, hi], color=P["text"], linewidth=.8, transform=trans)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message, atol=1e-10):
    require(np.allclose(actual, expected, rtol=1e-9, atol=atol), message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_keys(frame, keys, expected, label):
    require(not frame.duplicated(keys).any(), f"{label}: duplicate key")
    actual = set(frame[keys].itertuples(index=False, name=None))
    require(actual == set(expected), f"{label}: missing/unexpected keys: {actual ^ set(expected)}")


def seed_summary_check(summary, raw, keys, raw_col, mean_col, std_col=None):
    """Audit supplied summaries; plotting still uses their original full precision."""
    for key, row in summary.set_index(keys).iterrows():
        key = key if isinstance(key, tuple) else (key,)
        group = raw
        for field, value in zip(keys, key):
            group = group[group[field].eq(value)]
        require(len(group) == 3 and set(group.seed) == set(SEEDS), f"Missing seeds: {key}")
        values = group[raw_col].to_numpy(float)
        require(np.isfinite(values).all(), f"Nonfinite seed values: {key}")
        close(row[mean_col], values.mean(), f"Seed mean mismatch: {key} {mean_col}")
        if std_col:
            close(row[std_col], values.std(ddof=1), f"Sample SD mismatch: {key} {std_col}")


def load_and_validate(experiment):
    manifest = json.loads((experiment / "manifest.json").read_text(encoding="utf-8"))
    require(manifest["acceptance_passed"] and manifest["overall_status"] == "complete",
            "Mechanism analysis was not accepted/complete")
    require(tuple(manifest["training_seeds"]) == SEEDS, "Unexpected manifest seeds")
    require(tuple(manifest["dataset_list"]) == DATASETS, "Unexpected manifest datasets")
    frames, hashes = {}, {}
    for name in FILES:
        path = experiment / "data" / name
        require(path.is_file(), f"Missing required file: {path}")
        digest = sha256(path)
        require(digest == manifest["data_files_sha256"][name], f"Manifest hash mismatch: {name}")
        hashes["data/" + name] = digest
        frames[name] = pd.read_csv(path)
    hashes["manifest.json"] = sha256(experiment / "manifest.json")
    for name in ("README.md", "mechanism_report.md", "validation_report.md"):
        path = experiment / name
        require(path.is_file(), f"Missing required provenance: {name}")
        require(sha256(path) == manifest["artifact_files_sha256"][name], f"Artifact hash mismatch: {name}")
        hashes[name] = sha256(path)
    checks = ["10 CSV and 3 provenance file hashes agree with the accepted manifest"]
    status = frames["run_status.csv"]
    exact_keys(status, ["dataset", "seed"], itertools.product(DATASETS, SEEDS), "Run status")
    require(status.status.eq("complete").all(), "Incomplete mechanism run")
    require(status.test_evaluation_count.eq(0).all(), "Unexpected mechanism Test evaluation")
    checks.append("Grocery/Reddit-S × seeds 42/43/44: all 6 completed units, no missing seed")
    a = frames["figure3a_plot_data.csv"].copy()
    b = frames["figure3b_plot_data.csv"].query("scope == @COMMON").copy()
    c = frames["figure3c_plot_data.csv"].query(
        "scope == @COMMON and context in ['T-P', 'V-P'] and order_available == True").copy()
    d = frames["figure4a_plot_data.csv"].query("scope == @CROSS").copy()
    e = frames["figure4b_plot_data.csv"].query("scope == @ALL").copy()
    exact_keys(a, ["dataset", "relation", "expert_label", "order"],
               itertools.product(DATASETS, ("physical", "semantic"), EXPERTS, range(4)), "3a")
    exact_keys(b, ["dataset", "context", "expert_label"], itertools.product(DATASETS, CONTEXTS, EXPERTS), "3b")
    exact_keys(c, ["dataset", "seed", "context", "order"], itertools.product(DATASETS, SEEDS, ("T-P", "V-P"), range(4)), "3c")
    exact_keys(d, ["dataset", "target_modality", "expert_label"], itertools.product(DATASETS, TARGETS, EXPERTS), "4a")
    exact_keys(e, ["dataset", "target_modality", "source"], itertools.product(DATASETS, TARGETS, SOURCES), "4b")
    for label, frame in (("3a", a), ("3b", b), ("4a", d), ("4b", e)):
        require(frame.n_seeds.eq(3).all(), f"{label}: n_seeds must be 3")
    for frame in (a, b, d):
        close(frame.expert_id, frame.expert_label.map(dict(zip(EXPERTS, range(4)))), "Expert ID/label mismatch")
    expected_available = a.relation.eq("physical") | a.order.le(1)
    require(a.available.eq(expected_available).all(), "Semantic availability mismatch")
    metrics_a = ["effective_alpha_mean_seed", "effective_alpha_std_seed"]
    require(a.loc[~a.available, metrics_a].isna().all().all(), "Unavailable Semantic orders must be NA")
    require(np.isfinite(a.loc[a.available, metrics_a]).all().all(), "Nonfinite available coefficient")
    require(a.loc[a.available, "effective_alpha_mean_seed"].between(-.8, .8).all(), "Heatmap range clips data")
    raw_a = frames["expert_coefficients_per_seed.csv"].query("order_available == True")
    seed_summary_check(a[a.available], raw_a, ["dataset", "relation", "expert_label", "order"],
                       "effective_alpha", *metrics_a)
    checks.append("3a: signed coefficients and sample SD match all 3 seeds; Semantic orders 2/3 are NA and omitted")
    raw_b = frames["private_routing_per_seed.csv"].query("scope == @COMMON")
    seed_summary_check(b, raw_b, ["dataset", "context", "expert_label"], "mean_weight",
                       "mean_weight_mean_seed", "mean_weight_std_seed")
    require(b.mean_weight_mean_seed.between(0, 1).all(), "3b: illegal weight")
    b_sum_error = float(abs(b.groupby(["dataset", "context"]).mean_weight_mean_seed.sum() - 1).max())
    require(b_sum_error < 1e-7, "3b: routing weights do not sum to one")
    checks.append("3b: main scope only; raw full precision means sum to one (no renormalization)")
    q = c[list(QUANTILES)].to_numpy(float)
    require(np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all(), "3c: invalid quantile ordering")
    require(c.relation.eq("physical").all(), "3c: nonphysical relation")
    cq = c.groupby(["dataset", "context", "order"], sort=False)[list(QUANTILES)].mean().reset_index()
    require((np.diff(cq[list(QUANTILES)].to_numpy(), axis=1) >= 0).all(), "3c: invalid averaged quantiles")
    checks.append("3c: all 48 dataset × seed × context × order records present, finite ordered quantiles; equal seed means only")
    raw_d = frames["collaborative_routing_per_seed.csv"].query("scope == @CROSS")
    exact_keys(raw_d, ["dataset", "seed", "target_modality", "expert_label", "stage"],
               itertools.product(DATASETS, SEEDS, TARGETS, EXPERTS, ("private", "collaborative")), "Paired routing")
    paired = raw_d.pivot(index=["dataset", "seed", "target_modality", "expert_label"], columns="stage", values="mean_weight")
    paired["delta"] = paired["collaborative"] - paired["private"]
    seed_summary_check(d, paired.reset_index(), ["dataset", "target_modality", "expert_label"],
                       "delta", "delta_mean_seed", "delta_std_seed")
    close(d.delta_mean_seed, d.collaborative_mean_weight_mean_seed - d.private_mean_weight_mean_seed,
          "4a: paired mean differs from supplied stage means")
    require(d.delta_std_seed.ge(0).all() and np.isfinite(d[["delta_mean_seed", "delta_std_seed"]]).all().all(), "4a: invalid uncertainty")
    require(((d.delta_mean_seed - d.delta_std_seed)*100 >= -50).all()
            and ((d.delta_mean_seed + d.delta_std_seed)*100 <= 50).all(), "4a: error bar clipped")
    checks.append("4a: supplied delta mean and paired-change sample SD independently match within-seed differences, ddof=1")
    raw_e = frames["late_source_per_seed.csv"].query("scope == @ALL").copy()
    exact_keys(raw_e, ["dataset", "seed", "target_modality", "source"], itertools.product(DATASETS, SEEDS, TARGETS, SOURCES), "4b seed markers")
    require(raw_e.mean_weight.between(0, 1).all(), "4b: invalid seed weights")
    seed_summary_check(e, raw_e, ["dataset", "target_modality", "source"], "mean_weight",
                       "mean_weight_mean_seed", "mean_weight_std_seed")
    close(raw_e.groupby(["dataset", "seed", "target_modality"]).mean_weight.sum(), 1,
          "4b: seed weights do not sum to one", atol=1e-7)
    checks.append("4b: explicit source-key mapping, each bar agrees with all 3 actual seed values; no vertical jitter or SD overlay")
    # All geometries and annotations use these full precision records; this is an audit export.
    selected = {"3a": a, "3b": b, "3c": cq, "4a": d, "4b": e, "4b_seeds": raw_e}
    profile = {k: {"rows": len(v), "columns": list(v.columns)} for k, v in selected.items()}
    profile.update({"3b_max_weight_sum_error": b_sum_error,
                    "3c_seed_quantile_bounds": [float(c.q05.min()), float(c.q95.max())],
                    "3c_displayed_quantile_bounds": [float(cq.q05.min()), float(cq.q95.max())],
                    "4a_error_extent_pp": [float(((d.delta_mean_seed-d.delta_std_seed)*100).min()),
                                           float(((d.delta_mean_seed+d.delta_std_seed)*100).max())]})
    return selected, hashes, checks, profile


def set_style():
    chosen = None
    for name in ("Times New Roman", "STIXGeneral", "Liberation Serif", "DejaVu Serif"):
        try:
            font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)
            chosen = name
            break
        except ValueError:
            continue
    require(chosen is not None, "No supported serif font")
    plt.rcParams.update({"font.family": chosen, "mathtext.fontset": "stix", "font.size": 8,
        "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 8, "text.color": P["text"], "axes.labelcolor": P["text"],
        "xtick.color": P["text"], "ytick.color": P["text"], "axes.edgecolor": P["slate"],
        "axes.linewidth": .65, "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "mrage-figure34"})
    return chosen


def axis_style(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=P["grid"], linewidth=.55)


def luminance(rgb):
    x = np.asarray(rgb[:3])
    x = np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4)
    return float(x @ np.array([.2126, .7152, .0722]))


def contrast_text(rgba):
    lum = luminance(rgba)
    dark = luminance(colors.to_rgb(P["text"]))
    return "white" if 1.05/(lum+.05) > (lum+.05)/(dark+.05) else P["text"]


def title(fig, ax, label, text):
    box = ax.get_position()
    fig.text((box.x0+box.x1)/2, .978, f"({label}) {text}", ha="center", va="top",
             fontsize=9.5, fontweight="bold", linespacing=1.28)


def row_label(fig, ax, dataset, x=.022):
    box = ax.get_position()
    fig.text(x, (box.y0+box.y1)/2, dataset, rotation=90,
             ha="center", va="center", fontsize=9.5, fontweight="bold")


def modal_handles():
    return [Patch(facecolor=c, label=l) for c, l in zip(MODAL_COLORS, ("Text", "Visual"))]


def make_figure3(s):
    fig = plt.figure(figsize=(7.1, 3.4))
    grid = fig.add_gridspec(2, 3, left=.082, right=.985, bottom=.235, top=.818,
                           width_ratios=(1.05, 1, 1.35), wspace=.39, hspace=.28)
    axes = [[fig.add_subplot(grid[r, col]) for col in range(3)] for r in range(2)]
    cmap = colors.LinearSegmentedColormap.from_list("signed_coefficients", [P["negative"], "#FAFAF7", P["positive"]])
    norm = colors.TwoSlopeNorm(vmin=-.8, vcenter=0, vmax=.8)
    x_heat = (0, 1, 2, 3, 4.35, 5.35)
    relation_orders = (("physical", 0), ("physical", 1), ("physical", 2), ("physical", 3), ("semantic", 0), ("semantic", 1))
    qdata = s["3c"]
    require(qdata.q05.min() >= -.4 and qdata.q95.max() <= .6,
            "The proposed [-0.4, 0.6] coefficient axis would clip real intervals")
    for r, dataset in enumerate(DATASETS):
        a, b, c = axes[r]
        row_label(fig, a, dataset)
        heat = s["3a"].query("dataset == @dataset and available == True").set_index(["expert_label", "relation", "order"])
        for yi, expert in enumerate(EXPERTS):
            for xi, (rel, order) in zip(x_heat, relation_orders):
                val = float(heat.loc[(expert, rel, order), "effective_alpha_mean_seed"])
                rgba = cmap(norm(val))
                a.add_patch(Rectangle((xi-.5, yi-.5), 1, 1, facecolor=rgba, edgecolor="white", linewidth=.6))
                a.text(xi, yi, f"{val:.2f}", color=contrast_text(rgba), ha="center", va="center", fontsize=7.5)
        a.set(xlim=(-.5, 5.85), ylim=(3.5, -.5), yticks=range(4), yticklabels=EXPERTS,
              xticks=x_heat, xticklabels=("k=0", "k=1", "k=2", "k=3", "k=0", "k=1"))
        a.tick_params(axis="both", length=0, pad=3)
        for spine in a.spines.values():
            spine.set_visible(False)
        if r == 0:
            for x, label in ((1.5, "Physical"), (4.85, "Semantic")):
                a.text(x, 1.045, label, transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
            a.hlines((1.018, 1.018), (-.45, 3.9), (3.45, 5.8),
                     transform=a.get_xaxis_transform(), color=P["slate"], linewidth=.5, clip_on=False)
        weights = s["3b"].query("dataset == @dataset").pivot(index="context", columns="expert_label", values="mean_weight_mean_seed").reindex(index=CONTEXTS, columns=EXPERTS).to_numpy()*100
        left = np.zeros(len(CONTEXTS))
        for ei, color in enumerate(EXPERT_COLORS):
            b.barh(range(4), weights[:, ei], left=left, height=.68, color=color,
                   edgecolor="white", linewidth=.5, zorder=3)
            for yi in range(4):
                val = weights[yi, ei]
                if val >= 12:
                    b.text(left[yi]+val/2, yi, f"{val:.0f}%", ha="center", va="center", fontsize=7.5,
                           color=contrast_text(colors.to_rgba(color)), zorder=4)
            left += weights[:, ei]
        b.set(xlim=(0, 100), ylim=(3.55, -.55), yticks=range(4), yticklabels=CONTEXTS,
              xticks=(0, 25, 50, 75, 100))
        b.tick_params(axis="y", length=0, pad=3)
        axis_style(b, "x")
        if r == 0:
            b.tick_params(axis="x", labelbottom=False)
        for context, offset, color, marker in zip(("T-P", "V-P"), (-.15, .15), MODAL_COLORS, ("o", "D")):
            q = qdata.query("dataset == @dataset and context == @context").set_index("order").reindex(range(4))
            x = np.arange(4)+offset
            c.vlines(x, q.q05, q.q95, colors=color, linewidth=.95, zorder=3)
            c.hlines(q.q05, x-.055, x+.055, colors=color, linewidth=.8, zorder=3)
            c.hlines(q.q95, x-.055, x+.055, colors=color, linewidth=.8, zorder=3)
            for xi, lo, hi in zip(x, q.q25, q.q75):
                c.add_patch(Rectangle((xi-.07, lo), .14, hi-lo,
                            facecolor=colors.to_rgba(color, .24), edgecolor=color,
                            linewidth=.75, zorder=4))
            c.plot(x, q["median"], linestyle="none", marker=marker, markersize=3.7,
                   markerfacecolor="white", markeredgecolor=color, markeredgewidth=.85, zorder=5)
        c.axhline(0, color=P["slate"], linewidth=.8, linestyle=(0, (3, 2)), zorder=2)
        c.set(xlim=(-.5, 3.5), ylim=(-.4, .6), xticks=range(4), yticks=(-.4, -.2, 0, .2, .4, .6))
        axis_style(c)
        if r == 0:
            c.tick_params(axis="x", labelbottom=False)
    title(fig, axes[0][0], "a", "Multi-order\nexpert profiles")
    title(fig, axes[0][1], "b", "Context-dependent\nexpert preferences")
    title(fig, axes[0][2], "c", "Node-wise adaptive\nfiltering")
    for col, xlabel in ((1, "Mean routing weight (%)"), (2, "Propagation order")):
        axes[1][col].set_xlabel(xlabel, labelpad=4)
    box = axes[0][2].get_position()
    fig.text(box.x0-.069, .53, "Routing-weighted coefficient", rotation=90,
             va="center", ha="center", fontsize=8.5)
    a_box = axes[1][0].get_position()
    cbax = fig.add_axes([a_box.x0+.012, .116, a_box.width-.024, .025])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbax,
                       orientation="horizontal", ticks=(-.8, -.4, 0, .4, .8))
    bar.outline.set_visible(False)
    if bar.solids is not None:
        bar.solids.set_rasterized(False)
        bar.solids.set_edgecolor("face")
    bar.ax.tick_params(labelsize=7.5, pad=2, length=2)
    bar.set_label("Effective coefficient", fontsize=8.5, labelpad=3)
    b_box = axes[1][1].get_position()
    fig.legend([Patch(facecolor=c) for c in EXPERT_COLORS], EXPERTS,
               loc="upper center", bbox_to_anchor=((b_box.x0+b_box.x1)/2, .109), ncol=4,
               frameon=False, handlelength=.8, handletextpad=.25, columnspacing=.55, borderaxespad=0)
    c_box = axes[1][2].get_position()
    cx = (c_box.x0+c_box.x1)/2
    medians = [Line2D([], [], color=color, marker=marker, markerfacecolor="white",
                     markeredgewidth=.85, linestyle="none", markersize=3.7, label=label)
               for color, marker, label in zip(MODAL_COLORS, ("o", "D"), ("Text median", "Visual median"))]
    fig.legend(handles=medians, loc="upper center", bbox_to_anchor=(cx, .128),
               ncol=2, frameon=False, handlelength=1, handletextpad=.35, columnspacing=.75, borderaxespad=0)
    capped = Line2D([], [], color=P["text"], label="Q05–Q95")
    interval_handles = [Patch(facecolor=colors.to_rgba(P["text"], .24),
                              edgecolor=P["text"], linewidth=.75, label="Q25–Q75"), capped]
    fig.legend(handles=interval_handles, loc="upper center", bbox_to_anchor=(cx, .062), ncol=2,
               frameon=False, fontsize=7.5, handlelength=1, handletextpad=.5, columnspacing=1.1,
               borderaxespad=0, handler_map={capped: CappedRangeHandler()})
    return fig


def make_figure4(s):
    fig = plt.figure(figsize=(7.1, 2.8))
    grid = fig.add_gridspec(2, 2, left=.105, right=.985, bottom=.245, top=.832,
                           width_ratios=(1, 1), wspace=.34, hspace=.28)
    axes = [[fig.add_subplot(grid[r, col]) for col in range(2)] for r in range(2)]
    for r, dataset in enumerate(DATASETS):
        a, b = axes[r]
        row_label(fig, a, dataset)
        for target, offset, color in zip(TARGETS, (-.18, .18), MODAL_COLORS):
            d = s["4a"].query("dataset == @dataset and target_modality == @target").set_index("expert_label").reindex(EXPERTS)
            a.bar(np.arange(4)+offset, d.delta_mean_seed*100, yerr=d.delta_std_seed*100,
                  width=.33, color=color, edgecolor="white", linewidth=.4, zorder=3,
                  error_kw={"ecolor": P["text"], "elinewidth": .7, "capsize": 1.7, "capthick": .7})
        a.axhline(0, color=P["text"], linewidth=.55, alpha=.85, zorder=2)
        a.set(xlim=(-.6, 3.6), ylim=(-50, 50), xticks=range(4), xticklabels=EXPERTS, yticks=(-50, -25, 0, 25, 50))
        axis_style(a)
        offsets = (-.24, 0, .24)
        for source, offset, color in zip(SOURCES, offsets, SOURCE_COLORS):
            e = s["4b"].query("dataset == @dataset and source == @source").set_index("target_modality").reindex(TARGETS)
            x = np.arange(2)+offset
            b.bar(x, e.mean_weight_mean_seed*100, width=.22, color=color, edgecolor="white", linewidth=.4, zorder=3)
            for seed, jitter in zip(SEEDS, (-.043, 0, .043)):
                raw = s["4b_seeds"].query("dataset == @dataset and source == @source and seed == @seed").set_index("target_modality").reindex(TARGETS)
                b.scatter(x+jitter, raw.mean_weight*100, s=10, color=P["text"], edgecolor="white", linewidth=.35,
                          clip_on=False, zorder=4)
        b.set(xlim=(-.57, 1.57), ylim=(0, 100), xticks=(0, 1),
              xticklabels=("Text target", "Visual target"), yticks=(0, 25, 50, 75, 100))
        axis_style(b)
        if r == 0:
            for ax in (a, b):
                ax.tick_params(axis="x", labelbottom=False)
    title(fig, axes[0][0], "a", "Cross-modal routing\nredistribution")
    title(fig, axes[0][1], "b", "Cross-modal source\npreferences")
    for col, label in ((0, "Routing change (pp)"), (1, "Source weight (%)")):
        box = axes[0][col].get_position()
        fig.text(box.x0-(.043 if col == 0 else .071), .5385, label, rotation=90,
                 ha="center", va="center", fontsize=8.5)
    left = axes[1][0].get_position()
    right = axes[1][1].get_position()
    fig.legend(handles=modal_handles(), loc="upper center", bbox_to_anchor=((left.x0+left.x1)/2, .111),
               ncol=2, frameon=False, handlelength=1.2, columnspacing=1.5, handletextpad=.45, borderaxespad=0)
    handles = [Patch(facecolor=c, label=l) for c, l in zip(SOURCE_COLORS, SOURCE_LABELS)]
    handles.append(Line2D([], [], color=P["text"], marker="o", linestyle="none", markersize=3.2, label="Individual seed"))
    # Matplotlib fills legend columns first; arrange row-major reading order explicitly.
    legend_handles = [handles[0], handles[2], handles[1], handles[3]]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=((right.x0+right.x1)/2, .135),
               ncol=2, frameon=False, handlelength=1.1, handletextpad=.4, columnspacing=.9,
               labelspacing=.4, borderaxespad=0)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    experiment = args.experiment_dir.resolve()
    output = args.output_dir.resolve() if args.output_dir else experiment / "figures/historical/figure34_v2_reproduction"
    require(output != experiment / "figures", "Historical V2 output cannot overwrite the formal figure directory")
    output.mkdir(parents=True, exist_ok=True)
    selected, hashes, checks, profile = load_and_validate(experiment)
    font = set_style()
    audit = output / "audit"
    audit.mkdir(exist_ok=True)
    for panel, frame in selected.items():
        frame.to_csv(audit / f"panel_{panel}_display_values.csv", index=False)
    figures = {"figure3": make_figure3(selected), "figure4": make_figure4(selected)}
    dimensions, outputs = {}, {}
    for name, fig in figures.items():
        fig.canvas.draw()
        dimensions[name] = list(fig.get_size_inches())
        for extension in ("pdf", "svg", "png"):
            path = output / f"{name}.{extension}"
            # Fixed canvas and default bounding box keep every format identical in extent.
            fig.savefig(path, dpi=600, facecolor="white")
            outputs[path.name] = sha256(path)
        plt.close(fig)
    for rel, old_hash in hashes.items():
        require(sha256(experiment / rel) == old_hash, f"Input modified during plotting: {rel}")
    checks.append("All 14 read-only inputs unchanged after actual rendering")
    report = {"status": "PASS", "base_commit": COMMIT, "figure_class": "RESULT",
              "font": font, "font_file": font_manager.findfont(font_manager.FontProperties(family=font)),
              "dimensions_inches": dimensions, "png_dpi": 600, "checks": checks,
              "profile": profile, "input_sha256": hashes, "output_sha256": outputs,
              "palette": P, "command": "python experiments/mrage_figure34_mechanism/figures/plot_figure34.py",
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "pandas": pd.__version__, "matplotlib": matplotlib.__version__, "platform": platform.platform()},
              "plot_script_sha256": sha256(Path(__file__)),
              "git_status": "codex/mrage-figure34-plotting; publication tracked separately through connected GitHub tools.",
              "figure_version": "v2", "scientific_content_review": "APPROVED_BY_RESEARCHER",
              "final_visual_approval": "PENDING", "manuscript_insertion": "NOT_REQUESTED"}
    (output / "data_validation.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "font": font, "dimensions_inches": dimensions,
                      "checks": checks, "output_directory": str(output)}, indent=2))


if __name__ == "__main__":
    if "--historical-v2" in sys.argv:
        sys.argv.remove("--historical-v2")
        main()
    else:
        from plot_figure4_v4 import main as render_current_figure4
        render_current_figure4()
