#!/usr/bin/env python3
"""Independently recompute all Figure 3 / Figure 4 mechanism statistics from archived NPZ records.

Only archived validation-node records (``data/node_records/*.npz``), the frozen
config, checkpoint provenance metadata, and (for status/parity evidence only)
local run summaries are read.  No model forward or training is performed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.mrage_figure34_common import (  # noqa: E402
    COLLABORATIVE_CONTEXT_NAMES,
    CONTEXT_NAMES,
    EXPERT_LABELS,
    ORDER_AVAILABLE,
    PRIVATE_CONTEXT_NAMES,
    PRIVATE_CONTEXT_RELATION_INDEX,
    RELATION_MAX_ORDER,
    RELATIONS,
    SOURCE_NAMES,
    TARGET_MODALITIES,
    ProtocolConflictError,
    aggregate_seed_values,
    atomic_write_json,
    compute_code_tree_sha256,
    describe_values,
    environment_info,
    experiment_protocol_hash,
    load_checkpoint_sources,
    load_experiment_config,
    load_node_record,
    protocol_dict,
    recompute_scope_masks,
    recompute_weighted_alpha,
    sha256_file,
    total_variation,
    utc_now,
    validate_late_weights,
    validate_node_record,
    validate_route_weights,
    write_csv,
)

BASE_BRANCH = "codex/mrage-figure1-empirical"
BASE_COMMIT = "22dbf5006e25711a9d55e59dcf3532ca6a85a476"
EXPERIMENT_BRANCH = "codex/mrage-figure34-mechanism"
WEIGHT_TOL = 1.0e-5
ALPHA_TOL = 1.0e-6
WEIGHTED_ALPHA_TOL = 5.0e-6
LATE_TOL = 1.0e-5
PARITY_TOL = 1.0e-6

STATS_KEYS = (
    "mean",
    "std_node",
    "min",
    "q05",
    "q25",
    "median",
    "q75",
    "q95",
    "max",
    "whisker_low",
    "whisker_high",
    "outlier_low_count",
    "outlier_high_count",
)


def git_head() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        return None


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    number = float(text)
    return number if math.isfinite(number) else None


def _bool_from_text(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _relation_for_private_context(context: str) -> str:
    return "physical" if context in ("T-P", "V-P") else "semantic"


def _modality_for_context(context: str) -> str:
    return "text" if context.startswith("T") else "visual"


def _mean_over_scope(weights: np.ndarray, mask: np.ndarray) -> tuple[int, np.ndarray | None]:
    n_nodes = int(np.asarray(mask, dtype=bool).sum())
    if n_nodes == 0:
        return 0, None
    return n_nodes, np.asarray(weights, dtype=np.float64)[mask].mean(axis=0)


def _rows_to_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_all_rows(
    cfg: DictConfig,
    records: dict[tuple[str, int], dict[str, np.ndarray]],
    dataset_infos: dict[str, dict[str, Any]],
    output_root: Path,
) -> dict[str, Any]:
    datasets = [str(dataset) for dataset in cfg.datasets]
    seeds = [int(seed) for seed in cfg.training_seeds]
    # ------------------------------------------------------------------ A
    a_per_seed: list[dict[str, Any]] = []
    for (dataset, seed), record in sorted(records.items(), key=lambda item: (datasets.index(item[0][0]), item[0][1])):
        theta = np.asarray(record["theta"], dtype=np.float64)
        alpha = np.asarray(record["effective_alpha"], dtype=np.float64)
        available = np.asarray(record["order_available"], dtype=bool)
        for relation_index, relation in enumerate(RELATIONS):
            for expert_id in range(4):
                for order in range(4):
                    a_per_seed.append(
                        {
                            "dataset": dataset,
                            "seed": seed,
                            "relation": relation,
                            "relation_max_order": RELATION_MAX_ORDER[relation_index],
                            "expert_id": expert_id,
                            "expert_label": EXPERT_LABELS[expert_id],
                            "order": order,
                            "theta": float(theta[expert_id, order]),
                            "effective_alpha": float(alpha[relation_index, expert_id, order]),
                            "order_available": bool(available[relation_index, order]),
                        }
                    )
    a_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in a_per_seed:
        key = (
            row["dataset"],
            row["relation"],
            row["relation_max_order"],
            row["expert_id"],
            row["expert_label"],
            row["order"],
            row["order_available"],
        )
        a_groups[key].append(row)
    a_summary: list[dict[str, Any]] = []
    for key, group_rows in a_groups.items():
        dataset, relation, max_order, expert_id, expert_label, order, available = key
        theta_by_seed = {int(r["seed"]): r["theta"] for r in group_rows}
        theta_agg = aggregate_seed_values(theta_by_seed, ddof=int(cfg.statistics.std_seed_ddof))
        if available:
            alpha_by_seed = {int(r["seed"]): r["effective_alpha"] for r in group_rows}
            alpha_agg = aggregate_seed_values(alpha_by_seed, ddof=int(cfg.statistics.std_seed_ddof))
            alpha_mean, alpha_std = alpha_agg["mean_seed"], alpha_agg["std_seed"]
        else:
            alpha_mean, alpha_std = None, None
        a_summary.append(
            {
                "dataset": dataset,
                "relation": relation,
                "relation_max_order": max_order,
                "expert_id": expert_id,
                "expert_label": expert_label,
                "order": order,
                "order_available": available,
                "n_seeds": theta_agg["n_seeds"],
                "theta_mean_seed": theta_agg["mean_seed"],
                "theta_std_seed": theta_agg["std_seed"],
                "effective_alpha_mean_seed": alpha_mean,
                "effective_alpha_std_seed": alpha_std,
            }
        )
    a_plot = [
        {
            "dataset": row["dataset"],
            "relation": row["relation"],
            "expert_id": row["expert_id"],
            "expert_label": row["expert_label"],
            "order": row["order"],
            "available": row["order_available"],
            "n_seeds": row["n_seeds"],
            "effective_alpha_mean_seed": row["effective_alpha_mean_seed"] if row["order_available"] else None,
            "effective_alpha_std_seed": row["effective_alpha_std_seed"] if row["order_available"] else None,
        }
        for row in a_summary
    ]

    # ------------------------------------------------------------------ B
    b_per_seed: list[dict[str, Any]] = []
    b_checks = {"max_weight_sum_error": 0.0, "checked": 0}
    for (dataset, seed), record in sorted(records.items(), key=lambda item: (datasets.index(item[0][0]), item[0][1])):
        route = np.asarray(record["route_weights"], dtype=np.float64)
        masks = recompute_scope_masks(record)
        context_index = {name: index for index, name in enumerate(CONTEXT_NAMES)}
        for scope in ("common_supported_validation", "context_supported_validation"):
            for context in PRIVATE_CONTEXT_NAMES:
                ci = context_index[context]
                mask = (
                    masks["common_supported_validation"]
                    if scope == "common_supported_validation"
                    else masks["context_supported_validation"][context]
                )
                n_nodes, mean_w = _mean_over_scope(route[ci], mask)
                if mean_w is not None:
                    b_checks["max_weight_sum_error"] = max(
                        b_checks["max_weight_sum_error"], abs(float(mean_w.sum()) - 1.0)
                    )
                    b_checks["checked"] += 1
                for expert_id in range(4):
                    b_per_seed.append(
                        {
                            "dataset": dataset,
                            "seed": seed,
                            "context": context,
                            "modality": _modality_for_context(context),
                            "relation": _relation_for_private_context(context),
                            "scope": scope,
                            "n_nodes": n_nodes,
                            "expert_id": expert_id,
                            "expert_label": EXPERT_LABELS[expert_id],
                            "mean_weight": None if mean_w is None else float(mean_w[expert_id]),
                        }
                    )
    b_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in b_per_seed:
        key = (
            row["dataset"], row["context"], row["modality"], row["relation"],
            row["scope"], row["expert_id"], row["expert_label"],
        )
        b_groups[key].append(row)
    b_summary: list[dict[str, Any]] = []
    for key, group_rows in b_groups.items():
        dataset, context, modality, relation, scope, expert_id, expert_label = key
        by_seed = {int(r["seed"]): r["mean_weight"] for r in group_rows}
        agg = aggregate_seed_values(by_seed, ddof=int(cfg.statistics.std_seed_ddof))
        n_nodes_values = sorted({int(r["n_nodes"]) for r in group_rows})
        b_summary.append(
            {
                "dataset": dataset,
                "context": context,
                "modality": modality,
                "relation": relation,
                "scope": scope,
                "expert_id": expert_id,
                "expert_label": expert_label,
                "n_seeds": agg["n_seeds"],
                "n_nodes": n_nodes_values[0] if len(n_nodes_values) == 1 else None,
                "mean_seed": agg["mean_seed"],
                "std_seed": agg["std_seed"],
            }
        )
    b_plot = [
        {
            "dataset": row["dataset"],
            "context": row["context"],
            "modality": row["modality"],
            "relation": row["relation"],
            "scope": row["scope"],
            "expert_id": row["expert_id"],
            "expert_label": row["expert_label"],
            "n_seeds": row["n_seeds"],
            "n_nodes": row["n_nodes"],
            "mean_weight_mean_seed": row["mean_seed"],
            "mean_weight_std_seed": row["std_seed"],
        }
        for row in b_summary
    ]

    # ------------------------------------------------------------------ C
    c_per_seed: list[dict[str, Any]] = []
    weighted_checks = {"max_abs_diff": 0.0, "min_value": None, "max_value": None}
    for (dataset, seed), record in sorted(records.items(), key=lambda item: (datasets.index(item[0][0]), item[0][1])):
        weighted = np.asarray(record["weighted_alpha"], dtype=np.float64)
        available_matrix = np.asarray(record["weighted_alpha_available"], dtype=bool)
        masks = recompute_scope_masks(record)
        context_index = {name: index for index, name in enumerate(CONTEXT_NAMES)}
        for context in PRIVATE_CONTEXT_NAMES:
            ci = context_index[context]
            modality = _modality_for_context(context)
            relation = _relation_for_private_context(context)
            relation_index = 0 if relation == "physical" else 1
            scope_masks = {
                "all_validation": masks["all_validation"],
                "common_supported_validation": masks["common_supported_validation"],
                "context_supported_validation": masks["context_supported_validation"][context],
            }
            for scope, mask in scope_masks.items():
                n_nodes = int(np.asarray(mask, dtype=bool).sum())
                for order in range(4):
                    order_available = bool(available_matrix[ci, order])
                    if order_available and n_nodes > 0:
                        values = weighted[ci, mask, order]
                        stats = describe_values(
                            values,
                            quantile_method=str(cfg.statistics.quantile_method),
                            tukey_iqr_factor=float(cfg.statistics.tukey_iqr_factor),
                            std_node_ddof=int(cfg.statistics.std_node_ddof),
                        )
                    else:
                        stats = {
                            "n": 0 if n_nodes == 0 else n_nodes,
                            "mean": None,
                            "std_node": None,
                            "min": None,
                            "q05": None,
                            "q25": None,
                            "median": None,
                            "q75": None,
                            "q95": None,
                            "max": None,
                            "whisker_low": None,
                            "whisker_high": None,
                            "outlier_low_count": None,
                            "outlier_high_count": None,
                        }
                    row = {
                        "dataset": dataset,
                        "seed": seed,
                        "context": context,
                        "modality": modality,
                        "relation": relation,
                        "scope": scope,
                        "order": order,
                        "order_available": order_available,
                        "n_nodes": n_nodes,
                    }
                    for key in STATS_KEYS:
                        row[key] = stats[key]
                    c_per_seed.append(row)
    weighted_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in c_per_seed:
        key = (
            row["dataset"], row["context"], row["modality"], row["relation"],
            row["scope"], row["order"], row["order_available"],
        )
        weighted_groups[key].append(row)
    c_summary: list[dict[str, Any]] = []
    for key, group_rows in weighted_groups.items():
        dataset, context, modality, relation, scope, order, order_available = key
        n_nodes_values = sorted({int(r["n_nodes"]) for r in group_rows})
        n_nodes = n_nodes_values[0] if len(n_nodes_values) == 1 else None
        seed_count = len({int(r["seed"]) for r in group_rows})
        for statistic in STATS_KEYS:
            by_seed = {int(r["seed"]): r[statistic] for r in group_rows}
            agg = aggregate_seed_values(by_seed, ddof=int(cfg.statistics.std_seed_ddof))
            c_summary.append(
                {
                    "dataset": dataset,
                    "context": context,
                    "modality": modality,
                    "relation": relation,
                    "scope": scope,
                    "order": order,
                    "order_available": order_available,
                    "n_seeds": seed_count,
                    "n_nodes": n_nodes,
                    "statistic": statistic,
                    "mean_seed": agg["mean_seed"],
                    "std_seed": agg["std_seed"],
                }
            )
    c_plot = [
        row
        for row in c_per_seed
        if row["scope"] == "common_supported_validation"
    ]

    # ------------------------------------------------------------------ D
    d_per_seed: list[dict[str, Any]] = []
    d_tv_per_seed: list[dict[str, Any]] = []
    d_checks = {"max_tv_out_of_range": 0.0, "checked": 0}
    for (dataset, seed), record in sorted(records.items(), key=lambda item: (datasets.index(item[0][0]), item[0][1])):
        route = np.asarray(record["route_weights"], dtype=np.float64)
        masks = recompute_scope_masks(record)
        context_index = {name: index for index, name in enumerate(CONTEXT_NAMES)}
        for target in TARGET_MODALITIES:
            private_context = "T-P" if target == "text" else "V-P"
            collab_context = "T-C" if target == "text" else "V-C"
            private_ci = context_index[private_context]
            collab_ci = context_index[collab_context]
            for scope in ("cross_active_validation", "physical_supported_validation"):
                mask = masks[scope][target]
                n_nodes = int(np.asarray(mask, dtype=bool).sum())
                for stage, ci, stage_context in (
                    ("private", private_ci, private_context),
                    ("collaborative", collab_ci, collab_context),
                ):
                    _, mean_w = _mean_over_scope(route[ci], mask)
                    for expert_id in range(4):
                        d_per_seed.append(
                            {
                                "dataset": dataset,
                                "seed": seed,
                                "target_modality": target,
                                "scope": scope,
                                "stage": stage,
                                "stage_context": stage_context,
                                "expert_id": expert_id,
                                "expert_label": EXPERT_LABELS[expert_id],
                                "n_nodes": n_nodes,
                                "mean_weight": None if mean_w is None else float(mean_w[expert_id]),
                            }
                        )
                if n_nodes > 0:
                    tv = total_variation(
                        route[private_ci][mask], route[collab_ci][mask]
                    )
                    d_checks["max_tv_out_of_range"] = max(
                        d_checks["max_tv_out_of_range"],
                        float(max(0.0, float(tv.max()) - 1.0, float(-tv.min()))),
                    )
                    d_checks["checked"] += 1
                    d_tv_per_seed.append(
                        {
                            "dataset": dataset,
                            "seed": seed,
                            "target_modality": target,
                            "scope": scope,
                            "n_nodes": n_nodes,
                            "mean_tv": float(tv.mean()),
                            "std_tv_node": float(tv.std(ddof=int(cfg.statistics.std_node_ddof))) if n_nodes > 1 else None,
                            "min_tv": float(tv.min()),
                            "median_tv": float(np.quantile(tv, 0.5, method=str(cfg.statistics.quantile_method))),
                            "max_tv": float(tv.max()),
                        }
                    )
                else:
                    d_tv_per_seed.append(
                        {
                            "dataset": dataset,
                            "seed": seed,
                            "target_modality": target,
                            "scope": scope,
                            "n_nodes": 0,
                            "mean_tv": None,
                            "std_tv_node": None,
                            "min_tv": None,
                            "median_tv": None,
                            "max_tv": None,
                        }
                    )
    # D routing summary with paired private/collaborative deltas.
    d_pivot: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in d_per_seed:
        group = (
            row["dataset"], row["target_modality"], row["scope"],
            row["expert_id"], row["expert_label"], int(row["seed"]),
        )
        entry = d_pivot.setdefault(
            group,
            {
                "n_nodes": row["n_nodes"],
                "private": None,
                "collaborative": None,
            },
        )
        entry[row["stage"]] = row["mean_weight"]
    d_group_keys = sorted(
        {(key[0], key[1], key[2], key[3], key[4]) for key in d_pivot},
        key=lambda item: (
            datasets.index(item[0]),
            TARGET_MODALITIES.index(item[1]),
            ("cross_active_validation", "physical_supported_validation").index(item[2]),
            item[3],
        ),
    )
    d_summary: list[dict[str, Any]] = []
    for dataset, target, scope, expert_id, expert_label in d_group_keys:
        private_by_seed: dict[int, float] = {}
        collab_by_seed: dict[int, float] = {}
        n_nodes_values: set[int] = set()
        for key, entry in d_pivot.items():
            if key[:5] != (dataset, target, scope, expert_id, expert_label):
                continue
            seed = int(key[5])
            n_nodes_values.add(int(entry["n_nodes"]))
            if entry["private"] is not None:
                private_by_seed[seed] = float(entry["private"])
            if entry["collaborative"] is not None:
                collab_by_seed[seed] = float(entry["collaborative"])
        seeds_present = sorted(set(private_by_seed) & set(collab_by_seed))
        private_agg = aggregate_seed_values(private_by_seed, ddof=int(cfg.statistics.std_seed_ddof))
        collab_agg = aggregate_seed_values(collab_by_seed, ddof=int(cfg.statistics.std_seed_ddof))
        delta_by_seed = {
            seed: collab_by_seed[seed] - private_by_seed[seed]
            for seed in seeds_present
        }
        delta_agg = aggregate_seed_values(delta_by_seed, ddof=int(cfg.statistics.std_seed_ddof))
        d_summary.append(
            {
                "dataset": dataset,
                "target_modality": target,
                "scope": scope,
                "expert_id": expert_id,
                "expert_label": expert_label,
                "n_seeds": delta_agg["n_seeds"],
                "n_nodes": next(iter(n_nodes_values)) if len(n_nodes_values) == 1 else None,
                "private_mean_weight_mean_seed": private_agg["mean_seed"],
                "private_mean_weight_std_seed": private_agg["std_seed"],
                "collaborative_mean_weight_mean_seed": collab_agg["mean_seed"],
                "collaborative_mean_weight_std_seed": collab_agg["std_seed"],
                "delta_mean_seed": delta_agg["mean_seed"],
                "delta_std_seed": delta_agg["std_seed"],
            }
        )
    d_plot = [
        {
            "dataset": row["dataset"],
            "target_modality": row["target_modality"],
            "scope": row["scope"],
            "expert_id": row["expert_id"],
            "expert_label": row["expert_label"],
            "n_seeds": row["n_seeds"],
            "n_nodes": row["n_nodes"],
            "private_mean_weight_mean_seed": row["private_mean_weight_mean_seed"],
            "private_mean_weight_std_seed": row["private_mean_weight_std_seed"],
            "collaborative_mean_weight_mean_seed": row["collaborative_mean_weight_mean_seed"],
            "collaborative_mean_weight_std_seed": row["collaborative_mean_weight_std_seed"],
            "delta_mean_seed": row["delta_mean_seed"],
            "delta_std_seed": row["delta_std_seed"],
        }
        for row in d_summary
    ]
    d_tv_summary: list[dict[str, Any]] = []
    tv_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in d_tv_per_seed:
        tv_groups[(row["dataset"], row["target_modality"], row["scope"])].append(row)
    for key, group_rows in tv_groups.items():
        dataset, target, scope = key
        by_seed = {int(r["seed"]): r["mean_tv"] for r in group_rows}
        agg = aggregate_seed_values(by_seed, ddof=int(cfg.statistics.std_seed_ddof))
        n_nodes_values = sorted({int(r["n_nodes"]) for r in group_rows})
        d_tv_summary.append(
            {
                "dataset": dataset,
                "target_modality": target,
                "scope": scope,
                "n_seeds": agg["n_seeds"],
                "n_nodes": n_nodes_values[0] if len(n_nodes_values) == 1 else None,
                "mean_seed": agg["mean_seed"],
                "std_seed": agg["std_seed"],
            }
        )

    # ------------------------------------------------------------------ E
    e_per_seed: list[dict[str, Any]] = []
    late_checks = {"max_weight_sum_error": 0.0, "checked": 0}
    for (dataset, seed), record in sorted(records.items(), key=lambda item: (datasets.index(item[0][0]), item[0][1])):
        late_weights = np.asarray(record["late_source_weights"], dtype=np.float64)
        masks = recompute_scope_masks(record)
        for target_index, target in enumerate(TARGET_MODALITIES):
            for scope in ("all_validation", "both_sources_available_validation"):
                mask = (
                    masks["all_validation"]
                    if scope == "all_validation"
                    else masks["both_sources_available_validation"][target]
                )
                n_nodes, mean_w = _mean_over_scope(late_weights[target_index], mask)
                if mean_w is not None:
                    late_checks["max_weight_sum_error"] = max(
                        late_checks["max_weight_sum_error"], abs(float(mean_w.sum()) - 1.0)
                    )
                    late_checks["checked"] += 1
                for source_index, source in enumerate(SOURCE_NAMES):
                    e_per_seed.append(
                        {
                            "dataset": dataset,
                            "seed": seed,
                            "target_modality": target,
                            "scope": scope,
                            "source": source,
                            "n_nodes": n_nodes,
                            "mean_weight": None if mean_w is None else float(mean_w[source_index]),
                        }
                    )
    e_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in e_per_seed:
        e_groups[
            (row["dataset"], row["target_modality"], row["scope"], row["source"])
        ].append(row)
    e_summary: list[dict[str, Any]] = []
    for key, group_rows in e_groups.items():
        dataset, target, scope, source = key
        by_seed = {int(r["seed"]): r["mean_weight"] for r in group_rows}
        agg = aggregate_seed_values(by_seed, ddof=int(cfg.statistics.std_seed_ddof))
        n_nodes_values = sorted({int(r["n_nodes"]) for r in group_rows})
        e_summary.append(
            {
                "dataset": dataset,
                "target_modality": target,
                "scope": scope,
                "source": source,
                "n_seeds": agg["n_seeds"],
                "n_nodes": n_nodes_values[0] if len(n_nodes_values) == 1 else None,
                "mean_seed": agg["mean_seed"],
                "std_seed": agg["std_seed"],
            }
        )
    e_plot = [
        {
            "dataset": row["dataset"],
            "target_modality": row["target_modality"],
            "scope": row["scope"],
            "source": row["source"],
            "n_seeds": row["n_seeds"],
            "n_nodes": row["n_nodes"],
            "mean_weight_mean_seed": row["mean_seed"],
            "mean_weight_std_seed": row["std_seed"],
        }
        for row in e_summary
    ]

    # ------------------------------------------------------------- Scopes
    scope_counts: list[dict[str, Any]] = []
    scope_definitions = OmegaConf.to_container(cfg.scopes, resolve=True)
    for (dataset, seed), record in sorted(records.items(), key=lambda item: (datasets.index(item[0][0]), item[0][1])):
        masks = recompute_scope_masks(record)
        n_val = int(np.asarray(record["node_id"]).shape[0])
        contexts = [str(v) for v in record["context_names"].tolist()]
        context_index = {name: index for index, name in enumerate(contexts)}
        base = {
            "dataset": dataset,
            "seed": seed,
            "n_validation": n_val,
            "analysis_task": "",
            "scope": "",
            "context": "",
            "target_modality": "",
        }
        scope_counts.append(
            {
                **base,
                "analysis_task": "shared",
                "scope": "all_validation",
                "n_nodes": n_val,
                "coverage_ratio": 1.0 if n_val else None,
                "scope_definition": scope_definitions["all_validation"],
            }
        )
        common = masks["common_supported_validation"]
        scope_counts.append(
            {
                **base,
                "analysis_task": "B/C",
                "scope": "common_supported_validation",
                "n_nodes": int(common.sum()),
                "coverage_ratio": float(common.sum()) / n_val if n_val else None,
                "scope_definition": scope_definitions["common_supported_validation"],
            }
        )
        for context in PRIVATE_CONTEXT_NAMES:
            context_mask = masks["context_supported_validation"][context]
            scope_counts.append(
                {
                    **base,
                    "analysis_task": "B/C",
                    "scope": "context_supported_validation",
                    "context": context,
                    "n_nodes": int(context_mask.sum()),
                    "coverage_ratio": float(context_mask.sum()) / n_val if n_val else None,
                    "scope_definition": scope_definitions["context_supported_validation"],
                }
            )
        # D rows per target.
        for target_index, target in enumerate(TARGET_MODALITIES):
            cross = np.asarray(record["cross_nonzero"][target_index], dtype=bool)
            physical_mask = masks["physical_supported_validation"][target]
            cross_active_mask = masks["cross_active_validation"][target]
            cn_all = int(cross.sum())
            fallback_all = n_val - cn_all
            cn_phys = int((cross & physical_mask).sum())
            n_phys = int(physical_mask.sum())
            scope_counts.append(
                {
                    **base,
                    "analysis_task": "D",
                    "scope": "physical_supported_validation",
                    "target_modality": target,
                    "n_nodes": n_phys,
                    "coverage_ratio": float(n_phys) / n_val if n_val else None,
                    "cross_nonzero_count_in_scope": cn_phys,
                    "cross_nonzero_ratio_in_scope": float(cn_phys) / n_phys if n_phys else None,
                    "fallback_count_in_scope": n_phys - cn_phys,
                    "cross_nonzero_count_over_validation": cn_all,
                    "cross_nonzero_ratio_over_validation": float(cn_all) / n_val if n_val else None,
                    "fallback_count_over_validation": fallback_all,
                    "scope_definition": scope_definitions["physical_supported_validation"],
                }
            )
            n_cross = int(cross_active_mask.sum())
            scope_counts.append(
                {
                    **base,
                    "analysis_task": "D",
                    "scope": "cross_active_validation",
                    "target_modality": target,
                    "n_nodes": n_cross,
                    "coverage_ratio": float(n_cross) / n_val if n_val else None,
                    "cross_nonzero_count_in_scope": n_cross,
                    "cross_nonzero_ratio_in_scope": 1.0 if n_cross else None,
                    "fallback_count_in_scope": 0,
                    "cross_nonzero_count_over_validation": cn_all,
                    "cross_nonzero_ratio_over_validation": float(cn_all) / n_val if n_val else None,
                    "fallback_count_over_validation": fallback_all,
                    "scope_definition": scope_definitions["cross_active_validation"],
                }
            )
        # E rows per target.
        for target_index, target in enumerate(TARGET_MODALITIES):
            sem = np.asarray(record["late_support_sem"][target_index], dtype=bool)
            self_sup = np.asarray(record["late_support_self"][target_index], dtype=bool)
            both = sem & self_sup
            sem_only = sem & ~self_sup
            self_only = ~sem & self_sup
            neither = ~sem & ~self_sup
            counts = {
                "semantic_supported_count": int(sem.sum()),
                "semantic_supported_ratio": float(sem.sum()) / n_val if n_val else None,
                "same_node_supported_count": int(self_sup.sum()),
                "same_node_supported_ratio": float(self_sup.sum()) / n_val if n_val else None,
                "both_sources_count": int(both.sum()),
                "both_sources_ratio": float(both.sum()) / n_val if n_val else None,
                "semantic_only_count": int(sem_only.sum()),
                "self_only_count": int(self_only.sum()),
                "neither_count": int(neither.sum()),
                "forced_none_count": int(neither.sum()),
            }
            for scope, mask, definition in (
                ("all_validation", masks["all_validation"], scope_definitions["all_validation"]),
                (
                    "both_sources_available_validation",
                    masks["both_sources_available_validation"][target],
                    scope_definitions["both_sources_available_validation"],
                ),
            ):
                n_nodes = int(mask.sum())
                scope_counts.append(
                    {
                        **base,
                        "analysis_task": "E",
                        "scope": scope,
                        "target_modality": target,
                        "n_nodes": n_nodes,
                        "coverage_ratio": float(n_nodes) / n_val if n_val else None,
                        **counts,
                        "scope_definition": definition,
                    }
                )

    return {
        "a_per_seed": a_per_seed,
        "a_summary": a_summary,
        "a_plot": a_plot,
        "b_per_seed": b_per_seed,
        "b_summary": b_summary,
        "b_plot": b_plot,
        "b_checks": b_checks,
        "c_per_seed": c_per_seed,
        "c_summary": c_summary,
        "c_plot": c_plot,
        "d_per_seed": d_per_seed,
        "d_summary": d_summary,
        "d_plot": d_plot,
        "d_tv_per_seed": d_tv_per_seed,
        "d_tv_summary": d_tv_summary,
        "d_checks": d_checks,
        "e_per_seed": e_per_seed,
        "e_summary": e_summary,
        "e_plot": e_plot,
        "e_checks": late_checks,
        "scope_counts": scope_counts,
    }


# ---------------------------------------------------------------------------
# Independent consistency checks on written CSVs
# ---------------------------------------------------------------------------


def verify_written_csvs(data_dir: Path, cfg: DictConfig) -> dict[str, Any]:
    """Re-read written CSVs and verify summaries/plot data from per-seed rows."""
    results: dict[str, Any] = {}
    ddof = int(cfg.statistics.std_seed_ddof)

    def close(a: float | None, b: float | None, tol: float = 1.0e-10) -> bool:
        if a is None and b is None:
            return True
        if a is None or b is None:
            return False
        return abs(float(a) - float(b)) <= tol

    # A summary and plot from per-seed rows.
    a_per = _rows_to_csv_dicts(data_dir / "expert_coefficients_per_seed.csv")
    a_sum = _rows_to_csv_dicts(data_dir / "expert_coefficients_summary.csv")
    a_plot = _rows_to_csv_dicts(data_dir / "figure3a_plot_data.csv")
    a_groups: dict[tuple[Any, ...], list[dict[str, str]]] = defaultdict(list)
    for row in a_per:
        key = (
            row["dataset"], row["relation"], int(row["relation_max_order"]),
            int(row["expert_id"]), row["expert_label"], int(row["order"]),
            _bool_from_text(row["order_available"]),
        )
        a_groups[key].append(row)
    a_ok = True
    a_sum_map = {}
    for row in a_sum:
        key = (
            row["dataset"], row["relation"], int(row["relation_max_order"]),
            int(row["expert_id"]), row["expert_label"], int(row["order"]),
            _bool_from_text(row["order_available"]),
        )
        a_sum_map[key] = row
        rows = a_groups.get(key, [])
        theta_agg = aggregate_seed_values(
            {int(r["seed"]): _float_or_none(r["theta"]) for r in rows}, ddof=ddof
        )
        if not close(theta_agg["mean_seed"], _float_or_none(row["theta_mean_seed"])):
            a_ok = False
        if not close(theta_agg["std_seed"], _float_or_none(row["theta_std_seed"])):
            a_ok = False
        if int(row["n_seeds"]) != theta_agg["n_seeds"]:
            a_ok = False
        if _bool_from_text(row["order_available"]):
            alpha_agg = aggregate_seed_values(
                {int(r["seed"]): _float_or_none(r["effective_alpha"]) for r in rows}, ddof=ddof
            )
            if not close(alpha_agg["mean_seed"], _float_or_none(row["effective_alpha_mean_seed"])):
                a_ok = False
            if not close(alpha_agg["std_seed"], _float_or_none(row["effective_alpha_std_seed"])):
                a_ok = False
        else:
            if row["effective_alpha_mean_seed"].strip() != "" or row["effective_alpha_std_seed"].strip() != "":
                a_ok = False
    for row in a_plot:
        key = (
            row["dataset"], row["relation"],
            int(row["expert_id"]), row["expert_label"], int(row["order"]),
            _bool_from_text(row["available"]),
        )
        match = None
        for sum_key, sum_row in a_sum_map.items():
            if (
                sum_key[0] == key[0] and sum_key[1] == key[1] and sum_key[3] == key[2]
                and sum_key[4] == key[3] and sum_key[5] == key[4] and sum_key[6] == key[5]
            ):
                match = sum_row
                break
        if match is None:
            a_ok = False
            continue
        if not close(_float_or_none(row["effective_alpha_mean_seed"]), _float_or_none(match["effective_alpha_mean_seed"])):
            a_ok = False
        if not close(_float_or_none(row["effective_alpha_std_seed"]), _float_or_none(match["effective_alpha_std_seed"])):
            a_ok = False
        if not key[5] and (row["effective_alpha_mean_seed"].strip() != "" or row["effective_alpha_std_seed"].strip() != ""):
            a_ok = False
    results["expert_coefficients_ok"] = bool(a_ok)

    # B summary and plot from per-seed rows.
    b_per = _rows_to_csv_dicts(data_dir / "private_routing_per_seed.csv")
    b_sum = _rows_to_csv_dicts(data_dir / "private_routing_summary.csv")
    b_plot = _rows_to_csv_dicts(data_dir / "figure3b_plot_data.csv")
    b_groups: dict[tuple[Any, ...], list[dict[str, str]]] = defaultdict(list)
    for row in b_per:
        key = (
            row["dataset"], row["context"], row["modality"], row["relation"],
            row["scope"], int(row["expert_id"]), row["expert_label"],
        )
        b_groups[key].append(row)
    b_ok = True
    b_sum_map = {}
    for row in b_sum:
        key = (
            row["dataset"], row["context"], row["modality"], row["relation"],
            row["scope"], int(row["expert_id"]), row["expert_label"],
        )
        b_sum_map[key] = row
        agg = aggregate_seed_values(
            {int(r["seed"]): _float_or_none(r["mean_weight"]) for r in b_groups.get(key, [])},
            ddof=ddof,
        )
        if int(row["n_seeds"]) != agg["n_seeds"]:
            b_ok = False
        if not close(_float_or_none(row["mean_seed"]), agg["mean_seed"]):
            b_ok = False
        if not close(_float_or_none(row["std_seed"]), agg["std_seed"]):
            b_ok = False
    for row in b_plot:
        key = (
            row["dataset"], row["context"], row["modality"], row["relation"],
            row["scope"], int(row["expert_id"]), row["expert_label"],
        )
        match = b_sum_map.get(key)
        if match is None:
            b_ok = False
        else:
            if not close(_float_or_none(row["mean_weight_mean_seed"]), _float_or_none(match["mean_seed"])):
                b_ok = False
            if not close(_float_or_none(row["mean_weight_std_seed"]), _float_or_none(match["std_seed"])):
                b_ok = False
    results["private_routing_ok"] = bool(b_ok)

    # C summary and plot from per-seed rows.
    c_per = _rows_to_csv_dicts(data_dir / "weighted_filter_per_seed.csv")
    c_sum = _rows_to_csv_dicts(data_dir / "weighted_filter_summary.csv")
    c_plot = _rows_to_csv_dicts(data_dir / "figure3c_plot_data.csv")
    c_groups: dict[tuple[Any, ...], list[dict[str, str]]] = defaultdict(list)
    for row in c_per:
        key = (
            row["dataset"], row["context"], row["modality"], row["relation"],
            row["scope"], int(row["order"]), _bool_from_text(row["order_available"]),
        )
        c_groups[key].append(row)
    c_ok = True
    for row in c_sum:
        key = (
            row["dataset"], row["context"], row["modality"], row["relation"],
            row["scope"], int(row["order"]), _bool_from_text(row["order_available"]),
        )
        rows = c_groups.get(key, [])
        statistic = row["statistic"]
        agg = aggregate_seed_values(
            {int(r["seed"]): _float_or_none(r[statistic]) for r in rows}, ddof=ddof
        )
        if not close(_float_or_none(row["mean_seed"]), agg["mean_seed"]):
            c_ok = False
        if not close(_float_or_none(row["std_seed"]), agg["std_seed"]):
            c_ok = False
        if int(row["n_seeds"]) != len({int(r["seed"]) for r in rows}):
            c_ok = False
    c_per_map = {
        (r["dataset"], r["seed"], r["context"], r["scope"], r["order"]): r for r in c_per
    }
    for row in c_plot:
        match = c_per_map.get(
            (row["dataset"], row["seed"], row["context"], row["scope"], row["order"])
        )
        if match is None:
            c_ok = False
            continue
        for field in ("n_nodes",) + STATS_KEYS:
            if field == "n_nodes":
                if row[field] != match[field]:
                    c_ok = False
            else:
                if not close(_float_or_none(row[field]), _float_or_none(match[field])):
                    c_ok = False
        for field in ("order_available",):
            if _bool_from_text(row[field]) != _bool_from_text(match[field]):
                c_ok = False
    results["weighted_filter_ok"] = bool(c_ok)

    # D routing summary and plot from per-seed rows.
    d_per = _rows_to_csv_dicts(data_dir / "collaborative_routing_per_seed.csv")
    d_sum = _rows_to_csv_dicts(data_dir / "collaborative_routing_summary.csv")
    d_plot = _rows_to_csv_dicts(data_dir / "figure4a_plot_data.csv")
    d_lookup: dict[tuple[Any, ...], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in d_per:
        key = (
            row["dataset"], row["target_modality"], row["scope"],
            int(row["expert_id"]), row["expert_label"],
        )
        d_lookup[key][row["stage"]] = row
    d_ok = True
    d_sum_map = {}
    for row in d_sum:
        key = (
            row["dataset"], row["target_modality"], row["scope"],
            int(row["expert_id"]), row["expert_label"],
        )
        d_sum_map[key] = row
        # Rebuild per-seed values by reading the long-format per-seed CSV.
        priv = {
            int(r["seed"]): _float_or_none(r["mean_weight"])
            for r in d_per
            if (r["dataset"], r["target_modality"], r["scope"], int(r["expert_id"]), r["expert_label"])
            == key and r["stage"] == "private"
        }
        coll = {
            int(r["seed"]): _float_or_none(r["mean_weight"])
            for r in d_per
            if (r["dataset"], r["target_modality"], r["scope"], int(r["expert_id"]), r["expert_label"])
            == key and r["stage"] == "collaborative"
        }
        p_agg = aggregate_seed_values(priv, ddof=ddof)
        c_agg = aggregate_seed_values(coll, ddof=ddof)
        common_seeds = sorted(set(priv) & set(coll))
        delta = {s: coll[s] - priv[s] for s in common_seeds if priv.get(s) is not None and coll.get(s) is not None}
        d_agg = aggregate_seed_values(delta, ddof=ddof)
        if not close(_float_or_none(row["private_mean_weight_mean_seed"]), p_agg["mean_seed"]):
            d_ok = False
        if not close(_float_or_none(row["private_mean_weight_std_seed"]), p_agg["std_seed"]):
            d_ok = False
        if not close(_float_or_none(row["collaborative_mean_weight_mean_seed"]), c_agg["mean_seed"]):
            d_ok = False
        if not close(_float_or_none(row["collaborative_mean_weight_std_seed"]), c_agg["std_seed"]):
            d_ok = False
        if not close(_float_or_none(row["delta_mean_seed"]), d_agg["mean_seed"]):
            d_ok = False
        if not close(_float_or_none(row["delta_std_seed"]), d_agg["std_seed"]):
            d_ok = False
        if int(row["n_seeds"]) != d_agg["n_seeds"]:
            d_ok = False
    for row in d_plot:
        key = (
            row["dataset"], row["target_modality"], row["scope"],
            int(row["expert_id"]), row["expert_label"],
        )
        match = d_sum_map.get(key)
        if match is None:
            d_ok = False
            continue
        for field in (
            "private_mean_weight_mean_seed", "private_mean_weight_std_seed",
            "collaborative_mean_weight_mean_seed", "collaborative_mean_weight_std_seed",
            "delta_mean_seed", "delta_std_seed",
        ):
            if not close(_float_or_none(row[field]), _float_or_none(match[field])):
                d_ok = False
    results["collaborative_routing_ok"] = bool(d_ok)

    # D TV summary from per-seed rows.
    tv_per = _rows_to_csv_dicts(data_dir / "collaborative_tv_per_seed.csv")
    tv_sum = _rows_to_csv_dicts(data_dir / "collaborative_tv_summary.csv")
    tv_groups: dict[tuple[Any, ...], list[dict[str, str]]] = defaultdict(list)
    for row in tv_per:
        tv_groups[(row["dataset"], row["target_modality"], row["scope"])].append(row)
    tv_ok = True
    for row in tv_sum:
        key = (row["dataset"], row["target_modality"], row["scope"])
        agg = aggregate_seed_values(
            {int(r["seed"]): _float_or_none(r["mean_tv"]) for r in tv_groups.get(key, [])},
            ddof=ddof,
        )
        if int(row["n_seeds"]) != agg["n_seeds"]:
            tv_ok = False
        if not close(_float_or_none(row["mean_seed"]), agg["mean_seed"]):
            tv_ok = False
        if not close(_float_or_none(row["std_seed"]), agg["std_seed"]):
            tv_ok = False
        for r in tv_groups.get(key, []):
            mean_tv = _float_or_none(r["mean_tv"])
            if mean_tv is not None and not (-1.0e-9 <= mean_tv <= 1.0 + 1.0e-9):
                tv_ok = False
    results["collaborative_tv_ok"] = bool(tv_ok)

    # E summary and plot from per-seed rows.
    e_per = _rows_to_csv_dicts(data_dir / "late_source_per_seed.csv")
    e_sum = _rows_to_csv_dicts(data_dir / "late_source_summary.csv")
    e_plot = _rows_to_csv_dicts(data_dir / "figure4b_plot_data.csv")
    e_groups: dict[tuple[Any, ...], list[dict[str, str]]] = defaultdict(list)
    for row in e_per:
        e_groups[(row["dataset"], row["target_modality"], row["scope"], row["source"])].append(row)
    e_ok = True
    e_sum_map = {}
    for row in e_sum:
        key = (row["dataset"], row["target_modality"], row["scope"], row["source"])
        e_sum_map[key] = row
        agg = aggregate_seed_values(
            {int(r["seed"]): _float_or_none(r["mean_weight"]) for r in e_groups.get(key, [])},
            ddof=ddof,
        )
        if int(row["n_seeds"]) != agg["n_seeds"]:
            e_ok = False
        if not close(_float_or_none(row["mean_seed"]), agg["mean_seed"]):
            e_ok = False
        if not close(_float_or_none(row["std_seed"]), agg["std_seed"]):
            e_ok = False
    for row in e_plot:
        key = (row["dataset"], row["target_modality"], row["scope"], row["source"])
        match = e_sum_map.get(key)
        if match is None:
            e_ok = False
        else:
            if not close(_float_or_none(row["mean_weight_mean_seed"]), _float_or_none(match["mean_seed"])):
                e_ok = False
            if not close(_float_or_none(row["mean_weight_std_seed"]), _float_or_none(match["std_seed"])):
                e_ok = False
    results["late_source_ok"] = bool(e_ok)

    # Scope-count arithmetic checks.
    scope_rows = _rows_to_csv_dicts(data_dir / "scope_counts.csv")
    scope_ok = True
    for row in scope_rows:
        n_val = int(row["n_validation"])
        n_nodes = int(row["n_nodes"])
        ratio = _float_or_none(row["coverage_ratio"])
        if n_val:
            if ratio is None or abs(ratio - n_nodes / n_val) > 1.0e-12:
                scope_ok = False
        if row["analysis_task"] == "D":
            cn_scope = int(row["cross_nonzero_count_in_scope"])
            fb_scope = int(row["fallback_count_in_scope"])
            if cn_scope + fb_scope != n_nodes:
                scope_ok = False
            cn_all = int(row["cross_nonzero_count_over_validation"])
            fb_all = int(row["fallback_count_over_validation"])
            if cn_all + fb_all != n_val:
                scope_ok = False
        if row["analysis_task"] == "E":
            if int(row["forced_none_count"]) != int(row["neither_count"]):
                scope_ok = False
            if (
                int(row["both_sources_count"]) + int(row["semantic_only_count"])
                + int(row["self_only_count"]) + int(row["neither_count"]) != n_val
            ):
                scope_ok = False
    results["scope_counts_ok"] = bool(scope_ok)
    return results


GIT_CHECK_PATHS = (
    "experiments/mrage_figure1_empirical",
    "experiments/mrage_table4_nc4_final",
    "experiments/mrage_nc5_ablation",
    "experiments/mrage_nc5_capability_ablation",
    "experiments/mrage_sports_lp_ablation",
    "experiments/lp_context_optimization_20261031",
    "experiments/lp_recommended_20261031",
    "experiments/nc5_test_exploration_20261031",
    "experiments/nc5_tuning_20261030",
    "RESULTS_TABLES.md",
    "configs",
)


def git_unchanged_checks(base_commit: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    try:
        diff = subprocess.check_output(
            ["git", "diff", "--name-only", base_commit, "--", *GIT_CHECK_PATHS],
            cwd=PROJECT_ROOT,
            text=True,
        ).strip()
        result["existing_artifacts_unmodified"] = diff == ""
        result["changed_existing_files"] = diff.splitlines() if diff else []
    except Exception as exc:
        result["existing_artifacts_unmodified"] = None
        result["error"] = str(exc)
    return result


def load_unit_outputs(
    output_root: Path,
    dataset: str,
    seed: int,
    protocol_hash: str,
    checkpoint_sha256: str,
    node_record_sha256: str | None,
) -> dict[str, Any]:
    run_dir = output_root / "runs" / f"{dataset}_seed{seed}"
    result_path = run_dir / "result.json"
    if not result_path.is_file():
        return {}
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if result.get("protocol_hash") != protocol_hash:
        return {"_conflict": "protocol_hash_mismatch"}
    if result.get("checkpoint_sha256") not in (None, result.get("checkpoint", {}).get("checkpoint_sha256")):
        pass
    if result.get("checkpoint", {}).get("checkpoint_sha256") != checkpoint_sha256:
        return {"_conflict": "checkpoint_sha256_mismatch"}
    if result.get("node_records_sha256") != node_record_sha256:
        return {"_conflict": "node_records_sha256_mismatch"}
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args(argv)

    cfg = load_experiment_config(args.config)
    sources = load_checkpoint_sources(cfg)
    protocol_hash = experiment_protocol_hash(cfg)
    output_root = Path(args.output_root).resolve() if args.output_root else PROJECT_ROOT / str(cfg.paths.output_root)
    data_dir = Path(args.data_dir).resolve() if args.data_dir else PROJECT_ROOT / str(cfg.paths.data_dir)
    node_dir = data_dir / "node_records"
    datasets = [str(dataset) for dataset in cfg.datasets]
    seeds = [int(seed) for seed in cfg.training_seeds]

    records: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    record_validation: dict[str, Any] = {}
    for dataset in datasets:
        for seed in seeds:
            path = node_dir / f"{dataset}_seed{seed}.npz"
            if not path.is_file():
                continue
            record = load_node_record(path)
            validation = validate_node_record(record, tol=WEIGHT_TOL)
            records[(dataset, seed)] = record
            record_validation[f"{dataset}_seed{seed}"] = validation

    rows = build_all_rows(cfg, records, {}, output_root)

    # ------------------------------------------------------------------ write CSVs
    common_fields = ["dataset", "seed"]
    write_csv(
        data_dir / "expert_coefficients_per_seed.csv",
        common_fields + ["relation", "relation_max_order", "expert_id", "expert_label", "order", "theta", "effective_alpha", "order_available"],
        rows["a_per_seed"],
    )
    write_csv(
        data_dir / "expert_coefficients_summary.csv",
        ["dataset", "relation", "relation_max_order", "expert_id", "expert_label", "order", "order_available", "n_seeds", "theta_mean_seed", "theta_std_seed", "effective_alpha_mean_seed", "effective_alpha_std_seed"],
        rows["a_summary"],
    )
    write_csv(
        data_dir / "figure3a_plot_data.csv",
        ["dataset", "relation", "expert_id", "expert_label", "order", "available", "n_seeds", "effective_alpha_mean_seed", "effective_alpha_std_seed"],
        rows["a_plot"],
    )
    write_csv(
        data_dir / "private_routing_per_seed.csv",
        common_fields + ["context", "modality", "relation", "scope", "n_nodes", "expert_id", "expert_label", "mean_weight"],
        rows["b_per_seed"],
    )
    write_csv(
        data_dir / "private_routing_summary.csv",
        ["dataset", "context", "modality", "relation", "scope", "expert_id", "expert_label", "n_seeds", "n_nodes", "mean_seed", "std_seed"],
        rows["b_summary"],
    )
    write_csv(
        data_dir / "figure3b_plot_data.csv",
        ["dataset", "context", "modality", "relation", "scope", "expert_id", "expert_label", "n_seeds", "n_nodes", "mean_weight_mean_seed", "mean_weight_std_seed"],
        rows["b_plot"],
    )
    write_csv(
        data_dir / "weighted_filter_per_seed.csv",
        common_fields + ["context", "modality", "relation", "scope", "order", "order_available", "n_nodes"] + list(STATS_KEYS),
        rows["c_per_seed"],
    )
    write_csv(
        data_dir / "weighted_filter_summary.csv",
        ["dataset", "context", "modality", "relation", "scope", "order", "order_available", "n_seeds", "n_nodes", "statistic", "mean_seed", "std_seed"],
        rows["c_summary"],
    )
    write_csv(
        data_dir / "figure3c_plot_data.csv",
        common_fields + ["context", "modality", "relation", "scope", "order", "order_available", "n_nodes"] + list(STATS_KEYS),
        rows["c_plot"],
    )
    write_csv(
        data_dir / "collaborative_routing_per_seed.csv",
        common_fields + ["target_modality", "scope", "stage", "stage_context", "expert_id", "expert_label", "n_nodes", "mean_weight"],
        rows["d_per_seed"],
    )
    write_csv(
        data_dir / "collaborative_routing_summary.csv",
        ["dataset", "target_modality", "scope", "expert_id", "expert_label", "n_seeds", "n_nodes", "private_mean_weight_mean_seed", "private_mean_weight_std_seed", "collaborative_mean_weight_mean_seed", "collaborative_mean_weight_std_seed", "delta_mean_seed", "delta_std_seed"],
        rows["d_summary"],
    )
    write_csv(
        data_dir / "collaborative_tv_per_seed.csv",
        common_fields + ["target_modality", "scope", "n_nodes", "mean_tv", "std_tv_node", "min_tv", "median_tv", "max_tv"],
        rows["d_tv_per_seed"],
    )
    write_csv(
        data_dir / "collaborative_tv_summary.csv",
        ["dataset", "target_modality", "scope", "n_seeds", "n_nodes", "mean_seed", "std_seed"],
        rows["d_tv_summary"],
    )
    write_csv(
        data_dir / "figure4a_plot_data.csv",
        ["dataset", "target_modality", "scope", "expert_id", "expert_label", "n_seeds", "n_nodes", "private_mean_weight_mean_seed", "private_mean_weight_std_seed", "collaborative_mean_weight_mean_seed", "collaborative_mean_weight_std_seed", "delta_mean_seed", "delta_std_seed"],
        rows["d_plot"],
    )
    write_csv(
        data_dir / "late_source_per_seed.csv",
        common_fields + ["target_modality", "scope", "source", "n_nodes", "mean_weight"],
        rows["e_per_seed"],
    )
    write_csv(
        data_dir / "late_source_summary.csv",
        ["dataset", "target_modality", "scope", "source", "n_seeds", "n_nodes", "mean_seed", "std_seed"],
        rows["e_summary"],
    )
    write_csv(
        data_dir / "figure4b_plot_data.csv",
        ["dataset", "target_modality", "scope", "source", "n_seeds", "n_nodes", "mean_weight_mean_seed", "mean_weight_std_seed"],
        rows["e_plot"],
    )
    scope_fields = [
        "dataset", "seed", "analysis_task", "scope", "context", "target_modality",
        "n_validation", "n_nodes", "coverage_ratio",
        "cross_nonzero_count_in_scope", "cross_nonzero_ratio_in_scope", "fallback_count_in_scope",
        "cross_nonzero_count_over_validation", "cross_nonzero_ratio_over_validation",
        "fallback_count_over_validation",
        "semantic_supported_count", "semantic_supported_ratio",
        "same_node_supported_count", "same_node_supported_ratio",
        "both_sources_count", "both_sources_ratio",
        "semantic_only_count", "self_only_count", "neither_count", "forced_none_count",
        "scope_definition",
    ]
    write_csv(data_dir / "scope_counts.csv", scope_fields, rows["scope_counts"])

    # ------------------------------------------------------------------ run status
    run_status_rows: list[dict[str, Any]] = []
    unit_result_payloads: dict[tuple[str, int], dict[str, Any]] = {}
    parity_details: dict[str, Any] = {}
    complete_units = 0
    failure_log_entries: list[dict[str, Any]] = []
    failures_path = output_root / "failures.jsonl"
    if failures_path.is_file():
        for line in failures_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    failure_log_entries.append(json.loads(line))
                except Exception:
                    pass
    for dataset in datasets:
        for seed in seeds:
            node_path = node_dir / f"{dataset}_seed{seed}.npz"
            dataset_entry = sources["datasets"][dataset]
            seed_entry = dataset_entry["seeds"][str(seed)]
            record = records.get((dataset, seed))
            node_sha = sha256_file(node_path) if node_path.is_file() else None
            output_result = load_unit_outputs(
                output_root, dataset, seed, protocol_hash, seed_entry["checkpoint_sha256"], node_sha
            )
            conflict = output_result.get("_conflict") if isinstance(output_result, dict) else None
            if record is None:
                status = "missing"
            elif conflict:
                status = "conflict"
            elif output_result and output_result.get("status") == "complete":
                status = "complete"
                complete_units += 1
            else:
                status = "incomplete"
            failure_reason = ""
            if conflict:
                failure_reason = str(conflict)
            elif status != "complete":
                matching_failures = [
                    entry for entry in failure_log_entries
                    if entry.get("dataset") == dataset and int(entry.get("seed", -1)) == int(seed)
                ]
                if matching_failures:
                    failure_reason = str(matching_failures[-1].get("error", ""))
                elif status == "missing":
                    failure_reason = "node_records_or_result_missing"
                elif status == "incomplete":
                    failure_reason = "result_json_missing_or_incomplete"
            if status == "complete":
                unit_result_payloads[(dataset, seed)] = output_result
                parity = output_result.get("observer_parity", {})
                parity_details[f"{dataset}_seed{seed}"] = {
                    k: parity.get(k) for k in (
                        "max_abs_diff", "max_abs_diff_z", "max_abs_diff_aux_loss",
                        "max_abs_diff_balance_loss", "max_abs_diff_unimodal_logits_text",
                        "max_abs_diff_unimodal_logits_visual", "max_abs_diff_head_logits_val",
                        "prediction_mismatch_count_val", "state_dict_unchanged",
                        "parameters_unchanged", "passed", "tolerance",
                        "baseline_off_off_max_abs_diff_z",
                        "baseline_off_off_max_abs_diff_head_logits",
                        "baseline_off_off_prediction_mismatch_count",
                    )
                }
            output_checkpoint = (output_result or {}).get("checkpoint", {}) if isinstance(output_result, dict) else {}
            output_observer = (output_result or {}).get("observer", {}) if isinstance(output_result, dict) else {}
            validation = record_validation.get(f"{dataset}_seed{seed}", {})
            run_status_rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "split_seed": int(cfg.split_seed),
                    "status": status,
                    "failure_reason": failure_reason,
                    "n_validation": int(record["node_id"].shape[0]) if record is not None else None,
                    "node_records_file": f"node_records/{dataset}_seed{seed}.npz" if record is not None else "",
                    "node_records_sha256": node_sha or "",
                    "checkpoint_source_category": dataset_entry.get("source_category"),
                    "checkpoint": seed_entry.get("checkpoint"),
                    "checkpoint_sha256": seed_entry.get("checkpoint_sha256"),
                    "config_hash": seed_entry.get("config_hash"),
                    "resolved_config_sha256": seed_entry.get("resolved_config_sha256"),
                    "public_config_snapshot_sha256": dataset_entry.get("public_config_snapshot_sha256"),
                    "source_commit": seed_entry.get("source_commit"),
                    "best_epoch": seed_entry.get("best_epoch"),
                    "recorded_val_acc": seed_entry.get("recorded_val_acc"),
                    "recorded_val_macro_f1": seed_entry.get("recorded_val_macro_f1"),
                    "recomputed_val_acc": output_checkpoint.get("recomputed_val_acc"),
                    "recomputed_val_macro_f1": output_checkpoint.get("recomputed_val_macro_f1"),
                    "val_acc_abs_diff": output_checkpoint.get("val_acc_abs_diff"),
                    "historical_test_evaluation_count": seed_entry.get("historical_test_evaluation_count"),
                    "test_evaluation_count": 0,
                    "protocol_hash": protocol_hash,
                    "observer_schema_version": str(cfg.observer.schema_version),
                    "forward_filter_calls": output_observer.get("filter_calls"),
                    "forward_late_calls": output_observer.get("late_calls"),
                    "max_coefficient_diff_from_theta": output_observer.get("max_coefficient_diff_from_theta"),
                    "node_record_validation_passed": validation.get("passed"),
                    "observer_parity_max_abs_diff": ((output_result or {}).get("observer_parity", {}) or {}).get("max_abs_diff"),
                    "observer_parity_max_abs_diff_z": ((output_result or {}).get("observer_parity", {}) or {}).get("max_abs_diff_z"),
                    "observer_parity_baseline_off_off_max_abs_diff_z": ((output_result or {}).get("observer_parity", {}) or {}).get("baseline_off_off_max_abs_diff_z"),
                    "observer_parity_tolerance": ((output_result or {}).get("observer_parity", {}) or {}).get("tolerance"),
                    "parity_head_prediction_mismatch_count": ((output_result or {}).get("observer_parity", {}) or {}).get("prediction_mismatch_count_val"),
                    "parity_state_dict_unchanged": ((output_result or {}).get("observer_parity", {}) or {}).get("state_dict_unchanged"),
                    "parity_parameters_unchanged": ((output_result or {}).get("observer_parity", {}) or {}).get("parameters_unchanged"),
                    "duration_seconds": (output_result or {}).get("duration_seconds"),
                    "device": (output_result or {}).get("device"),
                    "inference_dtype": (output_result or {}).get("inference_dtype"),
                    "completed_at": (output_result or {}).get("completed_at"),
                    "code_tree_sha256": ((output_result or {}).get("code_version", {}) or {}).get("code_tree_sha256"),
                }
            )
    run_status_fields = list(run_status_rows[0].keys()) if run_status_rows else []
    write_csv(data_dir / "run_status.csv", run_status_fields, run_status_rows)

    # ------------------------------------------------------------------ verification
    written_checks = verify_written_csvs(data_dir, cfg)

    record_validation_summary = {
        "units_present": len(record_validation),
        "units_passed": sum(1 for value in record_validation.values() if value.get("passed")),
        "all_passed": bool(record_validation) and all(v.get("passed") for v in record_validation.values()),
        "max_route_row_sum_error": max(
            [v["checks"]["route_weights"]["max_row_sum_error"] for v in record_validation.values() if "route_weights" in v["checks"]] or [0.0]
        ),
        "max_unselected_weight_abs": max(
            [v["checks"]["route_weights"]["unselected_max_abs_weight"] for v in record_validation.values() if "route_weights" in v["checks"]] or [0.0]
        ),
        "max_late_row_sum_error": max(
            [v["checks"]["late_weights"]["max_row_sum_error"] for v in record_validation.values() if "late_weights" in v["checks"]] or [0.0]
        ),
        "max_late_semantic_unsupported_weight": max(
            [v["checks"]["late_weights"]["semantic_unsupported_max_abs_weight"] for v in record_validation.values() if "late_weights" in v["checks"]] or [0.0]
        ),
        "max_late_same_node_unsupported_weight": max(
            [v["checks"]["late_weights"]["same_node_unsupported_max_abs_weight"] for v in record_validation.values() if "late_weights" in v["checks"]] or [0.0]
        ),
        "max_late_forced_none_error": max(
            [v["checks"]["late_weights"]["forced_none_max_abs_error"] for v in record_validation.values() if "late_weights" in v["checks"]] or [0.0]
        ),
        "max_alpha_formula_diff": max(
            [v["checks"].get("alpha_max_abs_diff_vs_formula", 0.0) for v in record_validation.values()] or [0.0]
        ),
        "max_weighted_alpha_diff": max(
            [v["checks"].get("weighted_alpha_max_abs_diff", 0.0) for v in record_validation.values()] or [0.0]
        ),
    }
    alpha_ok = all(
        value["checks"].get("alpha_formula_ok", False)
        and value["checks"].get("order_available_ok", False)
        and value["checks"].get("semantic_high_orders_masked_zero", False)
        for value in record_validation.values()
    ) if record_validation else False
    weighted_ok = all(
        value["checks"].get("weighted_alpha_ok", False)
        and value["checks"].get("weighted_alpha_finite", False)
        and value["checks"].get("weighted_alpha_available_ok", False)
        for value in record_validation.values()
    ) if record_validation else False
    late_ok = all(
        value["checks"].get("late_weights", {}).get("passed", False)
        for value in record_validation.values()
    ) if record_validation else False
    route_ok = all(
        value["checks"].get("route_weights", {}).get("passed", False)
        for value in record_validation.values()
    ) if record_validation else False
    node_id_ok = all(
        value["checks"].get("node_id_unique", False) and value["checks"].get("node_id_nonnegative", False)
        for value in record_validation.values()
    ) if record_validation else False
    shapes_ok = all(
        value["checks"].get("shapes_ok", False) for value in record_validation.values()
    ) if record_validation else False
    physical_support_ok = all(
        value["checks"].get("physical_support_consistent", False)
        for value in record_validation.values()
    ) if record_validation else False
    observer_call_ok = True
    shared_bank_ok = True
    parity_ok = True
    val_acc_ok = True
    test_eval_count = 0
    for key, result in unit_result_payloads.items():
        observer_meta = result.get("observer", {})
        if observer_meta.get("filter_calls") != 6 or observer_meta.get("late_calls") != 2:
            observer_call_ok = False
        if float(observer_meta.get("max_coefficient_diff_from_theta", 1.0)) > ALPHA_TOL:
            shared_bank_ok = False
        parity = result.get("observer_parity", {})
        if not bool(parity.get("passed")):
            parity_ok = False
        if float(result.get("checkpoint", {}).get("val_acc_abs_diff", 1.0)) > 1e-6:
            val_acc_ok = False
        test_eval_count += int(result.get("test_evaluation_count", 0))
    all_complete = complete_units == len(datasets) * len(seeds) and complete_units > 0
    overall_status = "complete" if all_complete else ("partial" if complete_units > 0 else "failed")

    required_data_files = [
        "run_status.csv", "scope_counts.csv",
        "expert_coefficients_per_seed.csv", "expert_coefficients_summary.csv",
        "private_routing_per_seed.csv", "private_routing_summary.csv",
        "weighted_filter_per_seed.csv", "weighted_filter_summary.csv",
        "collaborative_routing_per_seed.csv", "collaborative_routing_summary.csv",
        "collaborative_tv_per_seed.csv", "collaborative_tv_summary.csv",
        "late_source_per_seed.csv", "late_source_summary.csv",
        "figure3a_plot_data.csv", "figure3b_plot_data.csv", "figure3c_plot_data.csv",
        "figure4a_plot_data.csv", "figure4b_plot_data.csv",
    ]
    mandatory_data_files_present = bool(
        all((data_dir / name).is_file() and (data_dir / name).stat().st_size > 0 for name in required_data_files)
        and all(
            (node_dir / f"{dataset}_seed{seed}.npz").is_file()
            for dataset in datasets
            for seed in seeds
        )
    )
    image_extensions = {".png", ".pdf", ".svg", ".jpg", ".jpeg", ".gif"}
    plot_files = [
        path.relative_to(PROJECT_ROOT / "experiments/mrage_figure34_mechanism").as_posix()
        for path in (PROJECT_ROOT / "experiments/mrage_figure34_mechanism").rglob("*")
        if path.is_file() and path.suffix.lower() in image_extensions
    ]
    no_plot_files = len(plot_files) == 0

    # Node records only contain permitted validation-node analysis fields.
    allowed_npz_keys = {
        "node_id", "context_names", "expert_ids", "theta", "effective_alpha",
        "order_available", "route_weights", "top_ids", "support", "cross_nonzero",
        "weighted_alpha", "weighted_alpha_available", "source_names",
        "late_source_weights", "late_support_sem", "late_support_self",
        "target_modalities", "private_context_names", "relation_max_order",
        "dataset", "seed",
    }
    npz_keys_ok = all(
        set(record.keys()).issubset(allowed_npz_keys) for record in records.values()
    ) if records else False
    no_labels_present = all(
        not any(key in record for key in ("labels", "label", "predictions", "features", "x"))
        for record in records.values()
    ) if records else False

    # Dataset identities from local output results.
    dataset_identities: dict[str, Any] = {}
    identity_consistent = True
    for dataset in datasets:
        identities = [
            unit_result_payloads[(dataset, seed)].get("identity")
            for seed in seeds
            if (dataset, seed) in unit_result_payloads
        ]
        identities = [item for item in identities if item]
        if identities:
            first = identities[0]
            for other in identities[1:]:
                if other != first:
                    identity_consistent = False
            dataset_identities[dataset] = first

    # Runtime log.
    run_log_path = output_root / "run_log.jsonl"
    invocations: list[dict[str, Any]] = []
    if run_log_path.is_file():
        for line in run_log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                invocations.append(json.loads(line))
    total_runtime = float(sum(float(entry.get("duration_seconds", 0.0)) for entry in invocations))
    env = environment_info()
    if invocations and not env.get("gpu_model"):
        env["gpu_model"] = invocations[-1].get("environment", {}).get("gpu_model")

    git_result = git_unchanged_checks(BASE_COMMIT)
    code_tree = compute_code_tree_sha256()
    config_sha = sha256_file(PROJECT_ROOT / "experiments/mrage_figure34_mechanism/config.yaml")
    sources_sha = sha256_file(PROJECT_ROOT / "experiments/mrage_figure34_mechanism/checkpoint_sources.json")

    # File hashes.
    data_hashes: dict[str, str] = {}
    for path in sorted(data_dir.rglob("*")):
        if path.is_file():
            data_hashes[path.relative_to(data_dir).as_posix()] = sha256_file(path)
    manifest_data_hashes_verified = bool(
        data_hashes
        and all(
            sha256_file(data_dir / relative) == digest
            for relative, digest in data_hashes.items()
        )
        and len(data_hashes) >= len(required_data_files)
    )
    artifact_hashes: dict[str, str] = {
        "config.yaml": config_sha,
        "checkpoint_sources.json": sources_sha,
    }
    for name in ("README.md", "mechanism_report.md", "validation_report.md"):
        path = PROJECT_ROOT / "experiments/mrage_figure34_mechanism" / name
        if path.is_file():
            artifact_hashes[name] = sha256_file(path)
    for path in sorted((PROJECT_ROOT / "experiments/mrage_figure34_mechanism/config_snapshots").glob("*")):
        if path.is_file():
            artifact_hashes[path.relative_to(PROJECT_ROOT / "experiments/mrage_figure34_mechanism").as_posix()] = sha256_file(path)

    acceptance = {
        "six_planned_units_complete": all_complete,
        "six_contexts_and_two_late_targets_present": bool(
            shapes_ok
            and all(
                [str(v) for v in record["context_names"].tolist()] == list(CONTEXT_NAMES)
                and [str(v) for v in record["target_modalities"].tolist()] == list(TARGET_MODALITIES)
                for record in records.values()
            )
        ) if records else False,
        "global_node_ids_unique_and_aligned": bool(node_id_ok),
        "validation_scope_counts_recomputable": bool(written_checks.get("scope_counts_ok")),
        "valid_weights_finite_nonnegative_sum_one": bool(
            route_ok and record_validation_summary["max_route_row_sum_error"] <= WEIGHT_TOL
        ),
        "top2_uses_selected_ids_unselected_zero": bool(route_ok),
        "alpha_formula_and_semantic_mask_and_shared_bank": bool(alpha_ok and shared_bank_ok),
        "weighted_alpha_signed_matches_matmul": bool(weighted_ok),
        "collaborative_pairing_and_tv_legal": bool(
            rows["d_checks"]["checked"] > 0
            and rows["d_checks"]["max_tv_out_of_range"] <= 1.0e-9
        ),
        "late_unavailable_zero_and_forced_none_one": bool(late_ok),
        "seed_mean_ddof1_recomputed": bool(
            written_checks.get("expert_coefficients_ok")
            and written_checks.get("private_routing_ok")
            and written_checks.get("weighted_filter_ok")
            and written_checks.get("collaborative_routing_ok")
            and written_checks.get("collaborative_tv_ok")
            and written_checks.get("late_source_ok")
        ),
        "plot_ready_files_recomputed": bool(
            written_checks.get("expert_coefficients_ok")
            and written_checks.get("private_routing_ok")
            and written_checks.get("weighted_filter_ok")
            and written_checks.get("collaborative_routing_ok")
            and written_checks.get("late_source_ok")
        ),
        "observer_parity_and_immutability_passed": bool(parity_ok and val_acc_ok),
        "no_training_logic_change_and_observer_calls_ok": bool(observer_call_ok),
        "test_evaluation_count_zero": bool(test_eval_count == 0),
        "existing_figure1_and_tables_unmodified": bool(git_result.get("existing_artifacts_unmodified")),
        "node_records_contain_only_allowed_fields": bool(npz_keys_ok and no_labels_present),
        "dataset_identity_consistent_across_seeds": bool(identity_consistent),
        "mandatory_data_files_present": bool(mandatory_data_files_present),
        "no_placeholder_or_plot_files": bool(no_plot_files and mandatory_data_files_present),
        "manifest_data_hash_computation_ok": bool(manifest_data_hashes_verified),
    }
    critical_keys = [k for k, v in acceptance.items() if v is False]
    acceptance_passed = len(critical_keys) == 0

    manifest = {
        "experiment": "mrage_figure34_mechanism",
        "protocol_version": str(cfg.protocol_version),
        "protocol_hash": protocol_hash,
        "protocol": protocol_dict(cfg),
        "base_branch": BASE_BRANCH,
        "base_commit": BASE_COMMIT,
        "experiment_branch": EXPERIMENT_BRANCH,
        "code_version": {
            "git_head": git_head(),
            "code_tree_sha256": code_tree["code_tree_sha256"],
            "code_tree_files": code_tree["files"],
        },
        "dataset_list": datasets,
        "training_seeds": seeds,
        "split_seed": int(cfg.split_seed),
        "checkpoint_reuse": {
            "source_category": "validation_reference_reused",
            "retrained_units": 0,
            "reused_units": complete_units,
            "policy": sources.get("policy", {}),
            "checkpoint_sources": {
                dataset: {
                    "source_category": sources["datasets"][dataset].get("source_category"),
                    "config_hash": sources["datasets"][dataset].get("config_hash"),
                    "source_commit": sources["datasets"][dataset].get("source_commit"),
                    "extracted_full_config": sources["datasets"][dataset].get("extracted_full_config"),
                    "extracted_full_config_sha256": sources["datasets"][dataset].get("extracted_full_config_sha256"),
                    "public_config_snapshot": sources["datasets"][dataset].get("public_config_snapshot"),
                    "public_config_snapshot_sha256": sources["datasets"][dataset].get("public_config_snapshot_sha256"),
                    "seeds": {
                        seed_key: {
                            key: value for key, value in seed_entry.items()
                            if key not in {"historical_final_test_metrics"}
                        }
                        for seed_key, seed_entry in sources["datasets"][dataset]["seeds"].items()
                    },
                }
                for dataset in datasets
            },
        },
        "dataset_identities": dataset_identities,
        "feature_identity": {
            dataset: identity.get("feature_fingerprint")
            for dataset, identity in dataset_identities.items()
        },
        "split_identity": {
            dataset: identity.get("split_sha256")
            for dataset, identity in dataset_identities.items()
        },
        "semantic_cache_identity": {
            dataset: {
                key: identity.get(key)
                for key in (
                    "semantic_cache_identity_fingerprint",
                    "semantic_candidate_fingerprint",
                    "semantic_v7b_fingerprint",
                    "semantic_feature_fingerprint",
                    "physical_edge_fingerprint",
                )
            }
            for dataset, identity in dataset_identities.items()
        },
        "observer": {
            "schema_version": str(cfg.observer.schema_version),
            "save_dtype": "float32",
            "validation_only": True,
            "model_hook": "opt-in plain attribute model._mechanism_observer; default None; no parameters/buffers; read-only eval-path recording",
        },
        "units": run_status_rows,
        "unit_counts": {
            "expected": len(datasets) * len(seeds),
            "complete": complete_units,
            "missing": len(datasets) * len(seeds) - complete_units,
        },
        "overall_status": overall_status,
        "test_evaluation_count": int(test_eval_count),
        "historical_checkpoint_test_evaluation_count": int(
            sum(int(sources["datasets"][d]["seeds"][str(s)].get("historical_test_evaluation_count", 0)) for d in datasets for s in seeds)
        ),
        "acceptance_checks": acceptance,
        "acceptance_passed": acceptance_passed,
        "failed_acceptance_keys": critical_keys,
        "record_validation": record_validation_summary,
        "written_csv_verification": written_checks,
        "observer_parity": parity_details,
        "runtime": {
            "total_run_seconds": total_runtime,
            "invocations": invocations,
            "commands": [entry.get("command") for entry in invocations],
        },
        "environment": env,
        "config_sha256": config_sha,
        "checkpoint_sources_sha256": sources_sha,
        "data_files_sha256": data_hashes,
        "artifact_files_sha256": artifact_hashes,
        "git_checks": git_result,
        "plot_files_present": plot_files,
        "public_data_notes": {
            "no_labels_or_predictions": True,
            "no_raw_features_or_graphs_or_cache": True,
            "no_checkpoint_parameters_except_theta": True,
            "node_records_scope": "official Validation nodes only",
            "manifest_paths": "relative paths only; no credentials or absolute server paths",
        },
        "generated_at": utc_now(),
    }
    atomic_write_json(PROJECT_ROOT / "experiments/mrage_figure34_mechanism/manifest.json", manifest)

    print(
        f"units complete={complete_units}/{len(datasets) * len(seeds)} status={overall_status} "
        f"acceptance={'PASS' if acceptance_passed else 'FAIL'}"
    )
    if critical_keys:
        print("failed checks: " + ", ".join(critical_keys))
    print(
        f"record checks: max_route_sum_err={record_validation_summary['max_route_row_sum_error']:.3e} "
        f"max_late_sum_err={record_validation_summary['max_late_row_sum_error']:.3e} "
        f"max_alpha_diff={record_validation_summary['max_alpha_formula_diff']:.3e} "
        f"max_weighted_alpha_diff={record_validation_summary['max_weighted_alpha_diff']:.3e}"
    )
    return 0 if acceptance_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
