#!/usr/bin/env python3
"""Run the independent MRAGE Figure 1 empirical motivation experiments.

Experiment A (Multi-context Filtering Study) and Experiment B (Cross-modal
Context Study) are validation-only lightweight linear-probe experiments.  The
script never trains or modifies the formal MRAGE encoder and never evaluates
Test labels.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.mrage_figure1_common import (  # noqa: E402
    A_EVAL_SCOPES,
    B_EVAL_SCOPES,
    CROSS_SETTINGS,
    CROSS_TARGETS,
    DATASETS,
    DEFAULT_EXPERIMENT_DIR,
    DEFAULT_OUTPUT_ROOT,
    OTHER_MODALITY,
    SUPPORT_NAMES,
    DatasetBundle,
    ProtocolConflictError,
    apply_filter,
    atomic_write_json,
    atomic_write_npz,
    build_cross_modal_inputs,
    build_propagation_basis,
    compute_scope_metrics,
    environment_info,
    experiment_protocol_hash,
    feature_signature,
    inspect_run_status,
    load_dataset_bundle,
    load_experiment_config,
    run_protocol_hash,
    sha256_file,
    standardize_features,
    train_linear_probe,
    validate_node_alignment,
)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def current_git_head() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        return None


def context_specs(cfg: DictConfig) -> list[dict[str, Any]]:
    return [dict(item) for item in OmegaConf.to_container(cfg.propagation.contexts, resolve=True)]


def filter_specs(cfg: DictConfig) -> list[dict[str, Any]]:
    result = []
    for item in OmegaConf.to_container(cfg.filters, resolve=True):
        result.append(
            {
                "filter_id": str(item["filter_id"]),
                "filter_name": str(item["filter_name"]),
                "coefficients": tuple(float(v) for v in item["coefficients"]),
            }
        )
    return result


def run_id_a(dataset: str, seed: int, context: str, filter_id: str) -> str:
    return f"A__{dataset}__seed{int(seed)}__{context}__{filter_id}"


def run_id_b(dataset: str, seed: int, target: str, setting: str) -> str:
    return f"B__{dataset}__seed{int(seed)}__target-{target}__{setting}"


def spec_a(
    dataset: str,
    seed: int,
    context_spec: dict[str, Any],
    filter_spec: dict[str, Any],
) -> dict[str, Any]:
    return {
        "study": "A",
        "dataset": dataset,
        "seed": int(seed),
        "context": str(context_spec["context"]),
        "modality": str(context_spec["modality"]),
        "relation": str(context_spec["relation"]),
        "operator_key": str(context_spec["operator_key"]),
        "filter_id": str(filter_spec["filter_id"]),
        "filter_name": str(filter_spec["filter_name"]),
    }


def spec_b(dataset: str, seed: int, target: str, setting: str) -> dict[str, Any]:
    source = "none" if setting == "intra" else OTHER_MODALITY[target]
    return {
        "study": "B",
        "dataset": dataset,
        "seed": int(seed),
        "target_modality": str(target),
        "source_modality": source,
        "context_source": str(setting),
    }


def base_resolved_config(
    cfg: DictConfig,
    bundle: DatasetBundle,
    device: str,
    code_version: str | None,
) -> dict[str, Any]:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    return {
        "protocol_version": resolved["protocol_version"],
        "experiment_protocol_hash": experiment_protocol_hash(cfg),
        "dataset": bundle.name,
        "dataset_identity": bundle.identity,
        "macro_f1_labels": bundle.macro_f1_labels,
        "propagation": resolved["propagation"],
        "normalization": resolved["normalization"],
        "probe": resolved["probe"],
        "evaluation": resolved["evaluation"],
        "device": str(device),
        "code_version": code_version,
        "test_evaluation_count": 0,
    }


@dataclass
class Tracker:
    output_root: Path
    cfg: DictConfig
    device: str
    code_version: str | None
    trained: int = 0
    skipped: int = 0
    failed: int = 0

    def record_failure(self, dataset: str, study: str, run_id: str, exc: BaseException) -> None:
        self.failed += 1
        entry = {
            "timestamp": utc_now(),
            "dataset": dataset,
            "study": study,
            "run_id": run_id,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        path = self.output_root / "failures.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def save_completed_run(
    run_dir: Path,
    result: dict[str, Any],
    predictions: np.ndarray,
    labels: np.ndarray,
    node_ids: np.ndarray,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_i16 = np.asarray(predictions, dtype=np.int64)
    labels_i16 = np.asarray(labels, dtype=np.int64)
    if predictions_i16.shape != labels_i16.shape:
        raise ValueError("prediction and label vectors differ in length")
    correct = predictions_i16 == labels_i16
    atomic_write_npz(
        run_dir / "predictions_val.npz",
        node_ids=np.asarray(node_ids, dtype=np.int64),
        labels=labels_i16.astype(np.int16),
        predictions=predictions_i16.astype(np.int16),
        correct=correct.astype(bool),
    )
    atomic_write_json(run_dir / "resolved_config.json", result["resolved_config"])
    # result.json is written last and acts as the completion marker.
    atomic_write_json(run_dir / "result.json", result)


def _dataset_info_path(output_root: Path, dataset: str) -> Path:
    return output_root / "dataset_info" / f"{dataset}.json"


def write_dataset_info(output_root: Path, cfg: DictConfig, bundle: DatasetBundle) -> Path:
    path = _dataset_info_path(output_root, bundle.name)
    payload = {
        "dataset": bundle.name,
        "experiment_protocol_hash": experiment_protocol_hash(cfg),
        "statistics": bundle.stats,
        "identity": bundle.identity,
        "semantic_cache": bundle.semantic_cache_info,
        "generated_at": utc_now(),
    }
    atomic_write_json(path, payload)
    return path


# ---------------------------------------------------------------------------
# Experiment A
# ---------------------------------------------------------------------------


def _process_a_logic_run(
    *,
    bundle: DatasetBundle,
    cfg: DictConfig,
    tracker: Tracker,
    device: torch.device,
    seed: int,
    context_spec: dict[str, Any],
    filter_spec: dict[str, Any],
    features_std: torch.Tensor,
    feature_sig: str,
    code_version: str | None,
) -> None:
    dataset = bundle.name
    run_id = run_id_a(dataset, seed, context_spec["context"], filter_spec["filter_id"])
    run_dir = tracker.output_root / "runs" / run_id
    spec = spec_a(dataset, seed, context_spec, filter_spec)
    protocol_hash = run_protocol_hash(cfg, bundle.identity, spec)
    status = inspect_run_status(run_dir, protocol_hash)
    if status == "complete":
        tracker.skipped += 1
        return
    probe_cfg = cfg.probe
    try:
        probe = train_linear_probe(
            features_std,
            bundle.data.y.long(),
            bundle.train_idx,
            bundle.val_idx,
            int(bundle.data.num_classes),
            seed=int(seed),
            epochs=int(probe_cfg.epochs),
            lr=float(probe_cfg.lr),
            weight_decay=float(probe_cfg.weight_decay),
            device=device,
        )
        predictions = probe["val_predictions"]
        labels_val = bundle.labels_val.cpu()
        support_val = bundle.operators[context_spec["operator_key"]].support[bundle.val_idx].cpu()
        metrics: dict[str, Any] = {}
        for scope in A_EVAL_SCOPES:
            mask = bundle.eval_masks[scope].cpu()
            scope_metrics = compute_scope_metrics(
                predictions, labels_val, mask, bundle.macro_f1_labels
            )
            if scope_metrics["n_eval"] > 0:
                scope_metrics["support_coverage"] = float(
                    support_val[mask].float().mean().item()
                )
            else:
                scope_metrics["support_coverage"] = None
            metrics[scope] = scope_metrics
        resolved = base_resolved_config(cfg, bundle, str(device), code_version)
        resolved.update(
            {
                "study": "A",
                "run_id": run_id,
                "run_spec": spec,
                "filter": {
                    "filter_id": filter_spec["filter_id"],
                    "filter_name": filter_spec["filter_name"],
                    "coefficients": list(filter_spec["coefficients"]),
                },
                "protocol_hash": protocol_hash,
                "train_seed": int(seed),
                "split_seed": int(cfg.split_seed),
                "n_train": int(bundle.train_idx.numel()),
                "n_validation": int(bundle.val_idx.numel()),
                "macro_f1_labels": bundle.macro_f1_labels,
            }
        )
        result = {
            "run_id": run_id,
            "study": "A",
            "dataset": dataset,
            "seed": int(seed),
            "modality": spec["modality"],
            "relation": spec["relation"],
            "context": spec["context"],
            "filter_id": spec["filter_id"],
            "filter_name": spec["filter_name"],
            "protocol_hash": protocol_hash,
            "status": "complete",
            "trainable_parameters": int(probe["trainable_parameters"]),
            "training_seconds": float(probe["training_seconds"]),
            "train_final_loss": float(probe["train_final_loss"]),
            "train_final_accuracy": float(probe["train_final_accuracy"]),
            "metrics": metrics,
            "n_train": int(bundle.train_idx.numel()),
            "n_validation": int(bundle.val_idx.numel()),
            "feature_stats_hash": feature_sig,
            "val_predictions_file": "predictions_val.npz",
            "reused_from": None,
            "resolved_config": resolved,
            "completed_at": utc_now(),
        }
        save_completed_run(
            run_dir,
            result,
            predictions.numpy(),
            labels_val.numpy(),
            bundle.val_idx.numpy(),
        )
        tracker.trained += 1
    except ProtocolConflictError:
        raise
    except Exception as exc:
        tracker.record_failure(dataset, "A", run_id, exc)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def process_study_a(
    bundle: DatasetBundle,
    cfg: DictConfig,
    tracker: Tracker,
    device: torch.device,
    seeds: list[int],
    code_version: str | None,
) -> None:
    contexts = context_specs(cfg)
    filters = filter_specs(cfg)
    max_order = int(cfg.propagation.max_order)
    chunk_size = int(cfg.propagation.chunk_size)
    layer_norm_eps = float(cfg.normalization.layer_norm_eps)
    std_eps = float(cfg.normalization.standardization_eps)

    for context_spec in contexts:
        # If every logical run for this context is already complete, skip basis work.
        all_complete = True
        for filter_spec in filters:
            for seed in seeds:
                spec = spec_a(bundle.name, seed, context_spec, filter_spec)
                protocol_hash = run_protocol_hash(cfg, bundle.identity, spec)
                run_dir = tracker.output_root / "runs" / run_id_a(
                    bundle.name, seed, context_spec["context"], filter_spec["filter_id"]
                )
                if inspect_run_status(run_dir, protocol_hash) != "complete":
                    all_complete = False
        if all_complete:
            tracker.skipped += len(filters) * len(seeds)
            continue

        modality = context_spec["modality"]
        raw_features = bundle.data.x_t if modality == "text" else bundle.data.x_i
        operator = bundle.operators[context_spec["operator_key"]]
        basis = build_propagation_basis(
            raw_features,
            operator,
            max_order=max_order,
            layer_norm_eps=layer_norm_eps,
            chunk_size=chunk_size,
            device=device,
        )
        for filter_spec in filters:
            pending_seeds = []
            for seed in seeds:
                spec = spec_a(bundle.name, seed, context_spec, filter_spec)
                protocol_hash = run_protocol_hash(cfg, bundle.identity, spec)
                run_dir = tracker.output_root / "runs" / run_id_a(
                    bundle.name, seed, context_spec["context"], filter_spec["filter_id"]
                )
                if inspect_run_status(run_dir, protocol_hash) == "complete":
                    tracker.skipped += 1
                else:
                    pending_seeds.append(seed)
            if not pending_seeds:
                continue
            filter_features = apply_filter(basis, filter_spec["coefficients"])
            features_std, stats = standardize_features(
                filter_features,
                bundle.train_idx.to(device),
                eps=std_eps,
                return_stats=True,
            )
            del filter_features
            signature = feature_signature(features_std, bundle.train_idx.to(device), stats)
            for seed in pending_seeds:
                _process_a_logic_run(
                    bundle=bundle,
                    cfg=cfg,
                    tracker=tracker,
                    device=device,
                    seed=seed,
                    context_spec=context_spec,
                    filter_spec=filter_spec,
                    features_std=features_std,
                    feature_sig=signature,
                    code_version=code_version,
                )
            del features_std
        del basis
        if device.type == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Experiment B
# ---------------------------------------------------------------------------


def _process_b_logic_run(
    *,
    bundle: DatasetBundle,
    cfg: DictConfig,
    tracker: Tracker,
    device: torch.device,
    seed: int,
    target: str,
    setting: str,
    features_std: torch.Tensor,
    feature_sig: str,
    code_version: str | None,
) -> None:
    dataset = bundle.name
    run_id = run_id_b(dataset, seed, target, setting)
    run_dir = tracker.output_root / "runs" / run_id
    spec = spec_b(dataset, seed, target, setting)
    protocol_hash = run_protocol_hash(cfg, bundle.identity, spec)
    status = inspect_run_status(run_dir, protocol_hash)
    if status == "complete":
        tracker.skipped += 1
        return
    probe_cfg = cfg.probe
    try:
        probe = train_linear_probe(
            features_std,
            bundle.data.y.long(),
            bundle.train_idx,
            bundle.val_idx,
            int(bundle.data.num_classes),
            seed=int(seed),
            epochs=int(probe_cfg.epochs),
            lr=float(probe_cfg.lr),
            weight_decay=float(probe_cfg.weight_decay),
            device=device,
        )
        predictions = probe["val_predictions"]
        labels_val = bundle.labels_val.cpu()
        metrics: dict[str, Any] = {}
        for scope in B_EVAL_SCOPES:
            mask = bundle.eval_masks[scope].cpu()
            metrics[scope] = compute_scope_metrics(
                predictions, labels_val, mask, bundle.macro_f1_labels
            )
        resolved = base_resolved_config(cfg, bundle, str(device), code_version)
        resolved.update(
            {
                "study": "B",
                "run_id": run_id,
                "run_spec": spec,
                "source_modality": spec["source_modality"],
                "context_source": setting,
                "protocol_hash": protocol_hash,
                "train_seed": int(seed),
                "split_seed": int(cfg.split_seed),
                "n_train": int(bundle.train_idx.numel()),
                "n_validation": int(bundle.val_idx.numel()),
                "input_dim": int(features_std.size(1)),
                "macro_f1_labels": bundle.macro_f1_labels,
            }
        )
        result = {
            "run_id": run_id,
            "study": "B",
            "dataset": dataset,
            "seed": int(seed),
            "target_modality": target,
            "source_modality": spec["source_modality"],
            "context_source": setting,
            "protocol_hash": protocol_hash,
            "status": "complete",
            "trainable_parameters": int(probe["trainable_parameters"]),
            "training_seconds": float(probe["training_seconds"]),
            "train_final_loss": float(probe["train_final_loss"]),
            "train_final_accuracy": float(probe["train_final_accuracy"]),
            "metrics": metrics,
            "n_train": int(bundle.train_idx.numel()),
            "n_validation": int(bundle.val_idx.numel()),
            "input_dim": int(features_std.size(1)),
            "feature_stats_hash": feature_sig,
            "val_predictions_file": "predictions_val.npz",
            "reused_from": None,
            "resolved_config": resolved,
            "completed_at": utc_now(),
        }
        save_completed_run(
            run_dir,
            result,
            predictions.numpy(),
            labels_val.numpy(),
            bundle.val_idx.numpy(),
        )
        tracker.trained += 1
    except ProtocolConflictError:
        raise
    except Exception as exc:
        tracker.record_failure(dataset, "B", run_id, exc)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def process_study_b(
    bundle: DatasetBundle,
    cfg: DictConfig,
    tracker: Tracker,
    device: torch.device,
    seeds: list[int],
    code_version: str | None,
) -> None:
    max_order = 1  # Experiment B uses physical smooth response only (0..1 hop).
    chunk_size = int(cfg.propagation.chunk_size)
    layer_norm_eps = float(cfg.normalization.layer_norm_eps)
    std_eps = float(cfg.normalization.standardization_eps)
    settings = [str(value) for value in OmegaConf.to_container(cfg.cross_modal.settings, resolve=True)]
    targets = [str(value) for value in OmegaConf.to_container(cfg.cross_modal.targets, resolve=True)]
    if tuple(settings) != CROSS_SETTINGS or tuple(targets) != CROSS_TARGETS:
        raise ValueError("config cross_modal targets/settings differ from canonical definitions")

    all_complete = True
    for target in targets:
        for setting in settings:
            for seed in seeds:
                spec = spec_b(bundle.name, seed, target, setting)
                protocol_hash = run_protocol_hash(cfg, bundle.identity, spec)
                run_dir = tracker.output_root / "runs" / run_id_b(bundle.name, seed, target, setting)
                if inspect_run_status(run_dir, protocol_hash) != "complete":
                    all_complete = False
    if all_complete:
        tracker.skipped += len(targets) * len(settings) * len(seeds)
        return

    physical = bundle.operators["physical"]
    physical_basis = {
        "text": build_propagation_basis(
            bundle.data.x_t,
            physical,
            max_order=max_order,
            layer_norm_eps=layer_norm_eps,
            chunk_size=chunk_size,
            device=device,
        ),
        "visual": build_propagation_basis(
            bundle.data.x_i,
            physical,
            max_order=max_order,
            layer_norm_eps=layer_norm_eps,
            chunk_size=chunk_size,
            device=device,
        ),
    }
    for target in targets:
        other = OTHER_MODALITY[target]
        target_b0, target_b1 = physical_basis[target]
        z_target = 0.5 * (target_b0 + target_b1)
        other_b0, other_b1 = physical_basis[other]
        for setting in settings:
            pending_seeds = []
            for seed in seeds:
                spec = spec_b(bundle.name, seed, target, setting)
                protocol_hash = run_protocol_hash(cfg, bundle.identity, spec)
                run_dir = tracker.output_root / "runs" / run_id_b(bundle.name, seed, target, setting)
                if inspect_run_status(run_dir, protocol_hash) == "complete":
                    tracker.skipped += 1
                else:
                    pending_seeds.append(seed)
            if not pending_seeds:
                continue
            features_std, info = build_cross_modal_inputs(
                z_target,
                other_b0,
                other_b1,
                setting,
                bundle.train_idx.to(device),
                eps=std_eps,
            )
            target_stats = info["target_stats"]
            aux_stats = info["aux_stats"]
            if aux_stats is None:
                aux_mean = torch.zeros(
                    other_b0.size(1), dtype=torch.float32, device=features_std.device
                )
                aux_denom = torch.ones(
                    other_b0.size(1), dtype=torch.float32, device=features_std.device
                )
            else:
                aux_mean = aux_stats["mean"]
                aux_denom = aux_stats["denom"]
            combined_stats = {
                "mean": torch.cat((target_stats["mean"], aux_mean), dim=0),
                "denom": torch.cat((target_stats["denom"], aux_denom), dim=0),
            }
            signature = feature_signature(
                features_std, bundle.train_idx.to(device), combined_stats
            )
            for seed in pending_seeds:
                _process_b_logic_run(
                    bundle=bundle,
                    cfg=cfg,
                    tracker=tracker,
                    device=device,
                    seed=seed,
                    target=target,
                    setting=setting,
                    features_std=features_std,
                    feature_sig=signature,
                    code_version=code_version,
                )
            del features_std
    del physical_basis
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Dataset/seed prediction assembly
# ---------------------------------------------------------------------------


def assemble_a_predictions(
    bundle: DatasetBundle,
    cfg: DictConfig,
    tracker: Tracker,
    seed: int,
    data_dir: Path,
) -> Path | None:
    contexts = context_specs(cfg)
    filters = filter_specs(cfg)
    expected_ids = bundle.val_idx.numpy()
    expected_labels = bundle.labels_val.numpy()
    predictions = []
    correct = []
    for context_spec in contexts:
        for filter_spec in filters:
            spec = spec_a(bundle.name, seed, context_spec, filter_spec)
            protocol_hash = run_protocol_hash(cfg, bundle.identity, spec)
            run_id = run_id_a(bundle.name, seed, context_spec["context"], filter_spec["filter_id"])
            run_dir = tracker.output_root / "runs" / run_id
            if inspect_run_status(run_dir, protocol_hash) != "complete":
                return None
            with np.load(run_dir / "predictions_val.npz", allow_pickle=False) as payload:
                validate_node_alignment(
                    payload["node_ids"],
                    payload["labels"],
                    expected_node_ids=expected_ids,
                    num_nodes=int(bundle.data.num_nodes),
                    num_classes=int(bundle.data.num_classes),
                )
                if not np.array_equal(np.asarray(payload["labels"]), expected_labels):
                    raise ValueError(f"{run_id}: validation labels differ from dataset split")
                pred = np.asarray(payload["predictions"], dtype=np.int64)
                corr = np.asarray(payload["correct"], dtype=bool)
                if not np.array_equal(corr, pred == expected_labels):
                    raise ValueError(f"{run_id}: correctness mask is inconsistent with predictions")
                predictions.append(pred)
                correct.append(corr)
    n_contexts, n_filters = len(contexts), len(filters)
    predictions_array = np.stack(predictions, axis=0).reshape(
        n_contexts, n_filters, expected_ids.shape[0]
    )
    correct_array = np.stack(correct, axis=0).reshape(
        n_contexts, n_filters, expected_ids.shape[0]
    )
    support_masks = np.stack(
        [bundle.operators[name].support[bundle.val_idx].numpy().astype(bool) for name in SUPPORT_NAMES],
        axis=0,
    )
    evaluation_masks = np.stack(
        [bundle.eval_masks[scope].numpy().astype(bool) for scope in A_EVAL_SCOPES], axis=0
    )
    path = data_dir / "predictions" / "filter_probe" / f"{bundle.name}_seed{int(seed)}.npz"
    atomic_write_npz(
        path,
        node_ids=expected_ids.astype(np.int64),
        labels=expected_labels.astype(np.int16),
        predictions=predictions_array.astype(np.int16),
        correct_masks=correct_array.astype(bool),
        contexts=np.asarray([item["context"] for item in contexts]),
        filter_ids=np.asarray([item["filter_id"] for item in filters]),
        filter_names=np.asarray([item["filter_name"] for item in filters]),
        support_masks=support_masks,
        support_names=np.asarray(SUPPORT_NAMES),
        evaluation_masks=evaluation_masks,
        evaluation_scope_names=np.asarray(A_EVAL_SCOPES),
        dataset=np.asarray(bundle.name),
        seed=np.asarray(int(seed), dtype=np.int64),
    )
    return path


def assemble_b_predictions(
    bundle: DatasetBundle,
    cfg: DictConfig,
    tracker: Tracker,
    seed: int,
    data_dir: Path,
) -> Path | None:
    targets = [str(value) for value in OmegaConf.to_container(cfg.cross_modal.targets, resolve=True)]
    settings = [str(value) for value in OmegaConf.to_container(cfg.cross_modal.settings, resolve=True)]
    expected_ids = bundle.val_idx.numpy()
    expected_labels = bundle.labels_val.numpy()
    predictions = []
    correct = []
    for target in targets:
        for setting in settings:
            spec = spec_b(bundle.name, seed, target, setting)
            protocol_hash = run_protocol_hash(cfg, bundle.identity, spec)
            run_id = run_id_b(bundle.name, seed, target, setting)
            run_dir = tracker.output_root / "runs" / run_id
            if inspect_run_status(run_dir, protocol_hash) != "complete":
                return None
            with np.load(run_dir / "predictions_val.npz", allow_pickle=False) as payload:
                validate_node_alignment(
                    payload["node_ids"],
                    payload["labels"],
                    expected_node_ids=expected_ids,
                    num_nodes=int(bundle.data.num_nodes),
                    num_classes=int(bundle.data.num_classes),
                )
                if not np.array_equal(np.asarray(payload["labels"]), expected_labels):
                    raise ValueError(f"{run_id}: validation labels differ from dataset split")
                pred = np.asarray(payload["predictions"], dtype=np.int64)
                corr = np.asarray(payload["correct"], dtype=bool)
                if not np.array_equal(corr, pred == expected_labels):
                    raise ValueError(f"{run_id}: correctness mask is inconsistent with predictions")
                predictions.append(pred)
                correct.append(corr)
    n_targets, n_settings = len(targets), len(settings)
    predictions_array = np.stack(predictions, axis=0).reshape(
        n_targets, n_settings, expected_ids.shape[0]
    )
    correct_array = np.stack(correct, axis=0).reshape(
        n_targets, n_settings, expected_ids.shape[0]
    )
    support_masks = np.stack(
        [bundle.operators[name].support[bundle.val_idx].numpy().astype(bool) for name in SUPPORT_NAMES],
        axis=0,
    )
    evaluation_masks = np.stack(
        [bundle.eval_masks[scope].numpy().astype(bool) for scope in B_EVAL_SCOPES], axis=0
    )
    source_modalities = np.asarray(
        [
            ["none" if setting == "intra" else OTHER_MODALITY[target] for setting in settings]
            for target in targets
        ]
    )
    path = data_dir / "predictions" / "cross_modal_probe" / f"{bundle.name}_seed{int(seed)}.npz"
    atomic_write_npz(
        path,
        node_ids=expected_ids.astype(np.int64),
        labels=expected_labels.astype(np.int16),
        predictions=predictions_array.astype(np.int16),
        correct_masks=correct_array.astype(bool),
        target_modalities=np.asarray(targets),
        context_sources=np.asarray(settings),
        source_modalities=source_modalities,
        support_masks=support_masks,
        support_names=np.asarray(SUPPORT_NAMES),
        evaluation_masks=evaluation_masks,
        evaluation_scope_names=np.asarray(B_EVAL_SCOPES),
        dataset=np.asarray(bundle.name),
        seed=np.asarray(int(seed), dtype=np.int64),
    )
    return path


# ---------------------------------------------------------------------------
# Dry run, logging, CLI
# ---------------------------------------------------------------------------


def append_run_log(output_root: Path, entry: dict[str, Any]) -> None:
    path = output_root / "run_log.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


def plan_counts(cfg: DictConfig, datasets: list[str], seeds: list[int], study: str) -> dict[str, int]:
    n_a = len(datasets) * len(seeds) * len(context_specs(cfg)) * len(filter_specs(cfg))
    n_b = (
        len(datasets)
        * len(seeds)
        * len(OmegaConf.to_container(cfg.cross_modal.targets, resolve=True))
        * len(OmegaConf.to_container(cfg.cross_modal.settings, resolve=True))
    )
    if study == "A":
        n_b = 0
    elif study == "B":
        n_a = 0
    return {"A": n_a, "B": n_b, "total": n_a + n_b}


def run_dry(
    cfg: DictConfig,
    datasets: list[str],
    seeds: list[int],
    study: str,
    device_str: str,
    output_root: Path,
    data_dir: Path,
) -> int:
    print("DRY RUN: no probe training will be started.")
    print(f"protocol_version={cfg.protocol_version} protocol_hash={experiment_protocol_hash(cfg)}")
    print(f"datasets={datasets} seeds={seeds} study={study} device={device_str}")
    print(f"output_root={output_root}")
    print(f"data_dir={data_dir}")
    planned = plan_counts(cfg, datasets, seeds, study)
    print(f"planned_logical_runs={planned}")
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        print("ERROR: CUDA device requested but CUDA is unavailable")
        return 2
    device = torch.device(device_str)
    contexts = context_specs(cfg)
    filters = filter_specs(cfg)
    targets = [str(v) for v in OmegaConf.to_container(cfg.cross_modal.targets, resolve=True)]
    settings = [str(v) for v in OmegaConf.to_container(cfg.cross_modal.settings, resolve=True)]
    for dataset in datasets:
        bundle = load_dataset_bundle(dataset, cfg)
        print(
            f"[{dataset}] nodes={bundle.stats['num_nodes']} "
            f"train={bundle.stats['n_train']} val={bundle.stats['n_validation']} "
            f"physical_supported_val={bundle.stats['n_physical_supported_validation']} "
            f"common_supported_val={bundle.stats['n_common_supported_validation']} "
            f"macro_f1_labels={bundle.macro_f1_labels}"
        )
        print(
            f"[{dataset}] semantic_cache_hit={bundle.semantic_cache_info['cache_hit']} "
            f"identity={bundle.semantic_cache_info['identity_fingerprint']}"
        )
        status_counts = {"complete": 0, "incomplete": 0, "missing": 0}
        if study in ("A", "all"):
            for seed in seeds:
                for context_spec in contexts:
                    for filter_spec in filters:
                        spec = spec_a(dataset, seed, context_spec, filter_spec)
                        protocol_hash = run_protocol_hash(cfg, bundle.identity, spec)
                        run_dir = output_root / "runs" / run_id_a(
                            dataset, seed, context_spec["context"], filter_spec["filter_id"]
                        )
                        status = inspect_run_status(run_dir, protocol_hash)
                        status_counts[status] += 1
        if study in ("B", "all"):
            for seed in seeds:
                for target in targets:
                    for setting in settings:
                        spec = spec_b(dataset, seed, target, setting)
                        protocol_hash = run_protocol_hash(cfg, bundle.identity, spec)
                        run_dir = output_root / "runs" / run_id_b(
                            dataset, seed, target, setting
                        )
                        status = inspect_run_status(run_dir, protocol_hash)
                        status_counts[status] += 1
        print(f"[{dataset}] existing_run_status={status_counts}")
    print("DRY RUN OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--study", choices=["A", "B", "all"], default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    started = time.perf_counter()
    cfg = load_experiment_config(args.config)
    datasets = list(args.datasets) if args.datasets else list(cfg.datasets)
    seeds = [int(value) for value in (args.seeds if args.seeds else cfg.training_seeds)]
    allowed_datasets = set(DATASETS)
    for dataset in datasets:
        if dataset not in allowed_datasets:
            parser.error(f"unknown dataset {dataset!r}; expected one of {sorted(allowed_datasets)}")
    allowed_seeds = set(int(value) for value in cfg.training_seeds)
    for seed in seeds:
        if seed not in allowed_seeds:
            parser.error(f"seed {seed} is not in config training_seeds={sorted(allowed_seeds)}")
    output_root = Path(args.output_root).expanduser().resolve() if args.output_root else DEFAULT_OUTPUT_ROOT
    data_dir = Path(args.data_dir).expanduser().resolve() if args.data_dir else DEFAULT_EXPERIMENT_DIR / "data"

    if args.dry_run:
        code = run_dry(cfg, datasets, seeds, args.study, args.device, output_root, data_dir)
        return code

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("ERROR: CUDA device requested but CUDA is unavailable", file=sys.stderr)
        return 2
    device = torch.device(args.device)
    code_version = current_git_head()
    tracker = Tracker(
        output_root=output_root,
        cfg=cfg,
        device=str(device),
        code_version=code_version,
    )

    for dataset in datasets:
        try:
            bundle = load_dataset_bundle(dataset, cfg)
        except Exception as exc:
            tracker.record_failure(dataset, args.study, "load_bundle", exc)
            print(f"[ERROR] loading {dataset}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        write_dataset_info(output_root, cfg, bundle)
        print(
            f"[{dataset}] loaded: n_train={bundle.train_idx.numel()} "
            f"n_val={bundle.val_idx.numel()} "
            f"common_supported={int(bundle.eval_masks['common_supported_validation'].sum())}",
            flush=True,
        )
        if args.study in ("A", "all"):
            try:
                process_study_a(bundle, cfg, tracker, device, seeds, code_version)
            except Exception as exc:
                tracker.record_failure(dataset, "A", "process_study_a", exc)
                print(f"[ERROR] {dataset} study A: {type(exc).__name__}: {exc}", file=sys.stderr)
            for seed in seeds:
                try:
                    path = assemble_a_predictions(bundle, cfg, tracker, seed, data_dir)
                    if path is not None:
                        print(f"[{dataset}] assembled {path.name}", flush=True)
                except Exception as exc:
                    tracker.record_failure(dataset, "A", f"assemble_seed{seed}", exc)
                    print(
                        f"[ERROR] assemble A {dataset} seed{seed}: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
        if args.study in ("B", "all"):
            try:
                process_study_b(bundle, cfg, tracker, device, seeds, code_version)
            except Exception as exc:
                tracker.record_failure(dataset, "B", "process_study_b", exc)
                print(f"[ERROR] {dataset} study B: {type(exc).__name__}: {exc}", file=sys.stderr)
            for seed in seeds:
                try:
                    path = assemble_b_predictions(bundle, cfg, tracker, seed, data_dir)
                    if path is not None:
                        print(f"[{dataset}] assembled {path.name}", flush=True)
                except Exception as exc:
                    tracker.record_failure(dataset, "B", f"assemble_seed{seed}", exc)
                    print(
                        f"[ERROR] assemble B {dataset} seed{seed}: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
        print(
            f"[{dataset}] finished (trained={tracker.trained}, skipped={tracker.skipped}, "
            f"failed={tracker.failed})",
            flush=True,
        )

    duration = time.perf_counter() - started
    entry = {
        "timestamp": utc_now(),
        "command": " ".join(sys.argv),
        "datasets": datasets,
        "seeds": seeds,
        "study": args.study,
        "device": str(device),
        "dry_run": False,
        "code_version": code_version,
        "protocol_hash": experiment_protocol_hash(cfg),
        "trained_this_invocation": tracker.trained,
        "skipped_this_invocation": tracker.skipped,
        "failed_this_invocation": tracker.failed,
        "duration_seconds": float(duration),
        "environment": environment_info(),
    }
    append_run_log(output_root, entry)
    print(
        f"done: trained={tracker.trained} skipped={tracker.skipped} "
        f"failed={tracker.failed} duration={duration:.1f}s",
        flush=True,
    )
    return 1 if tracker.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
