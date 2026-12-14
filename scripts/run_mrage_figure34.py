#!/usr/bin/env python3
"""Collect real-forward mechanism quantities for MRAGE Figure 3 / Figure 4.

The script reuses frozen Full MRAGE checkpoints and performs validation-only
eval-mode inference with an opt-in read-only observer.  It never trains models,
never evaluates Test, and never modifies checkpoints or the semantic cache.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.mrage_figure34_common import (  # noqa: E402
    CONTEXT_NAMES,
    MechanismObserver,
    ProtocolConflictError,
    aggregate_seed_values,
    atomic_write_json,
    atomic_write_npz,
    compute_code_tree_sha256,
    environment_info,
    evaluate_validation_accuracy,
    experiment_protocol_hash,
    inspect_unit_status,
    load_analysis_bundle,
    load_checkpoint_sources,
    load_experiment_config,
    parameter_hash,
    resolve_checkpoint_unit,
    sha256_file,
    state_dict_hash,
    utc_now,
    validate_node_record,
)


def git_head() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        return None


def _max_abs_diff(first: torch.Tensor, second: torch.Tensor) -> float:
    if first.shape != second.shape:
        raise RuntimeError(f"parity tensor shape mismatch: {tuple(first.shape)} vs {tuple(second.shape)}")
    difference = (first.detach().float() - second.detach().float()).abs()
    if difference.numel() == 0:
        return 0.0
    return float(difference.max().item())


def collect_unit(
    cfg,
    sources: dict[str, Any],
    dataset: str,
    seed: int,
    device: torch.device,
    data_dir: Path,
    output_root: Path,
    protocol_hash: str,
    code_version: dict[str, Any],
    command: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    entry = resolve_checkpoint_unit(cfg, sources, dataset, seed)
    if not entry.get("config_matches_snapshot", True):
        raise RuntimeError(f"resolved config differs from public snapshot for {dataset}/seed{seed}")
    node_rel = f"node_records/{dataset}_seed{seed}.npz"
    node_path = data_dir / node_rel
    run_dir = output_root / "runs" / f"{dataset}_seed{seed}"

    bundle = load_analysis_bundle(cfg, sources, dataset, seed, device)
    model = bundle.model
    data = bundle.data
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    val_idx = data.val_idx.to(device)

    state_hash_before = state_dict_hash(model)
    param_hash_before = parameter_hash(model)
    parameter_count_before = int(sum(p.numel() for p in model.parameters()))
    model.eval()

    # 1) Observer-off normal evaluation forward.
    model._mechanism_observer = None
    with torch.no_grad():
        z_off, _, _, aux_off, info_off = model(x, edge_index)
    val_metrics_off = evaluate_validation_accuracy(bundle, z_off)
    recorded_val_acc = float(entry["recorded_val_acc"])
    val_acc_abs_diff = abs(float(val_metrics_off["val_acc"]) - recorded_val_acc)
    if val_acc_abs_diff > 1.0e-6:
        raise RuntimeError(
            f"recomputed Validation Accuracy {val_metrics_off['val_acc']} differs from "
            f"recorded {recorded_val_acc} for {dataset}/seed{seed}"
        )
    z_off_cpu = z_off.detach().cpu()
    aux_off_cpu = aux_off.detach().cpu()
    info_off_cpu = {
        "balance_loss": info_off["balance_loss"].detach().cpu(),
        "aux_loss": info_off["aux_loss"].detach().cpu(),
        "unimodal_logits": {
            modality: info_off["unimodal_logits"][modality].detach().cpu()
            for modality in ("text", "visual")
        },
    }
    with torch.no_grad():
        head_logits_off = bundle.head(z_off.index_select(0, val_idx).float()).detach().cpu()
        head_predictions_off = head_logits_off.argmax(dim=-1)

    # 1b) Baseline off/off repeat to quantify inherent FP32 CUDA kernel
    # non-determinism (e.g. index_add_) independently of the observer.
    with torch.no_grad():
        z_off2, _, _, aux_off2, info_off2 = model(x, edge_index)
        head_logits_off2 = bundle.head(
            z_off2.index_select(0, val_idx).float()
        ).detach().cpu()
        head_predictions_off2 = head_logits_off2.argmax(dim=-1)
    baseline_off_off = {
        "max_abs_diff_z": _max_abs_diff(z_off2.detach().cpu(), z_off_cpu),
        "max_abs_diff_aux_loss": _max_abs_diff(aux_off2.detach().cpu(), aux_off_cpu),
        "max_abs_diff_unimodal_logits_text": _max_abs_diff(
            info_off2["unimodal_logits"]["text"].detach().cpu(),
            info_off_cpu["unimodal_logits"]["text"],
        ),
        "max_abs_diff_unimodal_logits_visual": _max_abs_diff(
            info_off2["unimodal_logits"]["visual"].detach().cpu(),
            info_off_cpu["unimodal_logits"]["visual"],
        ),
        "max_abs_diff_head_logits_val": _max_abs_diff(head_logits_off2, head_logits_off),
        "prediction_mismatch_count_val": int(
            (head_predictions_off2 != head_predictions_off).sum().item()
        ),
    }
    del z_off2, aux_off2, info_off2, head_logits_off2, head_predictions_off2

    # 2) Observer-on evaluation forward (same model, same inputs, eval mode).
    observer = MechanismObserver(data.val_idx, int(data.num_nodes))
    model._mechanism_observer = observer
    try:
        with torch.no_grad():
            z_on, _, _, aux_on, info_on = model(x, edge_index)
    finally:
        model._mechanism_observer = None
    arrays = observer.finalize(
        model.filter_bank.theta,
        eps=float(cfg.effective_alpha.eps_source),
    )
    arrays["dataset"] = np.asarray(dataset)
    arrays["seed"] = np.asarray(int(seed), dtype=np.int64)
    coefficient_diagnostics = dict(getattr(observer, "_finalize_diagnostics", {}))

    # 3) Parity and parameter immutability checks.
    state_hash_after = state_dict_hash(model)
    param_hash_after = parameter_hash(model)
    parameter_count_after = int(sum(p.numel() for p in model.parameters()))
    with torch.no_grad():
        head_logits_on = bundle.head(z_on.index_select(0, val_idx).float()).detach().cpu()
        head_predictions_on = head_logits_on.argmax(dim=-1)
    parity = {
        "max_abs_diff_z": _max_abs_diff(z_on.detach().cpu(), z_off_cpu),
        "max_abs_diff_aux_loss": _max_abs_diff(aux_on.detach().cpu(), aux_off_cpu),
        "max_abs_diff_balance_loss": _max_abs_diff(
            info_on["balance_loss"].detach().cpu(), info_off_cpu["balance_loss"]
        ),
        "max_abs_diff_unimodal_logits_text": _max_abs_diff(
            info_on["unimodal_logits"]["text"].detach().cpu(),
            info_off_cpu["unimodal_logits"]["text"],
        ),
        "max_abs_diff_unimodal_logits_visual": _max_abs_diff(
            info_on["unimodal_logits"]["visual"].detach().cpu(),
            info_off_cpu["unimodal_logits"]["visual"],
        ),
        "max_abs_diff_head_logits_val": _max_abs_diff(head_logits_on, head_logits_off),
        "prediction_mismatch_count_val": int((head_predictions_on != head_predictions_off).sum().item()),
        "state_dict_hash_before": state_hash_before,
        "state_dict_hash_after": state_hash_after,
        "state_dict_unchanged": bool(state_hash_before == state_hash_after),
        "parameter_hash_before": param_hash_before,
        "parameter_hash_after": param_hash_after,
        "parameters_unchanged": bool(param_hash_before == param_hash_after),
        "parameter_count_before": parameter_count_before,
        "parameter_count_after": parameter_count_after,
        "parameter_count_unchanged": bool(parameter_count_before == parameter_count_after),
        "tolerance": float(cfg.observer.parity_tolerance),
        "baseline_off_off": baseline_off_off,
        "baseline_off_off_max_abs_diff_z": float(baseline_off_off["max_abs_diff_z"]),
        "baseline_off_off_max_abs_diff_head_logits": float(
            baseline_off_off["max_abs_diff_head_logits_val"]
        ),
        "baseline_off_off_prediction_mismatch_count": int(
            baseline_off_off["prediction_mismatch_count_val"]
        ),
    }
    max_parity_diff = max(
        parity["max_abs_diff_z"],
        parity["max_abs_diff_aux_loss"],
        parity["max_abs_diff_balance_loss"],
        parity["max_abs_diff_unimodal_logits_text"],
        parity["max_abs_diff_unimodal_logits_visual"],
        parity["max_abs_diff_head_logits_val"],
    )
    parity["max_abs_diff"] = float(max_parity_diff)
    parity["passed"] = bool(
        max_parity_diff <= float(cfg.observer.parity_tolerance)
        and parity["state_dict_unchanged"]
        and parity["parameters_unchanged"]
        and parity["parameter_count_unchanged"]
        and parity["prediction_mismatch_count_val"] == 0
    )
    if not parity["passed"]:
        raise RuntimeError(f"observer parity check failed for {dataset}/seed{seed}: {parity}")

    record_validation = validate_node_record(
        arrays,
        tol=float(cfg.observer.get("weight_tolerance", 1.0e-5)),
    )
    if not record_validation["passed"]:
        failed = [
            key for key, value in record_validation["checks"].items()
            if value is False or (isinstance(value, dict) and value.get("passed") is False)
        ]
        raise RuntimeError(
            f"node record validation failed for {dataset}/seed{seed}: {failed}"
        )

    # 4) Archive compact validation-node record and provenance.
    atomic_write_npz(node_path, **arrays)
    node_sha = sha256_file(node_path)
    node_bytes = int(node_path.stat().st_size)
    duration = time.perf_counter() - started
    result = {
        "dataset": dataset,
        "seed": int(seed),
        "status": "complete",
        "protocol_version": str(cfg.protocol_version),
        "protocol_hash": protocol_hash,
        "created_at": utc_now(),
        "completed_at": utc_now(),
        "duration_seconds": float(duration),
        "device": str(device),
        "inference_dtype": "float32",
        "node_records_file": node_rel,
        "node_records_sha256": node_sha,
        "node_records_bytes": node_bytes,
        "observer": {
            "schema_version": str(cfg.observer.schema_version),
            "filter_calls": len(observer.filter_calls),
            "late_calls": len(observer.late_calls),
            "context_sequence": [str(item["context"]) for item in observer.filter_calls],
            "late_sequence": [
                [str(item["target"]), int(item["target_id"]), str(item["source"])]
                for item in observer.late_calls
            ],
            "max_coefficient_diff_from_theta": float(
                coefficient_diagnostics.get("max_coefficient_diff", 0.0)
            ),
        },
        "checkpoint": {
            "source_category": entry["source_category"],
            "checkpoint": entry["checkpoint"],
            "checkpoint_sha256": entry["checkpoint_sha256"],
            "resolved_config_sha256": entry["resolved_config_sha256"],
            "config_hash": entry["config_hash"],
            "best_epoch": int(entry["best_epoch"]),
            "recorded_val_acc": recorded_val_acc,
            "recorded_val_macro_f1": float(entry["recorded_val_macro_f1"]),
            "recomputed_val_acc": float(val_metrics_off["val_acc"]),
            "recomputed_val_macro_f1": float(val_metrics_off["val_macro_f1"]),
            "val_acc_abs_diff": float(val_acc_abs_diff),
            "selection_metric": "best_val_accuracy",
            "source_commit": entry["source_commit"],
            "config_matches_snapshot": bool(entry["config_matches_snapshot"]),
            "historical_test_evaluation_count": int(entry["historical_test_evaluation_count"]),
        },
        "identity": bundle.identity,
        "node_record_validation": record_validation,
        "observer_parity": parity,
        "test_evaluation_count": 0,
        "environment": environment_info(str(device)),
        "code_version": {
            "git_head": git_head(),
            "code_tree_sha256": code_version["code_tree_sha256"],
            "code_tree_files": code_version["files"],
        },
        "command": command,
    }
    # result.json is the completion marker and is written last.
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_dir / "result.json", result)
    (run_dir / "resolved_analysis_config.yaml").write_text(
        OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8"
    )
    return result


def run_dry(
    cfg,
    sources: dict[str, Any],
    datasets: list[str],
    seeds: list[int],
    device_str: str,
    output_root: Path,
    data_dir: Path,
) -> int:
    print("DRY RUN: no forward training/Test evaluation will be started.")
    protocol_hash = experiment_protocol_hash(cfg)
    print(f"protocol_version={cfg.protocol_version} protocol_hash={protocol_hash}")
    print(f"datasets={datasets} seeds={seeds} requested_device={device_str}")
    print(f"output_root={output_root}")
    print(f"data_dir={data_dir}")
    planned = len(datasets) * len(seeds)
    print(f"planned_units={planned}")
    errors = 0
    for dataset in datasets:
        for seed in seeds:
            try:
                entry = resolve_checkpoint_unit(cfg, sources, dataset, seed)
                print(
                    f"[{dataset}/seed{seed}] source={entry['source_category']} "
                    f"config_hash={entry['config_hash']} best_epoch={entry['best_epoch']} "
                    f"checkpoint_sha256={entry['checkpoint_sha256'][:16]}... "
                    f"config_matches_snapshot={entry['config_matches_snapshot']}"
                )
                bundle = load_analysis_bundle(cfg, sources, dataset, seed, "cpu")
                print(
                    f"[{dataset}/seed{seed}] data: N={bundle.data.num_nodes} "
                    f"train={bundle.data.train_idx.numel()} val={bundle.data.val_idx.numel()} "
                    f"identity={bundle.identity['semantic_cache_identity_fingerprint'][:16]}... "
                    f"state_dict_keys={len(bundle.model.state_dict())} "
                    f"parameters={sum(p.numel() for p in bundle.model.parameters())}"
                )
                node_path = data_dir / "node_records" / f"{dataset}_seed{seed}.npz"
                run_dir = output_root / "runs" / f"{dataset}_seed{seed}"
                status = inspect_unit_status(
                    run_dir,
                    expected_protocol_hash=protocol_hash,
                    expected_checkpoint_sha256=entry["checkpoint_sha256"],
                    node_records_path=node_path,
                )
                print(f"[{dataset}/seed{seed}] existing_status={status}")
            except ProtocolConflictError as exc:
                errors += 1
                print(f"ERROR protocol/checkpoint conflict: {exc}")
            except Exception as exc:
                errors += 1
                print(f"ERROR {type(exc).__name__}: {exc}")
    print("DRY RUN OK" if errors == 0 else f"DRY RUN FAILED ({errors} errors)")
    return 0 if errors == 0 else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--data-dir", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    cfg = load_experiment_config(args.config)
    datasets = list(args.datasets) if args.datasets else list(cfg.datasets)
    seeds = [int(value) for value in (args.seeds if args.seeds else cfg.training_seeds)]
    for dataset in datasets:
        if dataset not in list(cfg.datasets):
            raise SystemExit(f"dataset {dataset!r} is not in frozen config datasets={list(cfg.datasets)}")
    for seed in seeds:
        if seed not in [int(v) for v in cfg.training_seeds]:
            raise SystemExit(f"seed {seed} is not in frozen config training_seeds={list(cfg.training_seeds)}")
    output_root = Path(args.output_root).resolve() if args.output_root else PROJECT_ROOT / str(cfg.paths.output_root)
    data_dir = Path(args.data_dir).resolve() if args.data_dir else PROJECT_ROOT / str(cfg.paths.data_dir)
    sources = load_checkpoint_sources(cfg)

    if args.dry_run:
        return run_dry(cfg, sources, datasets, seeds, args.device, output_root, data_dir)

    device_name = args.device
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        print("ERROR: CUDA requested but unavailable", file=sys.stderr)
        return 2
    device = torch.device(device_name)
    protocol_hash = experiment_protocol_hash(cfg)
    code_version = compute_code_tree_sha256()
    command = " ".join(sys.argv)
    trained_count = 0
    skipped_count = 0
    failed_count = 0
    for dataset in datasets:
        for seed in seeds:
            unit_started = time.perf_counter()
            try:
                entry = resolve_checkpoint_unit(cfg, sources, dataset, seed)
            except Exception as exc:
                failed_count += 1
                print(f"[ERROR] source resolution {dataset}/seed{seed}: {exc}", file=sys.stderr)
                _record_failure(output_root, dataset, seed, exc)
                continue
            run_dir = output_root / "runs" / f"{dataset}_seed{seed}"
            node_path = data_dir / "node_records" / f"{dataset}_seed{seed}.npz"
            try:
                status = inspect_unit_status(
                    run_dir,
                    expected_protocol_hash=protocol_hash,
                    expected_checkpoint_sha256=entry["checkpoint_sha256"],
                    node_records_path=node_path,
                )
            except ProtocolConflictError as exc:
                failed_count += 1
                print(f"[ERROR] refusing to overwrite mismatched result {dataset}/seed{seed}: {exc}", file=sys.stderr)
                _record_failure(output_root, dataset, seed, exc)
                continue
            if status == "complete":
                if args.resume:
                    skipped_count += 1
                    print(f"[{dataset}/seed{seed}] complete; skipped (--resume)", flush=True)
                    continue
                failed_count += 1
                exc = RuntimeError(
                    "completed result already exists; use --resume to skip safely or use a new output root"
                )
                print(f"[ERROR] {dataset}/seed{seed}: {exc}", file=sys.stderr)
                _record_failure(output_root, dataset, seed, exc)
                continue
            try:
                print(f"[{dataset}/seed{seed}] collecting real-forward mechanism quantities...", flush=True)
                result = collect_unit(
                    cfg,
                    sources,
                    dataset,
                    seed,
                    device,
                    data_dir,
                    output_root,
                    protocol_hash,
                    code_version,
                    command,
                )
                trained_count += 1
                print(
                    f"[{dataset}/seed{seed}] done: status=complete "
                    f"node_records_sha256={result['node_records_sha256'][:12]}... "
                    f"parity_max_diff={result['observer_parity']['max_abs_diff']:.3e} "
                    f"duration={result['duration_seconds']:.2f}s",
                    flush=True,
                )
            except Exception as exc:
                failed_count += 1
                _record_failure(output_root, dataset, seed, exc)
                print(
                    f"[ERROR] {dataset}/seed{seed}: {type(exc).__name__}: {exc}", file=sys.stderr
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    duration = time.perf_counter() - started
    entry = {
        "timestamp": utc_now(),
        "command": command,
        "datasets": datasets,
        "seeds": seeds,
        "device": str(device),
        "protocol_version": str(cfg.protocol_version),
        "protocol_hash": protocol_hash,
        "collected_this_invocation": trained_count,
        "skipped_this_invocation": skipped_count,
        "failed_this_invocation": failed_count,
        "duration_seconds": float(duration),
        "environment": environment_info(str(device)),
        "code_version": {
            "git_head": git_head(),
            "code_tree_sha256": code_version["code_tree_sha256"],
            "code_tree_files": code_version["files"],
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "run_log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    print(
        f"done: collected={trained_count} skipped={skipped_count} failed={failed_count} "
        f"duration={duration:.1f}s",
        flush=True,
    )
    return 1 if failed_count else 0


def _record_failure(output_root: Path, dataset: str, seed: int, exc: BaseException) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": utc_now(),
        "dataset": dataset,
        "seed": int(seed),
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc(),
    }
    with (output_root / "failures.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
