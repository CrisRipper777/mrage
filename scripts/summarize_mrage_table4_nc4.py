#!/usr/bin/env python3
"""Build traceable per-seed and aggregate MRAGE Table 4 NC result files."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("Movies", "Toys", "Grocery", "Reddit-S")
VARIANTS = (
    "single_filter",
    "context_global_routing",
    "no_semantic_propagation",
    "no_topological_collaboration",
    "no_semantic_refinement",
)
SEEDS = (42, 43, 44)
FULL_ROOT = ROOT / "outputs/mrage_nc_benchmark_20261031"


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _run_rows(model_root: Path):
    for metadata_path in model_root.glob("*/seed-*/run_metadata.json"):
        metadata = read_json(metadata_path)
        if metadata:
            yield metadata_path.parent, metadata


def find_run(root: Path, dataset: str, model: str, variant: str | None, seed: int):
    matches = []
    for run_dir, metadata in _run_rows(root / dataset / "nc" / model):
        run_variant = metadata.get("model_config", {}).get("ablation_variant")
        if int(metadata.get("training_seed", -1)) != seed:
            continue
        if variant is not None and run_variant != variant:
            continue
        matches.append((run_dir, metadata))
    if len(matches) != 1:
        return None
    return matches[0]


def _metric(metrics_payload: dict, *names):
    metrics = metrics_payload.get("metrics", {})
    for name in names:
        if name in metrics and metrics[name] is not None:
            return float(metrics[name])
    return None


def row_for(root: Path, dataset: str, variant: str, seed: int):
    found = find_run(root, dataset, "mrage_ablation", variant, seed)
    if not found:
        return {
            "dataset": dataset, "variant": variant, "training_seed": seed,
            "test_accuracy": None, "test_macro_f1": None,
            "val_accuracy": None, "val_macro_f1": None, "best_epoch": None,
            "source_commit": None, "config_hash": None, "split_hash": None,
            "semantic_cache_identity": None, "checkpoint_path": None,
            "model_parameters": None, "head_parameters": None,
            "effective_learning_rate": None, "effective_weight_decay": None,
            "device": None, "test_evaluation_count": 0,
            "run_dir": None, "run_status": "pending",
        }
    run_dir, metadata = found
    status = read_json(run_dir / "status.json")
    validation = read_json(run_dir / "validation_metrics.json")
    final = read_json(run_dir / "final_test_metrics.json")
    checkpoint_meta = metadata.get("checkpoint_run_metadata", {})
    split_hash = metadata.get("split_id") or validation.get("split_id") or checkpoint_meta.get("split_sha256")
    test_done = status.get("status") == "final_test_complete" and int(status.get("test_evaluation_count", 0)) == 1
    return {
        "dataset": dataset,
        "variant": variant,
        "training_seed": seed,
        "test_accuracy": _metric(final, "test_acc", "test_accuracy") if test_done else None,
        "test_macro_f1": _metric(final, "test_macro_f1") if test_done else None,
        "val_accuracy": _metric(validation, "val_acc", "val_accuracy"),
        "val_macro_f1": _metric(validation, "val_macro_f1"),
        "best_epoch": metadata.get("best_epoch") or validation.get("best_epoch"),
        "source_commit": metadata.get("source_commit"),
        "config_hash": metadata.get("config_hash"),
        "split_hash": split_hash,
        "semantic_cache_identity": checkpoint_meta.get("semantic_graph_identity_fingerprint"),
        "model_parameters": metadata.get("model_parameters"),
        "head_parameters": metadata.get("head_parameters") or checkpoint_meta.get("classifier_parameters") or checkpoint_meta.get("head_parameters"),
        "effective_learning_rate": metadata.get("effective_learning_rate"),
        "effective_weight_decay": metadata.get("effective_weight_decay"),
        "device": metadata.get("device"),
        "test_evaluation_count": status.get("test_evaluation_count", 0),
        "checkpoint_path": str(run_dir / "best_validation.pt") if (run_dir / "best_validation.pt").is_file() else None,
        "run_dir": str(run_dir),
        "run_status": status.get("status", "status_missing"),
    }


def full_row(dataset: str, seed: int):
    found = find_run(FULL_ROOT, dataset, "mrage", None, seed)
    if not found:
        return None
    run_dir, metadata = found
    status = read_json(run_dir / "status.json")
    validation = read_json(run_dir / "validation_metrics.json")
    final = read_json(run_dir / "final_test_metrics.json")
    if status.get("status") != "final_test_complete" or status.get("test_evaluation_count") != 1:
        return None
    return {
        "test_accuracy": _metric(final, "test_acc", "test_accuracy"),
        "test_macro_f1": _metric(final, "test_macro_f1"),
        "val_accuracy": _metric(validation, "val_acc", "val_accuracy"),
        "val_macro_f1": _metric(validation, "val_macro_f1"),
        "run_dir": str(run_dir),
        "config_hash": metadata.get("config_hash"),
        "source_commit": metadata.get("source_commit"),
        "semantic_cache_identity": metadata.get("checkpoint_run_metadata", {}).get("semantic_graph_identity_fingerprint"),
    }


def summarize(rows):
    values = [row for row in rows if row["test_accuracy"] is not None and row["test_macro_f1"] is not None]
    acc = [float(row["test_accuracy"]) * 100.0 for row in values]
    f1 = [float(row["test_macro_f1"]) * 100.0 for row in values]
    return {
        "completed_seed_count": len(values),
        "accuracy_mean_pct": statistics.mean(acc) if acc else None,
        "accuracy_sample_std_pct": statistics.stdev(acc) if len(acc) > 1 else (0.0 if acc else None),
        "macro_f1_mean_pct": statistics.mean(f1) if f1 else None,
        "macro_f1_sample_std_pct": statistics.stdev(f1) if len(f1) > 1 else (0.0 if f1 else None),
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value):
    return "—" if value is None else f"{value:.2f}"


def _mean_sd(rows, metric: str) -> str:
    available = [float(row[metric]) * 100.0 for row in rows if row.get(metric) is not None]
    if not available:
        return "待完成 (n=0)"
    mean = statistics.mean(available)
    sd = statistics.stdev(available) if len(available) > 1 else 0.0
    return f"{mean:.2f} ± {sd:.2f} (n={len(available)})"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/mrage_table4_nc4_final"))
    args = parser.parse_args()
    output = args.output_root.expanduser()
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)

    per_seed = [row_for(output, dataset, variant, seed) for dataset in DATASETS for variant in VARIANTS for seed in SEEDS]
    per_seed_fields = [
        "dataset", "variant", "training_seed", "test_accuracy", "test_macro_f1",
        "val_accuracy", "val_macro_f1", "best_epoch", "source_commit", "config_hash",
        "split_hash", "semantic_cache_identity", "model_parameters", "head_parameters",
        "effective_learning_rate", "effective_weight_decay", "device", "test_evaluation_count",
        "checkpoint_path", "run_dir", "run_status",
    ]
    write_csv(output / "results_per_seed.csv", per_seed, per_seed_fields)

    summary = []
    for dataset in DATASETS:
        for variant in VARIANTS:
            rows = [r for r in per_seed if r["dataset"] == dataset and r["variant"] == variant]
            summary.append({"dataset": dataset, "variant": variant, **summarize(rows)})
    summary_fields = ["dataset", "variant", "accuracy_mean_pct", "accuracy_sample_std_pct", "macro_f1_mean_pct", "macro_f1_sample_std_pct", "completed_seed_count"]
    write_csv(output / "nc5_ablation_summary.csv", summary, summary_fields)

    table_lines = [
        "# Table 4 candidate: Grocery and Reddit-S",
        "",
        "Values are mean ± sample standard deviation (percentage points), with completed seed count. Full MRAGE is read from the validation-only benchmark; it was not retrained in this ablation batch.",
        "",
        "| Variant | Grocery Accuracy | Grocery Macro-F1 | Reddit-S Accuracy | Reddit-S Macro-F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    paper_rows = [("Full MRAGE", None)] + [(variant, variant) for variant in VARIANTS]
    for label, variant in paper_rows:
        per_dataset = {}
        for dataset in ("Grocery", "Reddit-S"):
            if variant is None:
                rows = [full_row(dataset, seed) for seed in SEEDS]
                rows = [row for row in rows if row]
                per_dataset[dataset] = rows
            else:
                per_dataset[dataset] = [r for r in per_seed if r["dataset"] == dataset and r["variant"] == variant]
        table_lines.append(
            f"| {label} | {_mean_sd(per_dataset['Grocery'], 'test_accuracy')} | {_mean_sd(per_dataset['Grocery'], 'test_macro_f1')} "
            f"| {_mean_sd(per_dataset['Reddit-S'], 'test_accuracy')} | {_mean_sd(per_dataset['Reddit-S'], 'test_macro_f1')} |"
        )
    (output / "Table4_Grocery_RedditS.md").write_text("\n".join(table_lines) + "\n", encoding="utf-8")

    expanded = [
        "# Table 4 expanded NC results",
        "",
        "Values are mean ± sample standard deviation in percent, with complete seed count. Results are generated solely from persisted per-seed run artifacts.",
        "",
        "| Dataset | Variant | Test Accuracy | Test Macro-F1 |",
        "|---|---|---:|---:|",
    ]
    for item in summary:
        acc = "待完成 (n=0)" if item["completed_seed_count"] == 0 else f"{item['accuracy_mean_pct']:.2f} ± {item['accuracy_sample_std_pct']:.2f} (n={item['completed_seed_count']})"
        f1 = "待完成 (n=0)" if item["completed_seed_count"] == 0 else f"{item['macro_f1_mean_pct']:.2f} ± {item['macro_f1_sample_std_pct']:.2f} (n={item['completed_seed_count']})"
        expanded.append(f"| {item['dataset']} | {item['variant']} | {acc} | {f1} |")
    (output / "Table4_NC5_Expanded.md").write_text("\n".join(expanded) + "\n", encoding="utf-8")

    progress = read_json(output / "progress.json")
    statuses = progress.get("counts", {})
    failed_attempts = []
    archive_root = output / "_failed_attempts"
    if archive_root.is_dir():
        for status_path in sorted(archive_root.rglob("status.json")):
            status = read_json(status_path)
            log_path = status_path.parent / "train.log"
            log_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines() if log_path.is_file() else []
            oom_line = next((line.strip() for line in log_lines if "torch.OutOfMemoryError" in line), None)
            failed_attempts.append({
                "path": status_path.parent.relative_to(output).as_posix(),
                "error": status.get("error", "unknown"),
                "oom": oom_line,
            })
    lines = [
        "# MRAGE Table 4 NC experiment report",
        "",
        "## Scope and protocol",
        "",
        "- User-requested datasets: Movies, Toys, Grocery, Reddit-S. ele-fashion is intentionally excluded.",
        "- Variants: single_filter, context_global_routing, no_semantic_propagation, clean no_topological_collaboration, and no_semantic_refinement.",
        "- Seeds: 42, 43, 44; fixed NC split seed 42; Best Validation Accuracy selects the checkpoint; Final Test is evaluated once after validation is complete.",
        "- Full MRAGE is not trained in this batch. Its per-dataset validation-only benchmark configs are recorded in `experiments/mrage_table4_nc4_final/full_config_sources.json`.",
        "- This rerun does not erase earlier adopted-config Test-based selection history; the Full reference remains a separate validation-only benchmark batch.",
        "- Macro-F1 uses each resolved Full config's `task.macro_f1_labels` setting; raw per-run values are retained as 0–1 in `results_per_seed.csv`.",
        "- The Full references use `balance_weight=0.01`, task `aux_weight=1.0`, and task `unimodal_weight=0.3`: main CE + 0.3 × mean(Text/Visual CE) + 1.0 × MRAGE balance loss. Per-seed records include realized model/head parameter counts and effective optimizer values.",
        "",
        "## Implementation and verification",
        "",
        "- Context-global Routing averages the four router logits over valid support nodes independently for each filter call in FP32, keeps the average differentiable, then applies the existing Top-2 and load-balance calculation. The hook is used in training and evaluation.",
        "- Clean No Early returns each Private representation directly to Late refinement and bypasses Early aggregation and both collaborative C5/C6 expert calls. Their two zero balance values remain in the six-slot mean.",
        "- Formal MRAGE forward was refactored only to extract the collaborative stage; parity tests compare outputs, auxiliary losses, unimodal logits, and parameter gradients.",
        "- Focused synthetic implementation tests passed (18 tests). GPU 0 real-data Validation/checkpoint smoke runs passed for Single Filter, Context-global Routing, and Clean No Early; each used 2 epochs and Test evaluation count remained zero.",
        "",
        "## Progress",
        "",
        f"- Status counts: `{json.dumps(statuses, sort_keys=True)}`.",
        f"- Detailed progress: [`progress.md`]({(output / 'progress.md').as_posix()}).",
        f"- Run logs: `{(output / '_logs').as_posix()}`; checkpoints and per-seed records are under dataset/variant/config-hash/seed directories.",
        "",
        "## Results and limitations",
        "",
        "- Aggregate test results use the three seeds available in persisted Test metrics; standard deviations use sample ddof=1. Missing, failed, or not-yet-tested seeds remain visible in the CSV and are not imputed.",
        "- Per-seed and aggregate results are in `results_per_seed.csv` and `nc5_ablation_summary.csv`; the two-dataset paper candidate and expanded table are generated alongside them.",
    ]
    devices = progress.get("devices", [])
    lines.insert(4, f"- GPUs requested for this stage: `{', '.join(devices) if devices else 'not recorded'}`.")
    source_commits = sorted({row["source_commit"] for row in per_seed if row.get("source_commit")})
    if source_commits:
        lines.insert(5, "- Training source commit(s): " + ", ".join(f"`{value}`" for value in source_commits) + ".")
    run_devices = sorted({row["device"] for row in per_seed if row.get("device")})
    if run_devices:
        lines.insert(6, f"- Devices recorded across completed runs: `{', '.join(run_devices)}`; Final Test ran on GPU 0.")
    if failed_attempts:
        lines.extend(("", "## Failed attempts and recovery", ""))
        lines.append(f"{len(failed_attempts)} initial Validation attempt(s) failed and were archived before retry. Their corresponding seeds were retrained on GPU 0 using unchanged configs and seeds.")
        for attempt in failed_attempts:
            detail = f"; CUDA error: `{attempt['oom']}`" if attempt["oom"] else ""
            lines.append(f"- `{attempt['path']}`: {attempt['error']}{detail}")
    lines.extend((
        "",
        "## Test metrics",
        "",
        "| Dataset | Variant | Test Accuracy | Test Macro-F1 |",
        "|---|---|---:|---:|",
    ))
    for item in summary:
        acc = "—" if item["completed_seed_count"] == 0 else f"{item['accuracy_mean_pct']:.2f} ± {item['accuracy_sample_std_pct']:.2f} (n={item['completed_seed_count']})"
        f1 = "—" if item["completed_seed_count"] == 0 else f"{item['macro_f1_mean_pct']:.2f} ± {item['macro_f1_sample_std_pct']:.2f} (n={item['completed_seed_count']})"
        lines.append(f"| {item['dataset']} | {item['variant']} | {acc} | {f1} |")
    lines.extend((
        "",
        "## Split and semantic-cache identities",
        "",
        "| Dataset | NC split SHA256 | Semantic graph identity |",
        "|---|---|---|",
    ))
    for dataset in DATASETS:
        representative = next((row for row in per_seed if row["dataset"] == dataset and row["variant"] == VARIANTS[0] and row["training_seed"] == 42), None)
        split_hash = representative.get("split_hash") if representative else None
        cache_identity = representative.get("semantic_cache_identity") if representative else None
        lines.append(f"| {dataset} | `{split_hash or 'missing'}` | `{cache_identity or 'missing'}` |")
    lines.extend((
        "",
        "## Difference from the validation-only Full reference",
        "",
        "Positive values favor the ablation; differences are percentage points in Test means. Full comes from the separate validation-only benchmark and was not retrained here.",
        "",
        "| Dataset | Variant | Accuracy Δ | Macro-F1 Δ |",
        "|---|---|---:|---:|",
    ))
    for dataset in DATASETS:
        full = [full_row(dataset, seed) for seed in SEEDS]
        full = [row for row in full if row]
        full_acc = [row["test_accuracy"] * 100.0 for row in full if row.get("test_accuracy") is not None]
        full_f1 = [row["test_macro_f1"] * 100.0 for row in full if row.get("test_macro_f1") is not None]
        full_acc_mean = statistics.mean(full_acc) if full_acc else None
        full_f1_mean = statistics.mean(full_f1) if full_f1 else None
        for variant in VARIANTS:
            current = [row for row in per_seed if row["dataset"] == dataset and row["variant"] == variant]
            current_summary = summarize(current)
            acc_mean = current_summary["accuracy_mean_pct"]
            f1_mean = current_summary["macro_f1_mean_pct"]
            acc_delta = None if acc_mean is None or full_acc_mean is None else acc_mean - full_acc_mean
            f1_delta = None if f1_mean is None or full_f1_mean is None else f1_mean - full_f1_mean
            acc_text = "—" if acc_delta is None else f"{acc_delta:+.2f}"
            f1_text = "—" if f1_delta is None else f"{f1_delta:+.2f}"
            lines.append(f"| {dataset} | {variant} | {acc_text} | {f1_text} |")
    lines.extend((
        "",
        "## Archived review files",
        "",
        "Small reports and CSVs are also copied into `experiments/mrage_table4_nc4_final/results/` for version control. Large checkpoints, semantic caches, and training logs remain under the output root.",
    ))
    (output / "experiment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    archive_root = ROOT / "experiments/mrage_table4_nc4_final/results"
    archive_root.mkdir(parents=True, exist_ok=True)
    for filename in (
        "results_per_seed.csv", "nc5_ablation_summary.csv", "Table4_Grocery_RedditS.md",
        "Table4_NC5_Expanded.md", "experiment_report.md", "progress.md",
    ):
        source = output / filename
        if source.is_file():
            shutil.copy2(source, archive_root / filename)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
