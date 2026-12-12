#!/usr/bin/env python3
"""Run the four-dataset, five-variant MRAGE Table 4 NC ablation matrix.

Validation and Final Test are separate phases. Test starts only after every
seed has a validation-selected checkpoint. One worker per selected GPU runs at
most one seed at a time; all per-run artifacts are delegated to
``run_paper_benchmark.py``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ROOT / "experiments/mrage_table4_nc4_final/full_configs"
DATASETS = ("Movies", "Toys", "Grocery", "Reddit-S")
VARIANTS = (
    "single_filter",
    "context_global_routing",
    "no_semantic_propagation",
    "no_topological_collaboration",
    "no_semantic_refinement",
)
SEEDS = (42, 43, 44)
_PROGRESS_LOCK = threading.Lock()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--stage", choices=("validation", "final-test"), default="validation")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/mrage_table4_nc4_final"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true", help="archive failed validation attempts and rerun them")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true", help="required to launch training/evaluation")
    args = parser.parse_args()
    if args.dry_run and args.execute:
        parser.error("--dry-run and --execute cannot be combined")
    for name in ("datasets", "variants", "seeds", "devices"):
        values = getattr(args, name)
        if not values or len(set(values)) != len(values):
            parser.error(f"--{name} must be nonempty and contain no duplicates")
    if args.stage == "final-test" and not args.resume:
        parser.error("--stage final-test requires --resume")
    return args


def output_root(args) -> Path:
    result = args.output_root.expanduser()
    return result if result.is_absolute() else ROOT / result


def _run_statuses(root: Path) -> dict[tuple[str, str, int], dict]:
    result = {}
    for dataset in DATASETS:
        model_root = root / dataset / "nc/mrage_ablation"
        if not model_root.is_dir():
            continue
        for metadata_path in model_root.glob("*/seed-*/run_metadata.json"):
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                variant = metadata.get("model_config", {}).get("ablation_variant")
                seed = int(metadata["training_seed"])
                status_path = metadata_path.parent / "status.json"
                status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
                result[(dataset, variant, seed)] = {
                    "status": status.get("status", "status_missing"),
                    "stage": status.get("stage"),
                    "run_dir": metadata_path.parent.relative_to(root).as_posix(),
                    "error": status.get("error"),
                    "test_evaluation_count": status.get("test_evaluation_count"),
                }
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
    return result


def _write_progress(root: Path, args, errors: list[dict] | None = None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    statuses = _run_statuses(root)
    entries = []
    for dataset in args.datasets:
        for variant in args.variants:
            for seed in args.seeds:
                record = statuses.get((dataset, variant, seed), {})
                entries.append({
                    "dataset": dataset,
                    "variant": variant,
                    "training_seed": seed,
                    "status": record.get("status", "pending"),
                    "stage": record.get("stage"),
                    "run_dir": record.get("run_dir"),
                    "test_evaluation_count": record.get("test_evaluation_count"),
                    "error": record.get("error"),
                })
    counts = {}
    for entry in entries:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    payload = {
        "updated_at_unix": time.time(),
        "requested_stage": args.stage,
        "devices": list(args.devices),
        "datasets": list(args.datasets),
        "variants": list(args.variants),
        "seeds": list(args.seeds),
        "counts": counts,
        "units": entries,
        "launcher_errors": errors or [],
    }
    with _PROGRESS_LOCK:
        (root / "progress.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        lines = [
            "# MRAGE Table 4 NC Progress",
            "",
            f"Last updated (Unix): `{payload['updated_at_unix']:.0f}`",
            f"Requested stage: **{args.stage}**",
            f"Devices: `{', '.join(args.devices)}`",
            f"Counts: `{json.dumps(counts, sort_keys=True)}`",
            "",
            "| Dataset | Variant | Seed | Status | Test evals | Run | Error |",
            "|---|---|---:|---|---:|---|---|",
        ]
        for entry in entries:
            lines.append(
                f"| {entry['dataset']} | {entry['variant']} | {entry['training_seed']} "
                f"| {entry['status']} | {entry['test_evaluation_count'] if entry['test_evaluation_count'] is not None else ''} "
                f"| {entry['run_dir'] or ''} | {(entry['error'] or '').replace('|', '/')} |"
            )
        if errors:
            lines.extend(("", "## Launcher errors", ""))
            lines.extend(f"- `{item['dataset']}/{item['variant']}` on {item['device']}: {item['error']}" for item in errors)
        (root / "progress.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _command(args, dataset: str, variant: str, device: str) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "scripts/run_paper_benchmark.py"),
        "--dataset", dataset,
        "--task", "nc",
        "--models", "mrage_ablation",
        "--seeds", *(str(seed) for seed in args.seeds),
        "--split-seed", "42",
        "--device", device,
        "--experiment-config", str(CONFIG_ROOT / f"{dataset}.yaml"),
        "--override", f"model.ablation_variant={variant}",
        "--output-root", str(output_root(args)),
        "--stage", args.stage,
    ]
    if args.resume:
        command.append("--resume")
    if args.dry_run:
        command.append("--dry-run")
    return command


def _archive_failed_validation(root: Path, dataset: str, variant: str, seed: int) -> None:
    statuses = _run_statuses(root)
    entry = statuses.get((dataset, variant, seed))
    if not entry or entry["status"] in {"validation_complete", "final_test_complete"}:
        return
    if entry.get("test_evaluation_count") not in (None, 0):
        raise RuntimeError(f"refusing to archive a run that may have consumed Test: {entry['run_dir']}")
    source = root / entry["run_dir"]
    archive = root / "_failed_attempts" / entry["run_dir"]
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        raise FileExistsError(f"failed-attempt archive already exists: {archive}")
    source.rename(archive)


def _run_cell(args, root: Path, dataset: str, variant: str, device: str) -> tuple[dict, int]:
    if args.retry_failed and args.stage == "validation":
        for seed in args.seeds:
            _archive_failed_validation(root, dataset, variant, seed)
    command = _command(args, dataset, variant, device)
    print(f"[{args.stage} {dataset}/{variant} on {device}] $ {shlex.join(command)}", flush=True)
    if args.dry_run:
        completed = subprocess.run(command, cwd=ROOT, check=False)
        return {"dataset": dataset, "variant": variant, "device": device, "error": None if completed.returncode == 0 else f"exit={completed.returncode}"}, completed.returncode
    log_root = root / "_logs"
    log_root.mkdir(parents=True, exist_ok=True)
    log_path = log_root / f"{args.stage}_{dataset}_{variant}_{device.replace(':', '-')}.log"
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + shlex.join(command) + "\n")
        log.flush()
        completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    message = None if completed.returncode == 0 else f"exit={completed.returncode}; see {log_path.relative_to(ROOT)}"
    return {"dataset": dataset, "variant": variant, "device": device, "error": message}, completed.returncode


def _final_test_preflight(args, root: Path) -> None:
    statuses = _run_statuses(root)
    missing = []
    for dataset in args.datasets:
        for variant in args.variants:
            for seed in args.seeds:
                value = statuses.get((dataset, variant, seed), {}).get("status")
                if value not in {"validation_complete", "final_test_complete"}:
                    missing.append((dataset, variant, seed, value or "pending"))
    if missing:
        preview = ", ".join(f"{d}/{v}/seed-{s}={status}" for d, v, s, status in missing[:12])
        raise RuntimeError(f"Final Test is blocked until every requested validation is complete ({preview})")


def main() -> int:
    args = parse_args()
    root = output_root(args)
    missing_configs = [str(CONFIG_ROOT / f"{dataset}.yaml") for dataset in args.datasets if not (CONFIG_ROOT / f"{dataset}.yaml").is_file()]
    if missing_configs:
        raise SystemExit("Missing Full reference configs; run scripts/prepare_mrage_table4_nc4.py first:\n" + "\n".join(missing_configs))
    if args.stage == "final-test":
        _final_test_preflight(args, root)
    jobs = []
    for dataset in args.datasets:
        for variant in args.variants:
            device = args.devices[len(jobs) % len(args.devices)]
            jobs.append((dataset, variant, device))
    errors = []
    expected = len(args.datasets) * len(args.variants) * len(args.seeds)
    print(f"{'DRY RUN' if args.dry_run else 'EXECUTE'}: {expected} seed-runs, stage={args.stage}, devices={args.devices}", flush=True)
    if args.dry_run:
        for dataset, variant, device in jobs:
            _run_cell(args, root, dataset, variant, device)
        return 0
    _write_progress(root, args)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        futures = {
            pool.submit(_run_cell, args, root, dataset, variant, device): (dataset, variant, device)
            for dataset, variant, device in jobs
        }
        for future in concurrent.futures.as_completed(futures):
            dataset, variant, device = futures[future]
            try:
                error, code = future.result()
                if code:
                    errors.append(error)
            except Exception as exc:
                errors.append({"dataset": dataset, "variant": variant, "device": device, "error": repr(exc)})
            _write_progress(root, args, errors)
    _write_progress(root, args, errors)
    if errors:
        print(f"{len(errors)} cell(s) failed; inspect {root / 'progress.md'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
