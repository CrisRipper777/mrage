#!/usr/bin/env python3
"""Extract clean per-dataset Full MRAGE reference configs for Table 4 ablations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("Movies", "Toys", "Grocery", "Reddit-S")
SOURCE_ROOT = ROOT / "outputs/mrage_nc_benchmark_20261031"
DEST_ROOT = ROOT / "experiments/mrage_table4_nc4_final/full_configs"
TASK_RUNTIME_KEYS = {
    "phase", "evaluate_test", "save_ckpt_path", "run_metrics_path", "checkpoint_path",
    "validation_metrics_path", "final_test_metrics_path", "paper_run_status_path",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    sources = {}
    for dataset in DATASETS:
        paths = sorted((SOURCE_ROOT / dataset / "nc/mrage").glob("*/seed-42/config_resolved.yaml"))
        if len(paths) != 1:
            raise RuntimeError(f"expected exactly one seed-42 Full config for {dataset}, found {paths}")
        source = paths[0]
        full = OmegaConf.to_container(OmegaConf.load(source), resolve=True)
        task = {key: value for key, value in full["task"].items() if key not in TASK_RUNTIME_KEYS}
        task["name"] = "nc"
        model = dict(full["model"])
        model["name"] = "mrage_ablation"
        dataset_config = dict(full["dataset"])
        paths_config = {
            key: full["paths"][key]
            for key in ("data_root", "split_root", "semantic_cache_root")
            if key in full.get("paths", {})
        }
        semantic_graph = {
            key: full["semantic_graph"][key]
            for key in ("mode", "knn_k", "validate", "faiss_seed", "faiss_threads")
            if key in full.get("semantic_graph", {})
        }
        config = {
            "dataset": dataset_config,
            "task": task,
            "model": model,
            "paths": paths_config,
            "semantic_graph": semantic_graph,
        }
        destination = DEST_ROOT / f"{dataset}.yaml"
        destination.write_text(OmegaConf.to_yaml(OmegaConf.create(config), resolve=True), encoding="utf-8")
        sources[dataset] = {
            "source_resolved_config": source.relative_to(ROOT).as_posix(),
            "source_sha256": sha256(source),
            "full_validation_report": "outputs/mrage_nc_benchmark_20261031/summary/nc_three_seed_report.md",
            "extracted_config": destination.relative_to(ROOT).as_posix(),
            "extracted_config_sha256": sha256(destination),
            "source_seed": 42,
            "selection_protocol": "validation-only Full benchmark; Test not used for config selection",
        }
    manifest = {
        "purpose": "Per-dataset Full MRAGE resolved settings used as the base for Table 4 NC ablations.",
        "source_benchmark": "outputs/mrage_nc_benchmark_20261031",
        "datasets": sources,
        "runtime_fields_removed": sorted(TASK_RUNTIME_KEYS),
        "overrides_applied_by_runner": [
            "model.name=mrage_ablation", "model.ablation_variant=<variant>",
            "seed=42|43|44", "dataset_split_seed=42", "device=<selected GPU>",
        ],
    }
    (DEST_ROOT.parent / "full_config_sources.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
