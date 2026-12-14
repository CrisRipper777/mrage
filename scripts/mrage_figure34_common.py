"""Shared utilities for the MRAGE Figure 3 / Figure 4 mechanism analysis.

The analysis is read-only with respect to the trained full MRAGE models: it
loads frozen Full MRAGE checkpoints from the validation-only benchmark,
restores the existing V7B.1 semantic graph cache (mode=existing), and records
only intermediate quantities already computed by the real eval-mode forward.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in os.sys.path:
    os.sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_mag_data  # noqa: E402
from src.data.semantic_graph_manager import ensure_semantic_graph_cache  # noqa: E402
from src.models import build_model  # noqa: E402
from src.tasks.common import load_state_dict_cpu  # noqa: E402
from src.utils.seeds import set_seed  # noqa: E402


CONTEXT_NAMES: tuple[str, ...] = ("T-P", "T-S", "V-P", "V-S", "T-C", "V-C")
PRIVATE_CONTEXT_NAMES: tuple[str, ...] = ("T-P", "T-S", "V-P", "V-S")
COLLABORATIVE_CONTEXT_NAMES: tuple[str, ...] = ("T-C", "V-C")
TARGET_MODALITIES: tuple[str, ...] = ("text", "visual")
RELATIONS: tuple[str, ...] = ("physical", "semantic")
SOURCE_NAMES: tuple[str, ...] = ("semantic_neighbor", "same_node", "none")
EXPERT_IDS: tuple[int, ...] = (0, 1, 2, 3)
EXPERT_LABELS: tuple[str, ...] = ("E1", "E2", "E3", "E4")
RELATION_MAX_ORDER: tuple[int, int] = (3, 1)
ORDER_AVAILABLE: tuple[tuple[bool, ...], ...] = (
    (True, True, True, True),
    (True, True, False, False),
)
EXPECTED_FILTER_SEQUENCE: tuple[tuple[int, int, int, str], ...] = (
    (0, 0, 3, "T-P"),
    (0, 1, 1, "T-S"),
    (1, 0, 3, "V-P"),
    (1, 1, 1, "V-S"),
    (0, 0, 3, "T-C"),
    (1, 0, 3, "V-C"),
)
EXPECTED_LATE_SEQUENCE: tuple[tuple[str, int, str], ...] = (
    ("text", 0, "visual"),
    ("visual", 1, "text"),
)
PRIVATE_CONTEXT_RELATION_INDEX: tuple[int, ...] = (0, 1, 0, 1)
PRIVATE_TARGET_CONTEXT_INDICES = {"text": 0, "visual": 2}
COLLAB_TARGET_CONTEXT_INDICES = {"text": 4, "visual": 5}
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "experiments/mrage_figure34_mechanism/config.yaml"
DEFAULT_SOURCES_PATH = PROJECT_ROOT / "experiments/mrage_figure34_mechanism/checkpoint_sources.json"
DEFAULT_DATA_DIR = PROJECT_ROOT / "experiments/mrage_figure34_mechanism/data"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs/mrage_figure34_mechanism"


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def utc_now() -> str:
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _atomic_replace(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_json(path: str | Path, value: Any) -> None:
    def write(temporary: Path) -> None:
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )

    _atomic_replace(Path(path), write)


def atomic_write_npz(path: str | Path, **arrays: Any) -> None:
    def write(temporary: Path) -> None:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)

    _atomic_replace(Path(path), write)


def write_csv(path: str | Path, fieldnames: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            clean: dict[str, Any] = {}
            for key in fieldnames:
                value = row.get(key, "")
                if value is None:
                    clean[key] = ""
                elif isinstance(value, (bool, np.bool_)):
                    clean[key] = bool(value)
                elif isinstance(value, (float, np.floating)):
                    clean[key] = float(value) if math.isfinite(float(value)) else ""
                elif isinstance(value, (int, np.integer)):
                    clean[key] = int(value)
                else:
                    clean[key] = value
            writer.writerow(clean)


def environment_info(device: str | None = None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": str(device) if device is not None else None,
        "gpu_model": None,
    }
    if torch.cuda.is_available():
        try:
            info["gpu_model"] = torch.cuda.get_device_name(0)
        except Exception:  # pragma: no cover
            info["gpu_model"] = None
    return info


def load_experiment_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> DictConfig:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    cfg = OmegaConf.load(path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.create(overrides))
    OmegaConf.resolve(cfg)
    return cfg


def protocol_dict(cfg: DictConfig) -> dict[str, Any]:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    return {
        "protocol_version": resolved["protocol_version"],
        "datasets": resolved["datasets"],
        "training_seeds": resolved["training_seeds"],
        "split_seed": resolved["split_seed"],
        "contexts": resolved["contexts"],
        "private_contexts": resolved["private_contexts"],
        "collaborative_contexts": resolved["collaborative_contexts"],
        "target_modalities": resolved["target_modalities"],
        "source_names": resolved["source_names"],
        "effective_alpha": resolved["effective_alpha"],
        "observer": resolved["observer"],
        "statistics": resolved["statistics"],
        "scopes": resolved["scopes"],
        "run": resolved["run"],
        "semantic_graph": {
            "mode": resolved["semantic_graph"]["mode"],
            "knn_k": resolved["semantic_graph"]["knn_k"],
            "faiss_seed": resolved["semantic_graph"]["faiss_seed"],
            "faiss_threads": resolved["semantic_graph"]["faiss_threads"],
        },
    }


def experiment_protocol_hash(cfg: DictConfig) -> str:
    return sha256_json(protocol_dict(cfg))


CODE_TREE_FILES: tuple[str, ...] = (
    "src/models/mrage.py",
    "scripts/mrage_figure34_common.py",
    "scripts/run_mrage_figure34.py",
    "scripts/analyze_mrage_figure34.py",
    "tests/test_mrage_figure34.py",
    "experiments/mrage_figure34_mechanism/config.yaml",
    "experiments/mrage_figure34_mechanism/checkpoint_sources.json",
    "experiments/mrage_figure34_mechanism/config_snapshots/Grocery_seed42_public.yaml",
    "experiments/mrage_figure34_mechanism/config_snapshots/Reddit-S_seed42_public.yaml",
)


def compute_code_tree_sha256(project_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    digest = hashlib.sha256()
    files: dict[str, str] = {}
    for relative in CODE_TREE_FILES:
        path = root / relative
        if not path.is_file():
            continue
        files[relative] = sha256_file(path)
        digest.update(relative.encode("utf-8"))
        digest.update(bytes.fromhex(files[relative]))
    return {"code_tree_sha256": digest.hexdigest(), "files": files}


def load_checkpoint_sources(cfg: DictConfig) -> dict[str, Any]:
    path = Path(str(cfg.checkpoint_sources_file))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_server_path(cfg: DictConfig, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute():
        return path
    candidates = [
        Path(str(cfg.paths.server_project_root)) / path,
        PROJECT_ROOT / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def resolve_checkpoint_unit(
    cfg: DictConfig,
    sources: dict[str, Any],
    dataset: str,
    seed: int,
) -> dict[str, Any]:
    """Resolve and verify one frozen Full MRAGE checkpoint unit."""
    if dataset not in sources["datasets"]:
        raise KeyError(f"dataset {dataset!r} missing from checkpoint_sources.json")
    dataset_entry = sources["datasets"][dataset]
    if str(seed) not in dataset_entry["seeds"]:
        raise KeyError(f"seed {seed} missing for {dataset} in checkpoint_sources.json")
    seed_entry = dataset_entry["seeds"][str(seed)]
    checkpoint_path = _resolve_server_path(cfg, seed_entry["checkpoint"])
    resolved_config = _resolve_server_path(cfg, seed_entry["resolved_config"])
    validation_metrics = _resolve_server_path(cfg, seed_entry["validation_metrics"])
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    if not resolved_config.is_file():
        raise FileNotFoundError(f"resolved config not found: {resolved_config}")
    if not validation_metrics.is_file():
        raise FileNotFoundError(f"validation metrics not found: {validation_metrics}")
    if sha256_file(checkpoint_path) != seed_entry["checkpoint_sha256"]:
        raise RuntimeError(f"checkpoint SHA256 mismatch for {dataset}/seed{seed}")
    if sha256_file(resolved_config) != seed_entry["resolved_config_sha256"]:
        raise RuntimeError(f"resolved config SHA256 mismatch for {dataset}/seed{seed}")
    if sha256_file(validation_metrics) != seed_entry["validation_metrics_sha256"]:
        raise RuntimeError(f"validation metrics SHA256 mismatch for {dataset}/seed{seed}")
    run_dir = _resolve_server_path(cfg, seed_entry["run_dir"])
    run_metadata_path = run_dir / "run_metadata.json"
    if run_metadata_path.is_file():
        if sha256_file(run_metadata_path) != seed_entry.get("run_metadata_sha256"):
            raise RuntimeError(f"run_metadata SHA256 mismatch for {dataset}/seed{seed}")
        run_metadata = json.loads(run_metadata_path.read_text(encoding="utf-8"))
        if (
            str(run_metadata.get("dataset")) != dataset
            or str(run_metadata.get("model")) != "mrage"
            or int(run_metadata.get("training_seed", -1)) != int(seed)
            or str(run_metadata.get("selection_metric")) != "best_val_accuracy"
            or str(run_metadata.get("checkpoint_sha256")) != seed_entry["checkpoint_sha256"]
        ):
            raise RuntimeError(f"run_metadata provenance mismatch for {dataset}/seed{seed}")
        if int(run_metadata.get("test_evaluation_count", -1)) != int(
            seed_entry.get("historical_test_evaluation_count", 1)
        ):
            raise RuntimeError("historical test_evaluation_count differs from recorded provenance")

    run_cfg = OmegaConf.load(resolved_config)
    model_cfg = run_cfg.model
    if str(run_cfg.dataset.name) != dataset or str(run_cfg.task.name) != "nc":
        raise ValueError(f"resolved config dataset/task mismatch for {dataset}/seed{seed}")
    if str(model_cfg.name).lower() != "mrage":
        raise ValueError("checkpoint config is not the full formal mrage model")
    if (int(model_cfg.num_experts), int(model_cfg.top_k)) != (4, 2):
        raise ValueError("checkpoint is not the required 4-expert Top-2 model")
    if (int(model_cfg.physical_hops), int(model_cfg.semantic_hops), int(model_cfg.semantic_knn_k)) != (3, 1, 8):
        raise ValueError("checkpoint hops/KNN do not match 3/1/8")
    if int(run_cfg.get("dataset_split_seed", -1)) != int(cfg.split_seed):
        raise ValueError("checkpoint split seed mismatch")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if str(checkpoint.get("model")) != "mrage" or str(checkpoint.get("task")) != "nc":
        raise ValueError("checkpoint header is not full MRAGE NC")
    if str(checkpoint.get("dataset")) != dataset or int(checkpoint.get("seed", -1)) != int(seed):
        raise ValueError("checkpoint dataset/seed mismatch")
    if str(checkpoint.get("selection")) != "best_val_accuracy":
        raise ValueError("checkpoint selection is not best_val_accuracy")
    if int(checkpoint.get("epoch", -1)) != int(seed_entry["best_epoch"]):
        raise ValueError("checkpoint best epoch mismatch")
    metrics_payload = json.loads(validation_metrics.read_text(encoding="utf-8"))
    if int(metrics_payload.get("test_evaluation_count", -1)) != 0:
        raise ValueError("validation_metrics.json is not validation-only")
    if abs(float(checkpoint["metrics"]["val_acc"]) - float(seed_entry["recorded_val_acc"])) > 1e-12:
        raise ValueError("checkpoint val_acc differs from recorded number")
    if abs(float(metrics_payload["metrics"]["val_acc"]) - float(seed_entry["recorded_val_acc"])) > 1e-12:
        raise ValueError("validation_metrics.json val_acc differs from recorded number")

    # Compare the unit resolved config with the committed public snapshot/config.
    snapshot_path = None
    if "public_config_snapshot" in dataset_entry:
        snapshot_path = PROJECT_ROOT / dataset_entry["public_config_snapshot"]
    snapshot_signature = None
    if snapshot_path is not None and snapshot_path.is_file():
        snapshot_cfg = OmegaConf.load(snapshot_path)
        snapshot_signature = config_method_signature(OmegaConf.to_container(snapshot_cfg, resolve=True))
    unit_signature = config_method_signature(OmegaConf.to_container(run_cfg, resolve=True))
    config_matches_snapshot = snapshot_signature is None or unit_signature == snapshot_signature

    seed_entry = dict(seed_entry)
    seed_entry.update(
        {
            "checkpoint_path": str(checkpoint_path),
            "resolved_config_path": str(resolved_config),
            "validation_metrics_path": str(validation_metrics),
            "checkpoint": checkpoint,
            "run_cfg": run_cfg,
            "source_category": dataset_entry.get("source_category", "validation_reference_reused"),
            "dataset_entry": dataset_entry,
            "config_matches_snapshot": bool(config_matches_snapshot),
            "split_seed": int(cfg.split_seed),
        }
    )
    return seed_entry


def config_method_signature(payload: dict[str, Any]) -> dict[str, Any]:
    """Stable method/task/dataset signature excluding seed/runtime paths."""
    dataset = dict(payload.get("dataset", {}))
    dataset.pop("lp_split_path", None)
    task = dict(payload.get("task", {}))
    for key in (
        "phase", "evaluate_test", "mask_test_labels", "save_ckpt_path",
        "run_metrics_path", "checkpoint_path", "validation_metrics_path",
        "final_test_metrics_path", "paper_run_status_path", "evaluate_test",
    ):
        task.pop(key, None)
    model = dict(payload.get("model", {}))
    model["name"] = str(model.get("name", "")).lower().replace("mrage_ablation", "mrage")
    semantic = dict(payload.get("semantic_graph", {}))
    for key in (
        "cache_dir", "resolved_cache_path", "identity_fingerprint",
        "feature_fingerprint", "candidate_fingerprint", "v7b_fingerprint", "mode",
    ):
        semantic.pop(key, None)
    return {"dataset": dataset, "task": task, "model": model, "semantic_graph": semantic}


# ---------------------------------------------------------------------------
# Real-forward observer (opt-in through model._mechanism_observer)
# ---------------------------------------------------------------------------


def compute_effective_alpha(theta: torch.Tensor, eps: float = 1.0e-8) -> np.ndarray:
    """Truncated L1-normalized coefficients, [relation(P/S), expert, order]."""
    value = torch.as_tensor(theta, dtype=torch.float32).detach().cpu()
    if value.shape != (4, 4):
        raise ValueError("theta must have shape [4,4]")
    orders = torch.arange(4)
    result = torch.zeros((2, 4, 4), dtype=torch.float32)
    for relation_index, max_order in enumerate(RELATION_MAX_ORDER):
        order_mask = (orders <= int(max_order)).to(value.dtype)[None, :]
        raw = value * order_mask
        result[relation_index] = raw / (raw.abs().sum(dim=-1, keepdim=True) + float(eps))
    return result.numpy()


class MechanismObserver:
    """Read-only recorder invoked from the real MRAGE eval path."""

    def __init__(self, val_idx: torch.Tensor | np.ndarray, num_nodes: int):
        idx = torch.as_tensor(val_idx, dtype=torch.long).detach().cpu()
        if idx.ndim != 1:
            raise ValueError("val_idx must be 1-D")
        if int(idx.numel()) != int(torch.unique(idx).numel()):
            raise ValueError("val_idx contains duplicate global node IDs")
        if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= int(num_nodes)):
            raise ValueError("val_idx contains out-of-range global node IDs")
        self.val_idx = idx
        self.num_nodes = int(num_nodes)
        self.n_val = int(idx.numel())
        self.reset()

    def reset(self) -> None:
        self.filter_calls: list[dict[str, Any]] = []
        self.cross_nonzero: dict[str, np.ndarray] = {}
        self.late_calls: list[dict[str, Any]] = []
        self.finalized = False

    def _take_val(self, tensor: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
        if tensor.size(0) != self.num_nodes:
            raise ValueError(
                f"observer tensor has {tensor.size(0)} nodes; expected {self.num_nodes}"
            )
        selected = tensor.detach().index_select(0, self.val_idx.to(tensor.device))
        target_dtype = dtype if dtype is not None else torch.float32
        return selected.to(device="cpu", dtype=target_dtype).contiguous()

    def record_filter(
        self,
        *,
        modality_id: int,
        relation_id: int,
        max_order: int,
        support: torch.Tensor,
        route_weights: torch.Tensor,
        top_ids: torch.Tensor,
        coefficients: torch.Tensor,
    ) -> None:
        if self.finalized:
            raise RuntimeError("observer already finalized")
        index = len(self.filter_calls)
        if index >= len(EXPECTED_FILTER_SEQUENCE):
            raise RuntimeError("observed more than six filter calls")
        expected_modality, expected_relation, expected_order, context = EXPECTED_FILTER_SEQUENCE[index]
        if (int(modality_id), int(relation_id), int(max_order)) != (
            expected_modality,
            expected_relation,
            expected_order,
        ):
            raise RuntimeError(
                f"filter call order mismatch at index {index}: got "
                f"({modality_id},{relation_id},{max_order}), expected "
                f"({expected_modality},{expected_relation},{expected_order})"
            )
        if route_weights.ndim != 2 or route_weights.size(1) != 4:
            raise ValueError("route_weights must have shape [N,4]")
        if top_ids.ndim != 2 or top_ids.size(1) != 2:
            raise ValueError("top_ids must have shape [N,2]")
        self.filter_calls.append(
            {
                "context": context,
                "modality_id": int(modality_id),
                "relation_id": int(relation_id),
                "max_order": int(max_order),
                "route_weights": self._take_val(route_weights, torch.float32),
                "top_ids": self._take_val(top_ids, torch.long),
                "support": self._take_val(support, torch.bool),
                "coefficients": coefficients.detach().to(device="cpu", dtype=torch.float32).clone(),
            }
        )

    def record_cross_nonzero(self, *, modality: str, cross_nonzero: torch.Tensor) -> None:
        if self.finalized:
            raise RuntimeError("observer already finalized")
        if modality not in TARGET_MODALITIES:
            raise ValueError(f"unknown modality {modality!r}")
        if modality in self.cross_nonzero:
            raise RuntimeError(f"duplicate cross_nonzero for {modality}")
        if cross_nonzero.dtype != torch.bool:
            cross_nonzero = cross_nonzero.to(torch.bool)
        self.cross_nonzero[modality] = (
            self._take_val(cross_nonzero, torch.bool).numpy().astype(bool)
        )

    def record_late(
        self,
        *,
        target: str,
        target_id: int,
        source: str,
        source_weights: torch.Tensor,
        support_sem: torch.Tensor,
        support_self: torch.Tensor,
    ) -> None:
        if self.finalized:
            raise RuntimeError("observer already finalized")
        index = len(self.late_calls)
        if index >= len(EXPECTED_LATE_SEQUENCE):
            raise RuntimeError("observed more than two late calls")
        expected_target, expected_id, expected_source = EXPECTED_LATE_SEQUENCE[index]
        if (target, int(target_id), source) != (expected_target, expected_id, expected_source):
            raise RuntimeError(
                f"late call order/target mismatch at index {index}: got "
                f"({target},{target_id},{source}), expected "
                f"({expected_target},{expected_id},{expected_source})"
            )
        if source_weights.ndim != 2 or source_weights.size(1) != 3:
            raise ValueError("source_weights must have shape [N,3]")
        self.late_calls.append(
            {
                "target": target,
                "target_id": int(target_id),
                "source": source,
                "source_weights": self._take_val(source_weights, torch.float32),
                "support_sem": self._take_val(support_sem, torch.bool),
                "support_self": self._take_val(support_self, torch.bool),
            }
        )

    def finalize(
        self,
        theta: torch.Tensor,
        *,
        eps: float = 1.0e-8,
        coefficient_tolerance: float = 1.0e-6,
    ) -> dict[str, np.ndarray]:
        if self.finalized:
            raise RuntimeError("observer already finalized")
        if len(self.filter_calls) != len(EXPECTED_FILTER_SEQUENCE):
            raise RuntimeError(
                f"expected six filter calls, observed {len(self.filter_calls)}"
            )
        if len(self.late_calls) != len(EXPECTED_LATE_SEQUENCE):
            raise RuntimeError(f"expected two late calls, observed {len(self.late_calls)}")
        if set(self.cross_nonzero) != set(TARGET_MODALITIES):
            raise RuntimeError("missing cross_nonzero records")
        theta_cpu = torch.as_tensor(theta, dtype=torch.float32).detach().cpu().clone()
        effective_alpha = compute_effective_alpha(theta_cpu, eps=eps)
        alpha_tensor = torch.from_numpy(effective_alpha)
        max_coefficient_diff = 0.0
        for call in self.filter_calls:
            relation_index = 0 if int(call["relation_id"]) == 0 else 1
            recorded = call["coefficients"]
            expected = alpha_tensor[relation_index]
            if recorded.shape != expected.shape:
                raise ValueError("recorded coefficients shape mismatch")
            max_coefficient_diff = max(
                max_coefficient_diff,
                float((recorded - expected).abs().max().item()),
            )
        if max_coefficient_diff > coefficient_tolerance:
            raise RuntimeError(
                f"shared bank coefficients inconsistent with theta formula: "
                f"max diff {max_coefficient_diff}"
            )
        route_weights = torch.stack([call["route_weights"] for call in self.filter_calls])
        top_ids = torch.stack([call["top_ids"] for call in self.filter_calls])
        support = torch.stack([call["support"] for call in self.filter_calls])
        cross = torch.stack(
            [torch.from_numpy(self.cross_nonzero[name]) for name in TARGET_MODALITIES]
        )
        late_weights = torch.stack([call["source_weights"] for call in self.late_calls])
        late_sem = torch.stack([call["support_sem"] for call in self.late_calls])
        late_self = torch.stack([call["support_self"] for call in self.late_calls])

        route_float = route_weights.float()
        weighted = torch.zeros((4, self.n_val, 4), dtype=torch.float32)
        weighted_available = torch.zeros((4, 4), dtype=torch.bool)
        for context_index in range(4):
            relation_index = PRIVATE_CONTEXT_RELATION_INDEX[context_index]
            weighted[context_index] = route_float[context_index] @ alpha_tensor[relation_index]
            for order in range(4):
                weighted_available[context_index, order] = ORDER_AVAILABLE[relation_index][order]

        arrays: dict[str, Any] = {
            "node_id": self.val_idx.numpy().astype(np.int64),
            "context_names": np.asarray(CONTEXT_NAMES),
            "expert_ids": np.asarray(EXPERT_IDS, dtype=np.int64),
            "theta": theta_cpu.numpy().astype(np.float32),
            "effective_alpha": effective_alpha.astype(np.float32),
            "order_available": np.asarray(ORDER_AVAILABLE, dtype=bool),
            "route_weights": route_float.numpy().astype(np.float32),
            "top_ids": top_ids.numpy().astype(np.int64),
            "support": support.numpy().astype(bool),
            "cross_nonzero": cross.numpy().astype(bool),
            "weighted_alpha": weighted.numpy().astype(np.float32),
            "weighted_alpha_available": weighted_available.numpy().astype(bool),
            "source_names": np.asarray(SOURCE_NAMES),
            "late_source_weights": late_weights.float().numpy().astype(np.float32),
            "late_support_sem": late_sem.numpy().astype(bool),
            "late_support_self": late_self.numpy().astype(bool),
            "target_modalities": np.asarray(TARGET_MODALITIES),
            "private_context_names": np.asarray(PRIVATE_CONTEXT_NAMES),
            "relation_max_order": np.asarray(RELATION_MAX_ORDER, dtype=np.int64),
        }
        self.finalized = True
        self._finalize_diagnostics = {"max_coefficient_diff": max_coefficient_diff}
        return arrays


# ---------------------------------------------------------------------------
# Loading frozen Full MRAGE bundles
# ---------------------------------------------------------------------------


@dataclass
class AnalysisBundle:
    dataset: str
    seed: int
    device: torch.device
    run_cfg: Any
    data: Any
    model: nn.Module
    head: nn.Module
    checkpoint: dict[str, Any]
    source_entry: dict[str, Any]
    cache_path: str
    cache_identity: dict[str, Any]
    cache_metadata: dict[str, Any]
    identity: dict[str, Any]
    split_sha256: str


def _semantic_cache_config(cfg: DictConfig, run_cfg: Any):
    semantic = OmegaConf.create(OmegaConf.to_container(run_cfg.semantic_graph, resolve=True))
    semantic.mode = "existing"
    semantic.cache_dir = str(cfg.paths.semantic_cache_root)
    semantic.knn_k = int(cfg.semantic_graph.knn_k)
    semantic.faiss_seed = int(cfg.semantic_graph.faiss_seed)
    semantic.faiss_threads = int(cfg.semantic_graph.faiss_threads)
    semantic.validate = bool(cfg.semantic_graph.validate)
    return semantic


def load_analysis_bundle(
    cfg: DictConfig,
    sources: dict[str, Any],
    dataset: str,
    seed: int,
    device: str | torch.device,
) -> AnalysisBundle:
    device = torch.device(device)
    entry = resolve_checkpoint_unit(cfg, sources, dataset, seed)
    run_cfg = entry["run_cfg"]
    checkpoint = entry["checkpoint"]
    data = load_mag_data(run_cfg, "nc", int(cfg.split_seed))
    split_sha = str(data.info.get("nc_split_sha256") or data.info.get("node_split_sha256"))
    if split_sha != entry["split_sha256"]:
        raise RuntimeError(f"data split SHA256 differs from checkpoint provenance for {dataset}")
    if int(data.num_nodes) != int(checkpoint["data_info"]["num_nodes"]):
        raise RuntimeError("loaded node count differs from checkpoint data_info")
    if int(data.x_t.size(1)) != int(checkpoint["data_info"]["text_dim"]) or int(data.x_i.size(1)) != int(checkpoint["data_info"]["visual_dim"]):
        raise RuntimeError("loaded feature dimensions differ from checkpoint data_info")

    semantic_cfg = _semantic_cache_config(cfg, run_cfg)
    cache = ensure_semantic_graph_cache(
        dataset=str(data.name),
        task="nc",
        text_features=data.x_t,
        visual_features=data.x_i,
        physical_edge_index=data.edge_index,
        config=semantic_cfg,
        project_root=PROJECT_ROOT,
    )
    if not bool(cache.cache_hit):
        raise RuntimeError("semantic cache mode=existing unexpectedly rebuilt")
    if str(cache.identity_fingerprint) != str(entry["semantic_graph_identity_fingerprint"]):
        raise RuntimeError("semantic cache identity differs from checkpoint provenance")
    if str(cache.metadata.get("feature_fingerprint")) != str(entry["semantic_feature_fingerprint"]):
        raise RuntimeError("semantic cache feature fingerprint differs from checkpoint provenance")
    if str(cache.metadata.get("candidate_fingerprint")) != str(entry["semantic_candidate_fingerprint"]):
        raise RuntimeError("semantic cache candidate fingerprint differs from checkpoint provenance")
    if str(cache.metadata.get("v7b_fingerprint")) != str(entry["semantic_v7b_fingerprint"]):
        raise RuntimeError("semantic cache V7B fingerprint differs from checkpoint provenance")

    set_seed(int(seed))
    model = build_model(run_cfg, checkpoint["data_info"])
    cache_metadata = model.load_semantic_cache(
        str(cache.path),
        expected_dataset=str(data.name),
        expected_feature_fingerprint=str(entry["semantic_feature_fingerprint"]),
        expected_candidate_fingerprint=str(entry["semantic_candidate_fingerprint"]),
        expected_v7b_fingerprint=str(entry["semantic_v7b_fingerprint"]),
        expected_identity_fingerprint=str(cache.identity_fingerprint),
    )
    load_state_dict_cpu(model, checkpoint["model_state"])
    head = nn.Linear(model.out_dim, int(data.num_classes))
    load_state_dict_cpu(head, checkpoint["head_state"])
    model = model.to(device).eval()
    head = head.to(device).eval()
    model._batch_n_id = None
    model._sampled_semantic_edges = None
    model._mechanism_observer = None

    identity = {
        "dataset": dataset,
        "split_sha256": split_sha,
        "feature_fingerprint": str(cache.identity.get("feature_fingerprint")),
        "physical_edge_fingerprint": str(cache.identity.get("physical_edge_fingerprint")),
        "node_order_fingerprint": str(cache.identity.get("node_order_fingerprint")),
        "semantic_cache_identity_fingerprint": str(cache.identity_fingerprint),
        "semantic_candidate_fingerprint": str(cache.metadata.get("candidate_fingerprint")),
        "semantic_v7b_fingerprint": str(cache.metadata.get("v7b_fingerprint")),
        "semantic_feature_fingerprint": str(cache.metadata.get("feature_fingerprint")),
        "semantic_cache_path_identity_only": True,
        "num_nodes": int(data.num_nodes),
        "n_train": int(data.train_idx.numel()),
        "n_validation": int(data.val_idx.numel()),
        "num_classes": int(data.num_classes),
    }
    return AnalysisBundle(
        dataset=dataset,
        seed=int(seed),
        device=device,
        run_cfg=run_cfg,
        data=data,
        model=model,
        head=head,
        checkpoint=checkpoint,
        source_entry=entry,
        cache_path=str(cache.path),
        cache_identity=dict(cache.identity),
        cache_metadata=dict(cache_metadata or {}),
        identity=identity,
        split_sha256=split_sha,
    )


def evaluate_validation_accuracy(
    bundle: AnalysisBundle,
    z: torch.Tensor,
) -> dict[str, float]:
    from sklearn.metrics import f1_score

    val_idx = bundle.data.val_idx.to(bundle.device)
    labels = bundle.data.y.to(bundle.device)[val_idx]
    with torch.no_grad():
        logits = bundle.head(z.index_select(0, val_idx).float())
        predictions = logits.argmax(dim=-1)
        accuracy = float((predictions == labels).float().mean().item())
    macro_f1 = float(
        f1_score(
            labels.detach().cpu().numpy(),
            predictions.detach().cpu().numpy(),
            labels=list(range(int(bundle.data.num_classes))),
            average="macro",
            zero_division=0,
        )
    )
    return {"val_acc": accuracy, "val_macro_f1": macro_f1}


def state_dict_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for key in sorted(model.state_dict().keys()):
        tensor = model.state_dict()[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def parameter_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        tensor = parameter.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Analysis primitives (also used by tests and independent recomputation)
# ---------------------------------------------------------------------------


def validate_route_weights(
    route_weights: np.ndarray,
    top_ids: np.ndarray,
    *,
    tol: float = 1.0e-5,
) -> dict[str, Any]:
    weights = np.asarray(route_weights, dtype=np.float64)
    ids = np.asarray(top_ids, dtype=np.int64)
    if weights.ndim != 3 or weights.shape[-1] != 4:
        raise ValueError("route_weights must have shape [C,N,4]")
    if ids.shape != weights.shape[:-1] + (2,):
        raise ValueError("top_ids must have shape [C,N,2]")
    finite = bool(np.isfinite(weights).all())
    nonnegative = bool((weights >= -tol).all())
    max_neg = float(max(0.0, (-weights).max())) if weights.size else 0.0
    min_weight = float(weights.min()) if weights.size else 0.0
    max_weight = float(weights.max()) if weights.size else 0.0
    sums = weights.sum(axis=-1)
    max_sum_error = float(np.abs(sums - 1.0).max()) if sums.size else 0.0
    if np.any(ids < 0) or np.any(ids >= 4):
        raise ValueError("top_ids out of range")
    distinct_top = bool(np.all(ids[..., 0] != ids[..., 1])) if ids.size else True
    # Selected IDs must carry ~all weight; unselected weights must be ~0.
    mask = np.zeros(weights.shape, dtype=bool)
    np.put_along_axis(mask, ids, True, axis=-1)
    unselected_max_abs = float(np.abs(weights[~mask]).max()) if (~mask).any() else 0.0
    if distinct_top and weights.size:
        selected_values = weights[mask].reshape(*weights.shape[:-1], 2)
        selected_sum_error = float(np.abs(selected_values.sum(axis=-1) - 1.0).max())
    else:
        selected_sum_error = 1.0
    return {
        "finite": finite,
        "nonnegative": nonnegative,
        "min_weight": min_weight,
        "max_weight": max_weight,
        "max_negative_magnitude": max_neg,
        "max_row_sum_error": max_sum_error,
        "top_ids_distinct": distinct_top,
        "unselected_max_abs_weight": unselected_max_abs,
        "selected_sum_max_error": selected_sum_error,
        "passed": bool(
            finite
            and max_neg <= tol
            and max_sum_error <= tol
            and distinct_top
            and unselected_max_abs <= tol
            and selected_sum_error <= tol
        ),
        "tol": float(tol),
    }


def validate_late_weights(
    late_source_weights: np.ndarray,
    late_support_sem: np.ndarray,
    late_support_self: np.ndarray,
    *,
    tol: float = 1.0e-5,
) -> dict[str, Any]:
    weights = np.asarray(late_source_weights, dtype=np.float64)
    sem = np.asarray(late_support_sem, dtype=bool)
    self_sup = np.asarray(late_support_self, dtype=bool)
    if weights.ndim != 3 or weights.shape[-1] != 3:
        raise ValueError("late_source_weights must have shape [2,N,3]")
    if sem.shape != weights.shape[:2] or self_sup.shape != weights.shape[:2]:
        raise ValueError("late support masks must have shape [2,N]")
    finite = bool(np.isfinite(weights).all())
    nonnegative = bool((weights >= -tol).all())
    sums = weights.sum(axis=-1)
    max_sum_error = float(np.abs(sums - 1.0).max()) if sums.size else 0.0
    sem_unsupported_max = 0.0
    self_unsupported_max = 0.0
    forced_none_max = 0.0
    for target_index in range(weights.shape[0]):
        w = weights[target_index]
        s_sem = sem[target_index]
        s_self = self_sup[target_index]
        if (~s_sem).any():
            sem_unsupported_max = max(sem_unsupported_max, float(np.abs(w[~s_sem, 0]).max()))
        if (~s_self).any():
            self_unsupported_max = max(self_unsupported_max, float(np.abs(w[~s_self, 1]).max()))
        forced = ~(s_sem | s_self)
        if forced.any():
            forced_none_max = max(
                forced_none_max,
                float(np.abs(w[forced] - np.array([0.0, 0.0, 1.0])).max()),
            )
    passed = bool(
        finite
        and nonnegative
        and max_sum_error <= tol
        and sem_unsupported_max <= tol
        and self_unsupported_max <= tol
        and forced_none_max <= tol
    )
    return {
        "finite": finite,
        "nonnegative": nonnegative,
        "max_row_sum_error": max_sum_error,
        "semantic_unsupported_max_abs_weight": sem_unsupported_max,
        "same_node_unsupported_max_abs_weight": self_unsupported_max,
        "forced_none_max_abs_error": forced_none_max,
        "passed": passed,
        "tol": float(tol),
    }


def recompute_weighted_alpha(
    route_weights: np.ndarray,
    effective_alpha: np.ndarray,
) -> np.ndarray:
    route = np.asarray(route_weights, dtype=np.float64)[:4]
    alpha = np.asarray(effective_alpha, dtype=np.float64)
    result = np.zeros((4, route.shape[1], 4), dtype=np.float64)
    for context_index in range(4):
        relation_index = PRIVATE_CONTEXT_RELATION_INDEX[context_index]
        result[context_index] = route[context_index] @ alpha[relation_index]
    return result


def total_variation(
    private_weights: np.ndarray,
    collaborative_weights: np.ndarray,
    *,
    tol: float = 1.0e-5,
) -> np.ndarray:
    private = np.asarray(private_weights, dtype=np.float64)
    collaborative = np.asarray(collaborative_weights, dtype=np.float64)
    if private.shape != collaborative.shape or private.shape[-1] != 4:
        raise ValueError("private/collaborative weight shapes must match with last dim 4")
    tv = 0.5 * np.abs(collaborative - private).sum(axis=-1)
    if np.any(tv < -tol) or np.any(tv > 1.0 + tol):
        raise ValueError("TV outside [0,1] beyond float32 tolerance")
    return np.clip(tv, 0.0, 1.0)


def describe_values(
    values: Any,
    *,
    quantile_method: str = "linear",
    tukey_iqr_factor: float = 1.5,
    std_node_ddof: int = 1,
) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    n = int(array.size)
    if n == 0:
        return {
            "n": 0,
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
    if not bool(np.isfinite(array).all()):
        raise ValueError("non-finite values in describe_values")
    q05, q25, median, q75, q95 = np.quantile(
        array, [0.05, 0.25, 0.5, 0.75, 0.95], method=quantile_method
    )
    iqr = float(q75 - q25)
    low_bound = float(q25) - float(tukey_iqr_factor) * iqr
    high_bound = float(q75) + float(tukey_iqr_factor) * iqr
    low_candidates = array[array >= low_bound]
    high_candidates = array[array <= high_bound]
    return {
        "n": n,
        "mean": float(array.mean()),
        "std_node": float(array.std(ddof=std_node_ddof)) if n > 1 else None,
        "min": float(array.min()),
        "q05": float(q05),
        "q25": float(q25),
        "median": float(median),
        "q75": float(q75),
        "q95": float(q95),
        "max": float(array.max()),
        "whisker_low": float(low_candidates.min()) if low_candidates.size else None,
        "whisker_high": float(high_candidates.max()) if high_candidates.size else None,
        "outlier_low_count": int((array < low_bound).sum()),
        "outlier_high_count": int((array > high_bound).sum()),
    }


def aggregate_seed_values(
    values_by_seed: dict[int, Any] | Sequence[tuple[int, Any]],
    *,
    ddof: int = 1,
) -> dict[str, Any]:
    items = list(values_by_seed.items()) if isinstance(values_by_seed, dict) else list(values_by_seed)
    clean: list[tuple[int, float]] = []
    for seed, value in items:
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            clean.append((int(seed), number))
    clean.sort(key=lambda item: item[0])
    n_seeds = len(clean)
    if n_seeds == 0:
        return {"n_seeds": 0, "mean_seed": None, "std_seed": None}
    values = np.asarray([value for _, value in clean], dtype=np.float64)
    return {
        "n_seeds": n_seeds,
        "mean_seed": float(values.mean()),
        "std_seed": float(values.std(ddof=ddof)) if n_seeds > 1 else None,
    }


def recompute_scope_masks(record: dict[str, Any]) -> dict[str, Any]:
    """Recompute every analysis scope from a node record only."""
    context_names = [str(value) for value in record["context_names"].tolist()]
    context_index = {name: index for index, name in enumerate(context_names)}
    support = np.asarray(record["support"], dtype=bool)
    cross_nonzero = np.asarray(record["cross_nonzero"], dtype=bool)
    late_sem = np.asarray(record["late_support_sem"], dtype=bool)
    late_self = np.asarray(record["late_support_self"], dtype=bool)
    n = support.shape[1]
    all_validation = np.ones(n, dtype=bool)
    physical_indices = [
        context_index[name] for name in ("T-P", "V-P", "T-C", "V-C") if name in context_index
    ]
    physical_support = np.ones(n, dtype=bool)
    for index in physical_indices:
        physical_support = physical_support & support[index]
    text_semantic_support = support[context_index["T-S"]]
    visual_semantic_support = support[context_index["V-S"]]
    common_supported = (
        physical_support & text_semantic_support & visual_semantic_support
    )
    context_supported = {
        name: support[context_index[name]] for name in PRIVATE_CONTEXT_NAMES
    }
    physical_supported = {}
    cross_active = {}
    for target_index, target in enumerate(TARGET_MODALITIES):
        private_index = context_index[
            "T-P" if target == "text" else "V-P"
        ]
        collab_index = context_index[
            "T-C" if target == "text" else "V-C"
        ]
        support_pair = support[private_index] & support[collab_index]
        physical_supported[target] = support_pair
        cross_active[target] = support_pair & cross_nonzero[target_index]
    both_sources = {
        target: late_sem[target_index] & late_self[target_index]
        for target_index, target in enumerate(TARGET_MODALITIES)
    }
    return {
        "all_validation": all_validation,
        "common_supported_validation": common_supported,
        "context_supported_validation": context_supported,
        "physical_support": physical_support,
        "physical_supported_validation": physical_supported,
        "cross_active_validation": cross_active,
        "both_sources_available_validation": both_sources,
        "text_semantic_support": text_semantic_support,
        "visual_semantic_support": visual_semantic_support,
        "late_support_sem": late_sem,
        "late_support_self": late_self,
    }


def validate_node_record(record: dict[str, Any], *, tol: float = 1.0e-5) -> dict[str, Any]:
    """Independent structural/value validation from a node record only."""
    n = int(record["node_id"].shape[0])
    checks: dict[str, Any] = {}
    node_id = np.asarray(record["node_id"])
    checks["node_id_unique"] = bool(node_id.shape == (n,) and np.unique(node_id).size == n)
    checks["node_id_nonnegative"] = bool(node_id.size == 0 or int(node_id.min()) >= 0)
    expected_shapes = {
        "theta": (4, 4),
        "effective_alpha": (2, 4, 4),
        "order_available": (2, 4),
        "route_weights": (6, n, 4),
        "top_ids": (6, n, 2),
        "support": (6, n),
        "cross_nonzero": (2, n),
        "weighted_alpha": (4, n, 4),
        "weighted_alpha_available": (4, 4),
        "late_source_weights": (2, n, 3),
        "late_support_sem": (2, n),
        "late_support_self": (2, n),
    }
    checks["shapes_ok"] = all(
        tuple(record[key].shape) == shape for key, shape in expected_shapes.items()
    )
    if not checks["shapes_ok"]:
        return {"passed": False, "checks": checks}
    checks["context_names_ok"] = [str(v) for v in record["context_names"].tolist()] == list(CONTEXT_NAMES)
    checks["source_names_ok"] = [str(v) for v in record["source_names"].tolist()] == list(SOURCE_NAMES)
    checks["target_modalities_ok"] = [str(v) for v in record["target_modalities"].tolist()] == list(TARGET_MODALITIES)
    route_validation = validate_route_weights(record["route_weights"], record["top_ids"], tol=tol)
    checks["route_weights"] = route_validation
    late_validation = validate_late_weights(
        record["late_source_weights"],
        record["late_support_sem"],
        record["late_support_self"],
        tol=tol,
    )
    checks["late_weights"] = late_validation
    # Physical supports must be identical across the four physical contexts.
    context_index = {name: index for index, name in enumerate(CONTEXT_NAMES)}
    support = np.asarray(record["support"], dtype=bool)
    phys_ref = support[context_index["T-P"]]
    checks["physical_support_consistent"] = bool(
        all(
            np.array_equal(phys_ref, support[context_index[name]])
            for name in ("V-P", "T-C", "V-C")
        )
    )
    # Alpha formula and order masking.
    theta = np.asarray(record["theta"], dtype=np.float64)
    alpha = np.asarray(record["effective_alpha"], dtype=np.float64)
    expected_alpha = compute_effective_alpha(torch.from_numpy(theta.astype(np.float32)), eps=1.0e-8).astype(np.float64)
    alpha_max_diff = float(np.abs(alpha - expected_alpha).max())
    checks["alpha_max_abs_diff_vs_formula"] = alpha_max_diff
    checks["alpha_formula_ok"] = bool(alpha_max_diff <= 1.0e-6)
    expected_available = np.asarray(ORDER_AVAILABLE, dtype=bool)
    checks["order_available_ok"] = bool(np.array_equal(record["order_available"], expected_available))
    checks["semantic_high_orders_masked_zero"] = bool(
        np.allclose(alpha[1, :, 2:4], 0.0, atol=1.0e-12)
    )
    # Weighted alpha recomputation.
    recomputed = recompute_weighted_alpha(record["route_weights"], record["effective_alpha"])
    weighted = np.asarray(record["weighted_alpha"], dtype=np.float64)
    weighted_max_diff = float(np.abs(recomputed - weighted).max()) if weighted.size else 0.0
    checks["weighted_alpha_max_abs_diff"] = weighted_max_diff
    checks["weighted_alpha_ok"] = bool(weighted_max_diff <= 5.0e-6)
    checks["weighted_alpha_finite"] = bool(np.isfinite(weighted).all())
    checks["weighted_alpha_available_ok"] = bool(
        np.array_equal(
            record["weighted_alpha_available"],
            np.asarray(
                [
                    list(ORDER_AVAILABLE[PRIVATE_CONTEXT_RELATION_INDEX[c]]) for c in range(4)
                ],
                dtype=bool,
            ),
        )
    )
    checks["passed"] = bool(
        checks["node_id_unique"]
        and checks["node_id_nonnegative"]
        and checks["shapes_ok"]
        and checks["context_names_ok"]
        and checks["source_names_ok"]
        and checks["target_modalities_ok"]
        and route_validation["passed"]
        and late_validation["passed"]
        and checks["physical_support_consistent"]
        and checks["alpha_formula_ok"]
        and checks["order_available_ok"]
        and checks["semantic_high_orders_masked_zero"]
        and checks["weighted_alpha_ok"]
        and checks["weighted_alpha_finite"]
        and checks["weighted_alpha_available_ok"]
    )
    return {"passed": checks["passed"], "checks": checks}


def load_node_record(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as payload:
        record = {key: payload[key] for key in payload.files}
    return record


# ---------------------------------------------------------------------------
# Resume helpers
# ---------------------------------------------------------------------------


class ProtocolConflictError(RuntimeError):
    """Existing run artifacts were produced under a different protocol/model."""


def inspect_unit_status(
    run_dir: str | Path,
    *,
    expected_protocol_hash: str,
    expected_checkpoint_sha256: str,
    node_records_path: str | Path,
    expected_node_records_sha256: str | None = None,
) -> str:
    """Return complete / incomplete / missing; refuse protocol or checkpoint mismatch."""
    directory = Path(run_dir)
    result_path = directory / "result.json"
    node_path = Path(node_records_path)
    if not result_path.is_file():
        return "missing"
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except Exception:
        return "incomplete"
    if not isinstance(result, dict):
        return "incomplete"
    status = result.get("status")
    protocol_hash = result.get("protocol_hash")
    checkpoint_sha256 = result.get("checkpoint_sha256")
    if checkpoint_sha256 is None and isinstance(result.get("checkpoint"), dict):
        checkpoint_sha256 = result["checkpoint"].get("checkpoint_sha256")
    if status != "complete":
        if protocol_hash not in (None, expected_protocol_hash):
            raise ProtocolConflictError(
                f"existing run at {result_path} has protocol_hash "
                f"{protocol_hash!r}, expected {expected_protocol_hash!r}"
            )
        if checkpoint_sha256 not in (None, expected_checkpoint_sha256):
            raise ProtocolConflictError(
                f"existing run at {result_path} has checkpoint_sha256 "
                f"{checkpoint_sha256!r}, expected {expected_checkpoint_sha256!r}"
            )
        return "incomplete"
    if protocol_hash != expected_protocol_hash:
        raise ProtocolConflictError(
            f"existing run at {result_path} has protocol_hash "
            f"{protocol_hash!r}, expected {expected_protocol_hash!r}"
        )
    if checkpoint_sha256 != expected_checkpoint_sha256:
        raise ProtocolConflictError(
            f"existing run at {result_path} has checkpoint_sha256 "
            f"{checkpoint_sha256!r}, expected {expected_checkpoint_sha256!r}"
        )
    if not node_path.is_file():
        return "incomplete"
    actual_sha = sha256_file(node_path)
    if result.get("node_records_sha256") != actual_sha:
        return "incomplete"
    if expected_node_records_sha256 is not None and actual_sha != expected_node_records_sha256:
        raise ProtocolConflictError(
            "existing node_records file hash differs from expected archive hash"
        )
    return "complete"
