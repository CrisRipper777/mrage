"""Shared utilities for the independent MRAGE Figure 1 empirical motivation study.

This module deliberately does not modify or call the formal MRAGE encoder,
training loop, or Test evaluation pipeline.  It only loads the existing data,
the frozen V7B.1 semantic graph cache, builds fixed propagation bases and fixed
filter responses, and trains lightweight validation-only linear probes.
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
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import f1_score
from torch_geometric.utils import remove_self_loops

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in os.sys.path:
    os.sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_mag_data
from src.data.semantic_graph import load_semantic_graph
from src.data.semantic_graph_manager import ensure_semantic_graph_cache
from src.models.ops.graph_ops import chunked_weighted_spmm


DATASETS: tuple[str, ...] = ("Movies", "Toys", "Grocery", "Reddit-S", "ele-fashion")
DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44)
SPLIT_SEED = 42

# Canonical experiment definitions (mirrored in config.yaml).
CONTEXT_SPECS: tuple[dict[str, str], ...] = (
    {"context": "T-P", "modality": "text", "relation": "physical", "operator_key": "physical"},
    {"context": "T-S", "modality": "text", "relation": "semantic", "operator_key": "text_semantic"},
    {"context": "V-P", "modality": "visual", "relation": "physical", "operator_key": "physical"},
    {"context": "V-S", "modality": "visual", "relation": "semantic", "operator_key": "visual_semantic"},
)
FILTER_SPECS: tuple[dict[str, Any], ...] = (
    {"filter_id": "F1", "filter_name": "Self", "coefficients": (1.0, 0.0, 0.0, 0.0)},
    {"filter_id": "F2", "filter_name": "Smooth", "coefficients": (0.5, 0.5, 0.0, 0.0)},
    {"filter_id": "F3", "filter_name": "Difference", "coefficients": (0.5, -0.5, 0.0, 0.0)},
    {
        "filter_id": "F4",
        "filter_name": "Multi-hop",
        "coefficients": (0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    },
)
FILTER_IDS: tuple[str, ...] = tuple(spec["filter_id"] for spec in FILTER_SPECS)
FILTER_NAMES: tuple[str, ...] = tuple(spec["filter_name"] for spec in FILTER_SPECS)
CONTEXT_NAMES: tuple[str, ...] = tuple(spec["context"] for spec in CONTEXT_SPECS)
CROSS_TARGETS: tuple[str, ...] = ("text", "visual")
CROSS_SETTINGS: tuple[str, ...] = ("intra", "same_node", "neighborhood")
SUPPORT_NAMES: tuple[str, ...] = ("physical", "text_semantic", "visual_semantic")
A_EVAL_SCOPES: tuple[str, ...] = ("all_validation", "common_supported_validation")
B_EVAL_SCOPES: tuple[str, ...] = ("all_validation", "physical_supported_validation")
OTHER_MODALITY = {"text": "visual", "visual": "text"}

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "experiments/mrage_figure1_empirical/config.yaml"
DEFAULT_EXPERIMENT_DIR = PROJECT_ROOT / "experiments/mrage_figure1_empirical"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs/mrage_figure1_empirical"
DEFAULT_CACHE_ROOT = "/hdd1/DataInHere/YHF/mrage/artifacts/semantic_graphs"


def _default_experiment_config() -> dict[str, Any]:
    data_root = os.environ.get("MRAGE_DATA_ROOT", "/hdd1/DataInHere/YHF/data")
    split_root = os.environ.get("MRAGE_SPLIT_ROOT", f"{data_root}/MAGB_split")
    cache_root = os.environ.get("MRAGE_SEMANTIC_CACHE_ROOT", DEFAULT_CACHE_ROOT)
    return {
        "protocol_version": "figure1_empirical_v1",
        "experiment": "mrage_figure1_empirical",
        "datasets": list(DATASETS),
        "training_seeds": list(DEFAULT_SEEDS),
        "split_seed": SPLIT_SEED,
        "paths": {
            "data_root": data_root,
            "split_root": split_root,
            "semantic_cache_root": cache_root,
        },
        "semantic_graph": {
            "mode": "existing",
            "knn_k": 8,
            "faiss_seed": 2026,
            "faiss_threads": 8,
            "validate": True,
        },
        "propagation": {
            "max_order": 3,
            "chunk_size": 32768,
            "contexts": [dict(item) for item in CONTEXT_SPECS],
        },
        "filters": [
            {
                "filter_id": item["filter_id"],
                "filter_name": item["filter_name"],
                "coefficients": list(item["coefficients"]),
            }
            for item in FILTER_SPECS
        ],
        "normalization": {
            "b0": "node-wise_layer_norm_no_affine",
            "layer_norm_eps": 1.0e-5,
            "filtered_feature_standardization": "feature_wise_zscore_train_nodes_only",
            "standardization_eps": 1.0e-6,
            "standardization_dtype": "float32",
            "zero_aux_block_preserved_exactly_zero": True,
        },
        "probe": {
            "model": "single_layer_linear",
            "optimizer": "adamw",
            "lr": 0.01,
            "weight_decay": 0.0001,
            "epochs": 2000,
            "full_batch": True,
            "loss": "cross_entropy",
            "dropout": 0.0,
            "label_smoothing": 0.0,
            "checkpoint_selection": "final_epoch",
            "evaluation": "validation_only",
            "test_evaluation": "disabled",
            "init_policy": "seeded_cpu_linear_init_shared_across_same_shape_candidates",
        },
        "cross_modal": {
            "target_response": "smooth_physical",
            "targets": list(CROSS_TARGETS),
            "settings": list(CROSS_SETTINGS),
        },
        "evaluation": {
            "experiment_a_scopes": list(A_EVAL_SCOPES),
            "experiment_b_scopes": list(B_EVAL_SCOPES),
            "primary_scope_a": "common_supported_validation",
            "primary_scope_b": "physical_supported_validation",
            "macro_f1_zero_division": 0,
            "macro_f1_label_set": "dataset_cfg_nc_macro_f1_labels_if_present_else_all_classes",
            "std_ddof": 1,
            "pooling": "equal_weight_across_datasets_after_seed_mean",
            "test_evaluation_count_expected": 0,
        },
        "pilot_configuration_changes": [
            {
                "parameter": "probe.epochs",
                "original": 200,
                "final": 2000,
                "reason": (
                    "Grocery seed42 pilot showed clear underfitting at 200 epochs "
                    "(training loss/accuracy still changing rapidly); unified epoch count "
                    "raised based only on training convergence, not validation ranking; "
                    "learning rate stayed 0.01."
                ),
            }
        ],
    }


def load_experiment_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> DictConfig:
    """Load and resolve the frozen experiment configuration."""
    base = OmegaConf.create(_default_experiment_config())
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if path.is_file():
        loaded = OmegaConf.load(path)
        cfg = OmegaConf.merge(base, loaded)
    else:
        cfg = base
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.create(overrides))
    OmegaConf.resolve(cfg)
    return cfg


def experiment_protocol_dict(cfg: DictConfig) -> dict[str, Any]:
    """Configuration subset bound to every run's protocol fingerprint."""
    resolved = OmegaConf.to_container(cfg, resolve=True)
    return {
        "protocol_version": resolved["protocol_version"],
        "datasets": resolved["datasets"],
        "training_seeds": resolved["training_seeds"],
        "split_seed": resolved["split_seed"],
        "semantic_graph": {
            key: resolved["semantic_graph"][key]
            for key in ("mode", "knn_k", "faiss_seed", "faiss_threads")
        },
        "propagation": {
            "max_order": resolved["propagation"]["max_order"],
            "chunk_size": resolved["propagation"]["chunk_size"],
            "contexts": resolved["propagation"]["contexts"],
        },
        "filters": resolved["filters"],
        "normalization": resolved["normalization"],
        "probe": resolved["probe"],
        "cross_modal": resolved["cross_modal"],
        "evaluation": resolved["evaluation"],
    }


def experiment_protocol_hash(cfg: DictConfig) -> str:
    return sha256_json(experiment_protocol_dict(cfg))


DATASET_IDENTITY_KEYS = (
    "split_sha256",
    "feature_fingerprint",
    "physical_edge_fingerprint",
    "semantic_cache_identity_fingerprint",
    "macro_f1_labels",
)


def run_protocol_hash(cfg: DictConfig, dataset_identity: dict[str, Any], run_spec: dict[str, Any]) -> str:
    payload = {
        "experiment_protocol_hash": experiment_protocol_hash(cfg),
        "dataset_identity": {key: dataset_identity.get(key) for key in DATASET_IDENTITY_KEYS},
        "run_spec": run_spec,
    }
    return sha256_json(payload)


# ---------------------------------------------------------------------------
# Small IO / hashing helpers
# ---------------------------------------------------------------------------


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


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
            clean = {}
            for key in fieldnames:
                value = row.get(key, "")
                if value is None:
                    clean[key] = ""
                elif isinstance(value, float):
                    if math.isfinite(value):
                        clean[key] = value
                    else:
                        clean[key] = ""
                else:
                    clean[key] = value
            writer.writerow(clean)


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_model": None,
    }
    if torch.cuda.is_available():
        try:
            info["gpu_model"] = torch.cuda.get_device_name(0)
        except Exception:  # pragma: no cover - diagnostic only
            info["gpu_model"] = None
    return info


# ---------------------------------------------------------------------------
# Data loading and graph operators
# ---------------------------------------------------------------------------


@dataclass
class GraphOperator:
    name: str
    edge_index: torch.Tensor  # [2, E] long, CPU
    weight: torch.Tensor  # [E] float32, CPU
    support: torch.Tensor  # [N] bool, CPU


@dataclass
class DatasetBundle:
    name: str
    cfg: Any
    data: Any
    operators: dict[str, GraphOperator]
    train_idx: torch.Tensor
    val_idx: torch.Tensor
    labels_val: torch.Tensor
    eval_masks: dict[str, torch.Tensor]
    macro_f1_labels: list[int]
    stats: dict[str, Any]
    identity: dict[str, Any]
    semantic_cache_info: dict[str, Any] = field(default_factory=dict)


def compose_dataset_config(dataset: str, cfg: DictConfig) -> DictConfig:
    """Compose the existing Hydra dataset config and point it at frozen paths."""
    split_seed = int(cfg.split_seed)
    with initialize_config_dir(version_base=None, config_dir=str(PROJECT_ROOT / "configs")):
        ds_cfg = compose(
            config_name="config",
            overrides=[f"dataset={dataset}", "task=nc", "model=mlp", f"seed={split_seed}", "num_runs=1"],
        )
    ds_cfg.paths.data_root = str(cfg.paths.data_root)
    ds_cfg.paths.split_root = str(cfg.paths.split_root)
    ds_cfg.dataset_split_seed = split_seed
    # The independent probe study never evaluates Test.
    ds_cfg.task.evaluate_test = False
    ds_cfg.task.mask_test_labels = True
    ds_cfg.semantic_graph.mode = str(cfg.semantic_graph.mode)
    ds_cfg.semantic_graph.cache_dir = str(cfg.paths.semantic_cache_root)
    ds_cfg.semantic_graph.knn_k = int(cfg.semantic_graph.knn_k)
    ds_cfg.semantic_graph.faiss_seed = int(cfg.semantic_graph.faiss_seed)
    ds_cfg.semantic_graph.faiss_threads = int(cfg.semantic_graph.faiss_threads)
    ds_cfg.semantic_graph.validate = bool(cfg.semantic_graph.validate)
    return ds_cfg


def build_physical_operator(edge_index: torch.Tensor, num_nodes: int) -> GraphOperator:
    """Reproduce ``Model._physical_operator`` exactly (symmetric normalization)."""
    edges = torch.as_tensor(edge_index, dtype=torch.long)
    if edges.ndim != 2 or edges.size(0) != 2:
        raise ValueError("physical edge_index must have shape [2, E]")
    edges = edges.cpu().contiguous()
    edges, _ = remove_self_loops(edges)
    edges = edges.contiguous()
    degree = torch.zeros(int(num_nodes), dtype=torch.float32)
    if edges.numel():
        degree.index_add_(0, edges[1], torch.ones(edges.size(1), dtype=torch.float32))
    inv_sqrt = degree.clamp_min(1.0).rsqrt()
    weight = inv_sqrt[edges[0]] * inv_sqrt[edges[1]]
    support = degree > 0
    return GraphOperator("physical", edges, weight.contiguous(), support)


def expected_semantic_weights(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """V7B.1 semantic operator row normalization: 1 / in_degree(dst)."""
    edges = torch.as_tensor(edge_index, dtype=torch.long)
    degree = torch.zeros(int(num_nodes), dtype=torch.float32)
    if edges.numel():
        degree.index_add_(0, edges[1], torch.ones(edges.size(1), dtype=torch.float32))
    return degree[edges[1]].clamp_min(1.0).reciprocal()


def build_semantic_operator(
    name: str,
    edge_index: torch.Tensor,
    weight: torch.Tensor,
    num_nodes: int,
) -> GraphOperator:
    edges = torch.as_tensor(edge_index, dtype=torch.long).cpu().contiguous()
    weights = torch.as_tensor(weight, dtype=torch.float32).cpu().contiguous()
    if edges.ndim != 2 or edges.size(0) != 2:
        raise ValueError(f"{name} edge_index must have shape [2, E]")
    if weights.numel() != edges.size(1):
        raise ValueError(f"{name} edge/weight length mismatch")
    if not bool(torch.isfinite(weights).all()):
        raise ValueError(f"{name} operator contains non-finite weights")
    if edges.numel() and (int(edges.min()) < 0 or int(edges.max()) >= int(num_nodes)):
        raise ValueError(f"{name} operator references out-of-range node IDs")
    expected = expected_semantic_weights(edges, num_nodes)
    if not torch.equal(weights, expected):
        raise ValueError(f"{name} weights do not match V7B.1 row normalization")
    support = torch.zeros(int(num_nodes), dtype=torch.bool)
    if edges.numel():
        support[edges[1]] = True
    return GraphOperator(name, edges, weights, support)


def _macro_f1_labels(ds_cfg: Any, num_classes: int) -> list[int]:
    raw = ds_cfg.dataset.get("nc_macro_f1_labels", None)
    if raw is None:
        return list(range(int(num_classes)))
    labels = [int(value) for value in raw]
    if any(value < 0 or value >= int(num_classes) for value in labels):
        raise ValueError("dataset nc_macro_f1_labels contains out-of-range class IDs")
    return labels


def load_dataset_bundle(dataset: str, cfg: DictConfig) -> DatasetBundle:
    """Load features, official split, and validated existing semantic cache."""
    ds_cfg = compose_dataset_config(dataset, cfg)
    data = load_mag_data(ds_cfg, "nc", int(cfg.split_seed))
    if data.x_t is None or data.x_i is None:
        raise ValueError(f"{dataset}: Text/Visual pre-extracted features are required")
    num_nodes = int(data.num_nodes)
    if data.x_t.size(0) != num_nodes or data.x_i.size(0) != num_nodes:
        raise ValueError(f"{dataset}: feature rows do not match node count")

    cache = ensure_semantic_graph_cache(
        dataset=str(data.name),
        task="nc",
        text_features=data.x_t,
        visual_features=data.x_i,
        physical_edge_index=data.edge_index,
        config=ds_cfg.semantic_graph,
        project_root=PROJECT_ROOT,
    )
    if not bool(cache.cache_hit):
        raise RuntimeError(f"{dataset}: semantic cache mode=existing unexpectedly rebuilt")
    graph = load_semantic_graph(
        cache.path,
        expected_dataset=str(data.name),
        expected_identity=cache.identity,
        expected_identity_fingerprint=cache.identity_fingerprint,
        validate=True,
    )
    semantic_ops = graph["operators"]
    operators = {
        "physical": build_physical_operator(data.edge_index, num_nodes),
        "text_semantic": build_semantic_operator(
            "text_semantic",
            semantic_ops["text"]["edge_index"],
            semantic_ops["text"]["weight"],
            num_nodes,
        ),
        "visual_semantic": build_semantic_operator(
            "visual_semantic",
            semantic_ops["visual"]["edge_index"],
            semantic_ops["visual"]["weight"],
            num_nodes,
        ),
    }

    labels = data.y.long()
    num_classes = int(data.num_classes)
    raw_train_idx = data.train_idx.long()
    val_idx = data.val_idx.long()
    train_labels = labels[raw_train_idx]
    legal_train = (train_labels >= 0) & (train_labels < num_classes)
    train_idx = raw_train_idx[legal_train].contiguous()
    labels_val = labels[val_idx].long()
    valid_val = (labels_val >= 0) & (labels_val < num_classes)

    support_val = {name: operator.support[val_idx] for name, operator in operators.items()}
    all_validation = valid_val
    common_supported_validation = (
        valid_val
        & support_val["physical"]
        & support_val["text_semantic"]
        & support_val["visual_semantic"]
    )
    physical_supported_validation = valid_val & support_val["physical"]
    eval_masks = {
        "all_validation": all_validation.contiguous(),
        "common_supported_validation": common_supported_validation.contiguous(),
        "physical_supported_validation": physical_supported_validation.contiguous(),
    }

    macro_labels = _macro_f1_labels(ds_cfg, num_classes)
    n_val = int(val_idx.numel())
    n_valid_val = int(all_validation.sum().item())
    stats: dict[str, Any] = {
        "dataset": dataset,
        "num_nodes": num_nodes,
        "num_edges_physical": int(operators["physical"].edge_index.size(1)),
        "num_edges_text_semantic": int(operators["text_semantic"].edge_index.size(1)),
        "num_edges_visual_semantic": int(operators["visual_semantic"].edge_index.size(1)),
        "num_undirected_edges_physical": int(operators["physical"].edge_index.size(1) // 2),
        "num_undirected_edges_text_semantic": int(operators["text_semantic"].edge_index.size(1) // 2),
        "num_undirected_edges_visual_semantic": int(
            operators["visual_semantic"].edge_index.size(1) // 2
        ),
        "text_dim": int(data.x_t.size(1)),
        "visual_dim": int(data.x_i.size(1)),
        "num_classes": num_classes,
        "macro_f1_labels": json.dumps(macro_labels, separators=(",", ":")),
        "n_train": int(train_idx.numel()),
        "n_validation": n_val,
        "n_valid_validation": n_valid_val,
        "n_physical_supported_nodes": int(operators["physical"].support.sum().item()),
        "n_text_semantic_supported_nodes": int(operators["text_semantic"].support.sum().item()),
        "n_visual_semantic_supported_nodes": int(operators["visual_semantic"].support.sum().item()),
        "n_physical_supported_validation": int(physical_supported_validation.sum().item()),
        "n_text_semantic_supported_validation": int(support_val["text_semantic"].sum().item()),
        "n_visual_semantic_supported_validation": int(support_val["visual_semantic"].sum().item()),
        "n_common_supported_validation": int(common_supported_validation.sum().item()),
        "physical_support_ratio": (
            float(physical_supported_validation.sum().item()) / n_val if n_val else None
        ),
        "common_support_ratio": (
            float(common_supported_validation.sum().item()) / n_val if n_val else None
        ),
    }

    split_sha = data.info.get("nc_split_sha256") or data.info.get("node_split_sha256")
    split_path = data.info.get("nc_split_path") or data.info.get("node_split_path")
    identity: dict[str, Any] = {
        "dataset": dataset,
        "split_seed": int(cfg.split_seed),
        "split_sha256": split_sha,
        "split_path": split_path,
        "official_fixed_split": bool(data.info.get("official_fixed_split", False)),
        "feature_fingerprint": cache.identity.get("feature_fingerprint"),
        "node_order_fingerprint": cache.identity.get("node_order_fingerprint"),
        "physical_edge_fingerprint": cache.identity.get("physical_edge_fingerprint"),
        "semantic_rule_version": cache.identity.get("rule_version"),
        "semantic_v7b_rule_version": cache.identity.get("v7b_rule_version"),
        "semantic_knn_k": cache.identity.get("knn_k"),
        "semantic_cache_identity_fingerprint": cache.identity_fingerprint,
        "semantic_cache_path": str(cache.path),
        "semantic_candidate_fingerprint": cache.metadata.get("candidate_fingerprint"),
        "semantic_v7b_fingerprint": cache.metadata.get("v7b_fingerprint"),
        "semantic_feature_fingerprint": cache.metadata.get("feature_fingerprint"),
        "semantic_cache_hit": bool(cache.cache_hit),
        "macro_f1_labels": macro_labels,
        "text_shape": [int(size) for size in data.x_t.shape],
        "visual_shape": [int(size) for size in data.x_i.shape],
    }
    cache_info = {
        "path": str(cache.path),
        "cache_hit": bool(cache.cache_hit),
        "identity_fingerprint": cache.identity_fingerprint,
        "candidate_fingerprint": cache.metadata.get("candidate_fingerprint"),
        "v7b_fingerprint": cache.metadata.get("v7b_fingerprint"),
        "feature_fingerprint": cache.metadata.get("feature_fingerprint"),
    }
    return DatasetBundle(
        name=dataset,
        cfg=ds_cfg,
        data=data,
        operators=operators,
        train_idx=train_idx,
        val_idx=val_idx,
        labels_val=labels_val,
        eval_masks=eval_masks,
        macro_f1_labels=macro_labels,
        stats=stats,
        identity=identity,
        semantic_cache_info=cache_info,
    )


# ---------------------------------------------------------------------------
# Propagation bases, filters, normalization
# ---------------------------------------------------------------------------


def layer_norm_features(x: torch.Tensor, eps: float = 1.0e-5) -> torch.Tensor:
    """Node-wise LayerNorm over the feature dimension without affine parameters."""
    value = x.float()
    if not bool(torch.isfinite(value).all()):
        raise ValueError("input features contain NaN or Inf")
    return F.layer_norm(value, (value.size(-1),), weight=None, bias=None, eps=float(eps))


@torch.no_grad()
def build_propagation_basis(
    raw_features: torch.Tensor,
    operator: GraphOperator,
    *,
    max_order: int = 3,
    layer_norm_eps: float = 1.0e-5,
    chunk_size: int = 32768,
    device: torch.device | str = "cpu",
) -> list[torch.Tensor]:
    """Return [B0, B1, ..., B_max_order] on ``device`` following MRAGE masking."""
    device = torch.device(device)
    features = raw_features.to(device=device, dtype=torch.float32)
    support = operator.support.to(device=device)
    edges = operator.edge_index.to(device=device)
    weight = operator.weight.to(device=device, dtype=torch.float32)
    basis = [layer_norm_features(features, eps=layer_norm_eps)]
    for _ in range(int(max_order)):
        propagated = chunked_weighted_spmm(basis[-1], edges, weight, int(chunk_size))
        propagated = propagated * support.to(propagated.dtype).unsqueeze(-1)
        basis.append(propagated)
    for value in basis:
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError("non-finite propagation basis")
    return basis


def apply_filter(basis: Sequence[torch.Tensor], coefficients: Sequence[float]) -> torch.Tensor:
    """Fixed linear filter over 0..3 hop bases."""
    coeffs = [float(value) for value in coefficients]
    if len(coeffs) != 4:
        raise ValueError("filter coefficients must have length 4")
    if len(basis) < 4:
        raise ValueError("filter requires propagation bases B0..B3")
    if not all(math.isfinite(value) for value in coeffs):
        raise ValueError("filter coefficients must be finite")
    output = None
    for order, coefficient in enumerate(coeffs):
        term = coefficient * basis[order]
        output = term if output is None else output + term
    assert output is not None
    if not bool(torch.isfinite(output).all()):
        raise FloatingPointError("non-finite filter output")
    return output


def fit_feature_standardizer(
    features: torch.Tensor,
    train_idx: torch.Tensor,
    eps: float = 1.0e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Feature-wise mean and std fitted on Training nodes only."""
    indices = train_idx.to(features.device)
    selected = features.index_select(0, indices).float()
    if selected.numel() == 0:
        raise ValueError("cannot fit feature standardization without training nodes")
    mean = selected.mean(dim=0)
    variance = selected.var(dim=0, unbiased=False)
    denom = torch.sqrt(variance + float(eps))
    if not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(denom).all()):
        raise FloatingPointError("non-finite standardization statistics")
    if bool((denom <= 0).any()):
        raise FloatingPointError("non-positive standardization denominator")
    return mean, denom


def apply_feature_standardizer(
    features: torch.Tensor,
    mean: torch.Tensor,
    denom: torch.Tensor,
) -> torch.Tensor:
    standardized = (features.float() - mean) / denom
    if not bool(torch.isfinite(standardized).all()):
        raise FloatingPointError("non-finite standardized features")
    return standardized


def standardize_features(
    features: torch.Tensor,
    train_idx: torch.Tensor,
    eps: float = 1.0e-6,
    return_stats: bool = False,
):
    mean, denom = fit_feature_standardizer(features, train_idx, eps=eps)
    standardized = apply_feature_standardizer(features, mean, denom)
    stats = {"mean": mean.detach(), "denom": denom.detach(), "eps": float(eps)}
    return (standardized, stats) if return_stats else standardized


def feature_signature(
    standardized: torch.Tensor,
    train_idx: torch.Tensor,
    stats: dict[str, Any],
) -> str:
    """Compact deterministic signature for provenance/diagnostics."""
    chunks: list[np.ndarray] = []
    for key in ("mean", "denom"):
        value = stats[key].detach().float().cpu().contiguous().numpy()
        chunks.append(value.tobytes())
    indices = train_idx.detach().cpu()
    sample_indices = torch.cat(
        (
            indices[: min(4, indices.numel())],
            indices[-min(2, indices.numel()) :],
            torch.arange(min(2, standardized.size(0))),
        )
    )
    sample = standardized.index_select(0, sample_indices.to(standardized.device))
    chunks.append(sample.detach().float().cpu().contiguous().numpy().tobytes())
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


def other_modality(modality: str) -> str:
    if modality not in OTHER_MODALITY:
        raise ValueError(f"unknown modality: {modality!r}")
    return OTHER_MODALITY[modality]


def construct_cross_modal_blocks(
    z_target: torch.Tensor,
    other_b0: torch.Tensor,
    other_b1_physical: torch.Tensor,
    setting: str,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Return (target_block, aux_block, aux_is_zero_padded) for one setting."""
    if setting not in CROSS_SETTINGS:
        raise ValueError(f"unknown cross-modal setting: {setting!r}")
    if z_target.ndim != 2 or other_b0.ndim != 2 or other_b1_physical.ndim != 2:
        raise ValueError("cross-modal blocks must be 2-D")
    if other_b0.shape != other_b1_physical.shape:
        raise ValueError("other-modality B0 and B1 must have the same shape")
    if z_target.size(0) != other_b0.size(0):
        raise ValueError("target and auxiliary blocks must have the same node count")
    if setting == "intra":
        return z_target, torch.zeros_like(other_b0), True
    if setting == "same_node":
        return z_target, other_b0, False
    return z_target, other_b1_physical, False


def build_cross_modal_inputs(
    z_target: torch.Tensor,
    other_b0: torch.Tensor,
    other_b1_physical: torch.Tensor,
    setting: str,
    train_idx: torch.Tensor,
    eps: float = 1.0e-6,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Standardize target and auxiliary blocks separately and concatenate."""
    target_block, aux_block, aux_is_zero = construct_cross_modal_blocks(
        z_target, other_b0, other_b1_physical, setting
    )
    target_std, target_stats = standardize_features(
        target_block, train_idx, eps=eps, return_stats=True
    )
    if aux_is_zero:
        if bool((aux_block != 0).any()):
            raise ValueError("zero-padded auxiliary block must be exactly zero")
        aux_std = aux_block
        aux_stats = None
    else:
        aux_std, aux_stats = standardize_features(
            aux_block, train_idx, eps=eps, return_stats=True
        )
    if target_std.size(0) != aux_std.size(0):
        raise ValueError("cross-modal block node counts differ")
    features = torch.cat((target_std, aux_std), dim=1)
    if not bool(torch.isfinite(features).all()):
        raise FloatingPointError("non-finite cross-modal probe features")
    return features, {
        "target_stats": target_stats,
        "aux_stats": aux_stats,
        "aux_is_zero_padded": bool(aux_is_zero),
    }


# ---------------------------------------------------------------------------
# Linear probe, metrics, alignment, resume
# ---------------------------------------------------------------------------


def train_linear_probe(
    features: torch.Tensor,
    labels: torch.Tensor,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    num_classes: int,
    *,
    seed: int,
    epochs: int = 200,
    lr: float = 0.01,
    weight_decay: float = 0.0001,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Full-batch single-layer linear probe trained only on Training nodes."""
    device = torch.device(device)
    features = features.to(device=device, dtype=torch.float32)
    if not bool(torch.isfinite(features).all()):
        raise FloatingPointError("probe features contain NaN or Inf")
    labels = labels.to(device=device, dtype=torch.long)
    train_idx = train_idx.to(device=device, dtype=torch.long)
    val_idx = val_idx.to(device=device, dtype=torch.long)

    # Deterministic CPU initialization; identical for candidates sharing shape/seed.
    torch.manual_seed(int(seed))
    probe = nn.Linear(int(features.size(1)), int(num_classes))
    probe = probe.to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    x_train = features.index_select(0, train_idx)
    y_train = labels.index_select(0, train_idx)
    x_val = features.index_select(0, val_idx)

    started = time.perf_counter()
    for _ in range(int(epochs)):
        probe.train()
        logits = probe(x_train)
        loss = F.cross_entropy(logits, y_train)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("non-finite probe training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    training_seconds = time.perf_counter() - started

    probe.eval()
    with torch.no_grad():
        train_logits = probe(x_train)
        final_loss = F.cross_entropy(train_logits, y_train)
        train_predictions = train_logits.argmax(dim=-1)
        train_accuracy = (train_predictions == y_train).float().mean()
        val_logits = probe(x_val)
        val_predictions = val_logits.argmax(dim=-1)
    final_loss_value = float(final_loss.item())
    train_accuracy_value = float(train_accuracy.item())
    if not math.isfinite(final_loss_value) or not math.isfinite(train_accuracy_value):
        raise FloatingPointError("non-finite final training metric")
    parameters = int(sum(parameter.numel() for parameter in probe.parameters() if parameter.requires_grad))
    return {
        "val_predictions": val_predictions.detach().cpu().long(),
        "train_final_loss": final_loss_value,
        "train_final_accuracy": train_accuracy_value,
        "trainable_parameters": parameters,
        "training_seconds": float(training_seconds),
    }


def compute_scope_metrics(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    macro_f1_labels: Sequence[int],
) -> dict[str, Any]:
    """Validation-scope metrics; returns blanks when the scope is empty."""
    pred = torch.as_tensor(predictions).detach().cpu().long()
    lab = torch.as_tensor(labels).detach().cpu().long()
    selected = torch.as_tensor(mask).detach().cpu().bool()
    if pred.shape != lab.shape or pred.shape != selected.shape:
        raise ValueError("prediction/label/mask lengths differ")
    n_eval = int(selected.sum().item())
    if n_eval == 0:
        return {"n_eval": 0, "val_accuracy": None, "val_macro_f1": None}
    pred_np = pred[selected].numpy()
    lab_np = lab[selected].numpy()
    accuracy = float((pred_np == lab_np).mean())
    macro_f1 = float(
        f1_score(
            lab_np,
            pred_np,
            labels=[int(value) for value in macro_f1_labels],
            average="macro",
            zero_division=0,
        )
    )
    if not math.isfinite(accuracy) or not math.isfinite(macro_f1):
        raise FloatingPointError("non-finite validation metric")
    return {"n_eval": n_eval, "val_accuracy": accuracy, "val_macro_f1": macro_f1}


def compute_coverage_metrics(correct_matrix: Any) -> dict[str, Any]:
    """Node-wise coverage statistics for a [N_eval, 4] correctness matrix."""
    matrix = np.asarray(correct_matrix, dtype=bool)
    if matrix.ndim != 2 or matrix.shape[1] != 4:
        raise ValueError("correct_matrix must have shape [N_eval, 4]")
    n_eval = int(matrix.shape[0])
    if n_eval == 0:
        return {
            "n_eval": 0,
            "all_correct_count": 0,
            "partially_correct_count": 0,
            "none_correct_count": 0,
            "all_correct_ratio": None,
            "partially_correct_ratio": None,
            "none_correct_ratio": None,
            "self_accuracy": None,
            "smooth_accuracy": None,
            "difference_accuracy": None,
            "multihop_accuracy": None,
            "best_filter": "",
            "best_filter_id": "",
            "best_filter_name": "",
            "best_global_accuracy": None,
            "union_accuracy": None,
            "coverage_gap": None,
            "coverage_gap_pp": None,
        }
    n_correct = matrix.sum(axis=1)
    all_mask = n_correct == 4
    partial_mask = (n_correct >= 1) & (n_correct <= 3)
    none_mask = n_correct == 0
    all_count = int(all_mask.sum())
    partial_count = int(partial_mask.sum())
    none_count = int(none_mask.sum())
    if all_count + partial_count + none_count != n_eval:
        raise AssertionError("coverage node partitions do not partition the evaluation set")
    ratios = {
        "all_correct_ratio": all_count / n_eval,
        "partially_correct_ratio": partial_count / n_eval,
        "none_correct_ratio": none_count / n_eval,
    }
    if abs(sum(ratios.values()) - 1.0) > 1.0e-12:
        raise AssertionError("coverage ratios do not sum to 1")
    accuracies = matrix.mean(axis=0)
    best_index = int(np.argmax(accuracies))
    best_global_accuracy = float(accuracies[best_index])
    union_accuracy = float(matrix.any(axis=1).mean())
    coverage_gap = union_accuracy - best_global_accuracy
    if coverage_gap < -1.0e-12:
        raise AssertionError("coverage gap must be non-negative")
    coverage_gap = max(0.0, float(coverage_gap))
    return {
        "n_eval": n_eval,
        "all_correct_count": all_count,
        "partially_correct_count": partial_count,
        "none_correct_count": none_count,
        **ratios,
        "self_accuracy": float(accuracies[0]),
        "smooth_accuracy": float(accuracies[1]),
        "difference_accuracy": float(accuracies[2]),
        "multihop_accuracy": float(accuracies[3]),
        "best_filter": FILTER_NAMES[best_index],
        "best_filter_id": FILTER_IDS[best_index],
        "best_filter_name": FILTER_NAMES[best_index],
        "best_global_accuracy": best_global_accuracy,
        "union_accuracy": union_accuracy,
        "coverage_gap": coverage_gap,
        "coverage_gap_pp": coverage_gap * 100.0,
    }


def validate_node_alignment(
    node_ids: Any,
    labels: Any = None,
    *,
    expected_node_ids: Any = None,
    num_nodes: int | None = None,
    num_classes: int | None = None,
) -> np.ndarray:
    """Strictly verify global node-ID order, uniqueness, and label pairing."""
    ids = np.asarray(node_ids)
    if ids.ndim != 1:
        raise ValueError("node_ids must be one-dimensional")
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("node_ids must be integers")
    if ids.size != np.unique(ids).size:
        raise ValueError("node_ids contain duplicate global node IDs")
    if ids.size and int(ids.min()) < 0:
        raise ValueError("node_ids contain negative global node IDs")
    if num_nodes is not None and ids.size and int(ids.max()) >= int(num_nodes):
        raise ValueError("node_ids exceed num_nodes")
    if expected_node_ids is not None:
        expected = np.asarray(expected_node_ids)
        if ids.shape != expected.shape:
            raise ValueError("node_ids length differs from expected validation nodes")
        if not np.array_equal(ids, expected):
            raise ValueError("node_ids order differs from expected validation node order")
    if labels is not None:
        lab = np.asarray(labels)
        if lab.shape != ids.shape:
            raise ValueError("labels do not align with node_ids")
        if num_classes is not None and lab.size:
            if int(lab.min()) < 0 or int(lab.max()) >= int(num_classes):
                raise ValueError("labels contain values outside [0, num_classes)")
    return ids


class ProtocolConflictError(RuntimeError):
    """Raised when an existing run was produced under a different protocol."""


def inspect_run_status(run_dir: str | Path, expected_protocol_hash: str) -> str:
    """Return 'complete', 'incomplete', or 'missing'; refuse protocol conflicts."""
    directory = Path(run_dir)
    result_path = directory / "result.json"
    if not result_path.is_file():
        return "missing"
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except Exception:
        return "incomplete"
    if not isinstance(result, dict):
        return "incomplete"
    if result.get("protocol_hash") != expected_protocol_hash:
        raise ProtocolConflictError(
            f"existing result at {result_path} has protocol_hash "
            f"{result.get('protocol_hash')!r}, expected {expected_protocol_hash!r}"
        )
    prediction_file = result.get("val_predictions_file", "predictions_val.npz")
    if result.get("status") != "complete" or not (directory / prediction_file).is_file():
        return "incomplete"
    return "complete"


# ---------------------------------------------------------------------------
# Consistency helpers used by runner and analysis
# ---------------------------------------------------------------------------


def self_consistency_from_arrays(
    predictions: np.ndarray,
    contexts: Sequence[str],
    filter_ids: Sequence[str],
) -> dict[str, Any]:
    """Compare Self-filter predictions across paired relation contexts."""
    contexts = list(contexts)
    filter_ids = list(filter_ids)
    if "Self" not in filter_ids and "F1" in filter_ids:
        self_index = filter_ids.index("F1")
    elif "Self" in filter_ids:
        self_index = filter_ids.index("Self")
    else:
        raise ValueError("Self filter (F1) not found")
    context_index = {name: index for index, name in enumerate(contexts)}
    pairs = (("T-P", "T-S"), ("V-P", "V-S"))
    result: dict[str, Any] = {}
    total_mismatch = 0
    for left, right in pairs:
        if left not in context_index or right not in context_index:
            continue
        a = predictions[context_index[left], self_index]
        b = predictions[context_index[right], self_index]
        mismatch = int((a != b).sum())
        total_mismatch += mismatch
        result[f"{left}_vs_{right}_mismatch_nodes"] = mismatch
        result[f"{left}_vs_{right}_n_nodes"] = int(a.shape[0])
    result["total_mismatch_nodes"] = total_mismatch
    result["passed"] = bool(total_mismatch == 0)
    return result


def recompute_accuracy(predictions: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> float:
    selected = np.asarray(mask, dtype=bool)
    if int(selected.sum()) == 0:
        raise ValueError("empty evaluation scope")
    return float((np.asarray(predictions)[selected] == np.asarray(labels)[selected]).mean())
