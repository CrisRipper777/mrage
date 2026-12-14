from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from scripts.mrage_figure34_common import (
    CONTEXT_NAMES,
    EXPECTED_FILTER_SEQUENCE,
    MechanismObserver,
    ProtocolConflictError,
    SOURCE_NAMES,
    TARGET_MODALITIES,
    aggregate_seed_values,
    atomic_write_npz,
    compute_effective_alpha,
    describe_values,
    experiment_protocol_hash,
    inspect_unit_status,
    load_experiment_config,
    load_node_record,
    parameter_hash,
    recompute_scope_masks,
    recompute_weighted_alpha,
    sha256_file,
    state_dict_hash,
    total_variation,
    validate_late_weights,
    validate_node_record,
    validate_route_weights,
)
from scripts.analyze_mrage_figure34 import build_all_rows, verify_written_csvs
from src.data.semantic_graph_manager import ensure_semantic_graph_cache
from src.models import build_model

torch.set_num_threads(1)


def test_truncated_normalization_and_semantic_mask() -> None:
    theta = torch.tensor(
        [
            [0.62, -0.27, 0.18, -0.09],
            [-0.31, 0.57, -0.11, 0.19],
            [0.22, 0.16, -0.53, 0.29],
            [-0.18, -0.23, 0.37, 0.46],
        ],
        dtype=torch.float32,
    )
    alpha = compute_effective_alpha(theta, eps=1.0e-8)
    assert alpha.shape == (2, 4, 4)
    assert np.allclose(alpha[0, :, :].__abs__().sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(alpha[1, :, :2].__abs__().sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(alpha[1, :, 2:], 0.0)
    # Manual check for expert 0, physical.
    raw = theta[0].numpy().astype(np.float64)
    expected = raw / (np.abs(raw).sum() + 1.0e-8)
    assert np.allclose(alpha[0, 0], expected, atol=1e-7)
    # Manual check for expert 1, semantic (orders 2,3 masked before normalization).
    raw_sem = theta[1].numpy().astype(np.float64).copy()
    raw_sem[2:] = 0.0
    expected_sem = raw_sem / (np.abs(raw_sem).sum() + 1.0e-8)
    assert np.allclose(alpha[1, 1], expected_sem, atol=1e-7)
    assert alpha[1, 1, 2] == 0.0 and alpha[1, 1, 3] == 0.0


def test_top2_weights_validation_and_aggregation() -> None:
    weights = np.zeros((2, 3, 4), dtype=np.float64)
    top_ids = np.array(
        [
            [[0, 2], [1, 3], [0, 1]],
            [[2, 3], [0, 3], [1, 2]],
        ],
        dtype=np.int64,
    )
    values = [(0.7, 0.3), (0.6, 0.4), (0.5, 0.5)] * 2
    for c in range(2):
        for n in range(3):
            first, second = values[c * 3 + n]
            weights[c, n, top_ids[c, n, 0]] = first
            weights[c, n, top_ids[c, n, 1]] = second
    result = validate_route_weights(weights, top_ids, tol=1e-8)
    assert result["passed"]
    assert result["max_row_sum_error"] < 1e-12
    # Mean aggregation preserves sum-to-one.
    mean_weights = weights.mean(axis=1)
    assert np.allclose(mean_weights.sum(axis=1), 1.0, atol=1e-12)

    bad_unselected = weights.copy()
    bad_unselected[0, 0, 1] = 0.1
    assert not validate_route_weights(bad_unselected, top_ids)["passed"]
    bad_negative = weights.copy()
    bad_negative[0, 0, top_ids[0, 0, 0]] = -0.1
    assert not validate_route_weights(bad_negative, top_ids)["passed"]
    bad_sum = weights.copy()
    bad_sum[0, 0, top_ids[0, 0, 1]] += 0.2
    assert not validate_route_weights(bad_sum, top_ids)["passed"]
    duplicate = top_ids.copy()
    duplicate[0, 0] = [0, 0]
    assert not validate_route_weights(weights, duplicate)["passed"]


def test_routing_weighted_alpha_preserves_signs_and_tv() -> None:
    route = np.array([[[0.8, 0.2, 0.0, 0.0], [0.0, 0.0, 0.6, 0.4]]], dtype=np.float64)
    alpha = np.array(
        [
            [
                [0.7, -0.2, 0.3, -0.1],
                [-0.4, 0.5, -0.2, 0.1],
                [0.2, 0.2, 0.4, -0.4],
                [-0.1, -0.3, 0.5, 0.4],
            ],
            [
                [0.6, 0.4, 0.0, 0.0],
                [-0.5, 0.5, 0.0, 0.0],
                [0.2, -0.8, 0.0, 0.0],
                [0.1, -0.1, 0.0, 0.0],
            ],
        ],
        dtype=np.float64,
    )
    # Build a full [4,N,4] route by repeating two private contexts.
    route_full = np.stack([route[0], route[0], route[0], route[0]], axis=0)
    weighted = recompute_weighted_alpha(route_full, alpha)
    assert weighted.shape == (4, 2, 4)
    manual = route[0] @ alpha[0]
    assert np.allclose(weighted[0], manual)
    assert np.allclose(weighted[2], manual)
    assert np.any(weighted[0] < 0) and np.any(weighted[0] > 0)

    identical = total_variation(np.array([[0.5, 0.5, 0.0, 0.0]]), np.array([[0.5, 0.5, 0.0, 0.0]]))
    assert np.allclose(identical, 0.0)
    disjoint = total_variation(np.array([[1.0, 0.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0, 0.0]]))
    assert np.allclose(disjoint, 1.0)
    half = total_variation(np.array([[0.5, 0.5, 0.0, 0.0]]), np.array([[0.0, 0.5, 0.5, 0.0]]))
    assert np.allclose(half, 0.5)
    random_private = np.random.default_rng(0).dirichlet([1, 1, 1, 1], size=(12,))
    random_collab = np.random.default_rng(1).dirichlet([1, 1, 1, 1], size=(12,))
    tv = total_variation(random_private, random_collab)
    assert np.all(tv >= 0.0) and np.all(tv <= 1.0)


def test_quantiles_whiskers_and_seed_aggregation_and_empty_scope() -> None:
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 100]
    stats = describe_values(values)
    expected_quantiles = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95], method="linear")
    assert stats["n"] == 10
    assert stats["mean"] == pytest.approx(np.mean(values))
    assert stats["std_node"] == pytest.approx(np.std(values, ddof=1))
    for key, expected in zip(("q05", "q25", "median", "q75", "q95"), expected_quantiles):
        assert stats[key] == pytest.approx(float(expected))
    iqr = expected_quantiles[3] - expected_quantiles[1]
    low_bound = expected_quantiles[1] - 1.5 * iqr
    high_bound = expected_quantiles[3] + 1.5 * iqr
    assert stats["whisker_low"] == pytest.approx(min(v for v in values if v >= low_bound))
    assert stats["whisker_high"] == pytest.approx(max(v for v in values if v <= high_bound))
    assert stats["outlier_low_count"] == 0
    assert stats["outlier_high_count"] == 1
    assert stats["max"] == 100.0

    empty = describe_values([])
    assert empty["n"] == 0 and empty["mean"] is None and empty["q25"] is None
    single = describe_values([7.5])
    assert single["n"] == 1 and single["std_node"] is None and single["median"] == 7.5
    assert single["whisker_low"] == 7.5 and single["whisker_high"] == 7.5

    agg = aggregate_seed_values({42: 1.0, 43: 2.0, 44: 3.0}, ddof=1)
    assert agg["n_seeds"] == 3
    assert agg["mean_seed"] == pytest.approx(2.0)
    assert agg["std_seed"] == pytest.approx(1.0)
    missing = aggregate_seed_values({42: 1.0, 44: 3.0}, ddof=1)
    assert missing["n_seeds"] == 2 and missing["mean_seed"] == pytest.approx(2.0)
    assert missing["std_seed"] == pytest.approx(np.sqrt(2.0))
    one = aggregate_seed_values({42: 5.0}, ddof=1)
    assert one["n_seeds"] == 1 and one["mean_seed"] == 5.0 and one["std_seed"] is None
    none = aggregate_seed_values({42: None, 43: None}, ddof=1)
    assert none["n_seeds"] == 0 and none["mean_seed"] is None and none["std_seed"] is None


def test_scope_masks_node_alignment_and_late_forced_none() -> None:
    n = 6
    support = np.zeros((6, n), dtype=bool)
    # Physical contexts share support {0,1,2,3}; semantic contexts differ.
    for ci in (0, 2, 4, 5):
        support[ci] = [True, True, True, True, False, False]
    support[1] = [True, True, True, False, True, False]  # T-S
    support[3] = [True, True, False, True, True, False]  # V-S
    cross = np.zeros((2, n), dtype=bool)
    cross[0] = [True, True, False, False, False, False]  # text cross active
    cross[1] = [True, False, True, False, True, False]  # visual
    late_sem = np.zeros((2, n), dtype=bool)
    late_self = np.zeros((2, n), dtype=bool)
    late_sem[0] = [True, True, False, False, True, False]
    late_self[0] = [True, False, True, True, False, False]
    late_sem[1] = [False, True, True, False, False, False]
    late_self[1] = [False, True, False, True, True, False]
    record = {
        "node_id": np.arange(n, dtype=np.int64),
        "context_names": np.asarray(CONTEXT_NAMES),
        "support": support,
        "cross_nonzero": cross,
        "late_support_sem": late_sem,
        "late_support_self": late_self,
    }
    masks = recompute_scope_masks(record)
    assert masks["all_validation"].tolist() == [True] * n
    assert masks["common_supported_validation"].tolist() == [True, True, False, False, False, False]
    assert masks["physical_support"].tolist() == [True, True, True, True, False, False]
    assert masks["context_supported_validation"]["T-S"].tolist() == [True, True, True, False, True, False]
    assert masks["physical_supported_validation"]["text"].tolist() == [True, True, True, True, False, False]
    assert masks["cross_active_validation"]["text"].tolist() == [True, True, False, False, False, False]
    assert masks["cross_active_validation"]["visual"].tolist() == [True, False, True, False, False, False]
    assert masks["both_sources_available_validation"]["text"].tolist() == [True, False, False, False, False, False]
    assert masks["both_sources_available_validation"]["visual"].tolist() == [False, True, False, False, False, False]

    # Late source weight validation: unsupported source is zero, forced None is 1.
    weights = np.zeros((2, n, 3), dtype=np.float64)
    for ti in range(2):
        for node in range(n):
            sem_ok = bool(late_sem[ti, node])
            self_ok = bool(late_self[ti, node])
            if not sem_ok and not self_ok:
                weights[ti, node] = [0.0, 0.0, 1.0]
            elif sem_ok and self_ok:
                weights[ti, node] = [0.4, 0.5, 0.1]
            elif sem_ok:
                weights[ti, node] = [0.7, 0.0, 0.3]
            else:
                weights[ti, node] = [0.0, 0.8, 0.2]
    late = validate_late_weights(weights, late_sem, late_self, tol=1e-9)
    assert late["passed"]
    bad_sem = weights.copy()
    bad_sem[0, 0, 0] = 0.2  # supported; not an error there
    unsupported_sem = np.where(~late_sem[0])[0]
    if unsupported_sem.size:
        bad_sem[0, unsupported_sem[0], 0] = 0.1
        assert not validate_late_weights(bad_sem, late_sem, late_self)["passed"]
    forced = np.where(~(late_sem[0] | late_self[0]))[0]
    if forced.size:
        bad_forced = weights.copy()
        bad_forced[0, forced[0]] = [0.3, 0.3, 0.4]
        assert not validate_late_weights(bad_forced, late_sem, late_self)["passed"]

    # Observer rejects duplicate/out-of-range validation IDs.
    with pytest.raises(ValueError):
        MechanismObserver(torch.tensor([0, 0, 1]), num_nodes=5)
    with pytest.raises(ValueError):
        MechanismObserver(torch.tensor([0, 5]), num_nodes=5)
    with pytest.raises(ValueError):
        MechanismObserver(torch.tensor([-1, 2]), num_nodes=5)


def _make_tiny_model_case(tmp_path: Path):
    generator = torch.Generator().manual_seed(1234)
    n = 24
    text_dim, visual_dim = 5, 4
    text = torch.randn(n, text_dim, generator=generator)
    visual = torch.randn(n, visual_dim, generator=generator)
    nodes = torch.arange(n)
    ring = torch.stack((nodes, (nodes + 1) % n))
    skip = torch.stack((nodes, (nodes + 4) % n))
    edge_index = torch.cat((ring, skip, ring.flip(0), skip.flip(0)), dim=1).contiguous()
    cache_cfg = OmegaConf.create(
        {
            "mode": "auto",
            "knn_k": 8,
            "faiss_seed": 2026,
            "faiss_threads": 8,
            "validate": True,
            "cache_dir": str(tmp_path / "semantic_cache"),
        }
    )
    cache = ensure_semantic_graph_cache(
        dataset="SyntheticFig34",
        task="nc",
        text_features=text,
        visual_features=visual,
        physical_edge_index=edge_index,
        config=cache_cfg,
        project_root=tmp_path,
    )
    cfg = OmegaConf.create(
        {
            "dataset": {"name": "SyntheticFig34"},
            "task": {"name": "nc"},
            "semantic_graph": {"mode": "auto", "knn_k": 8, "faiss_seed": 2026, "faiss_threads": 8, "validate": True, "cache_dir": str(tmp_path / "semantic_cache")},
            "model": {
                "name": "mrage",
                "hidden_dim": 16,
                "physical_hops": 3,
                "semantic_hops": 1,
                "num_experts": 4,
                "top_k": 2,
                "expert_bottleneck": 8,
                "expert_eta": 0.1,
                "dropout": 0.0,
                "late_cross_dropout": 0.0,
                "fusion_dropout": 0.0,
                "balance_weight": 0.01,
                "rho_init": 0.25,
                "gamma_init": 0.08,
                "beta_init": 0.25,
                "same_node_enabled": True,
                "semantic_knn_k": 8,
                "nc_unimodal_weight": 0.3,
                "eps": 1.0e-8,
                "physical_chunk_size": 16,
                "semantic_chunk_size": 16,
                "cross_edge_chunk_size": 16,
                "attention_dim": 8,
                "router_hidden_dim": 16,
                "router_embed_dim": 4,
                "channel_gate_hidden": 16,
            },
        }
    )
    data_info = {
        "input_dim": text_dim + visual_dim,
        "num_nodes": n,
        "num_classes": 3,
        "text_dim": text_dim,
        "visual_dim": visual_dim,
    }
    torch.manual_seed(7)
    model = build_model(cfg, data_info)
    model.load_semantic_cache(
        str(cache.path),
        expected_dataset="SyntheticFig34",
        expected_feature_fingerprint=str(cache.metadata["feature_fingerprint"]),
        expected_candidate_fingerprint=str(cache.metadata["candidate_fingerprint"]),
        expected_v7b_fingerprint=str(cache.metadata["v7b_fingerprint"]),
        expected_identity_fingerprint=str(cache.identity_fingerprint),
    )
    x = torch.cat((text, visual), dim=1)
    return model, x, edge_index, cfg, data_info


def test_observer_parity_and_model_immutability(tmp_path: Path) -> None:
    model, x, edge_index, cfg, data_info = _make_tiny_model_case(tmp_path)
    val_idx = torch.arange(0, 10)
    head = nn.Linear(16, 3)
    model.eval()
    head.eval()
    state_before = state_dict_hash(model)
    param_before = parameter_hash(model)
    model._mechanism_observer = None
    with torch.no_grad():
        z_off, _, _, aux_off, info_off = model(x, edge_index)
    with torch.no_grad():
        logits_off = head(z_off[val_idx])

    observer = MechanismObserver(val_idx, data_info["num_nodes"])
    model._mechanism_observer = observer
    try:
        with torch.no_grad():
            z_on, _, _, aux_on, info_on = model(x, edge_index)
    finally:
        model._mechanism_observer = None
    assert len(observer.filter_calls) == 6
    assert len(observer.late_calls) == 2
    assert set(observer.cross_nonzero) == set(TARGET_MODALITIES)
    assert observer.filter_calls[0]["context"] == "T-P"
    assert observer.filter_calls[-1]["context"] == "V-C"
    assert [item["target"] for item in observer.late_calls] == ["text", "visual"]
    arrays = observer.finalize(model.filter_bank.theta, eps=float(cfg.model.eps))
    assert arrays["route_weights"].shape == (6, 10, 4)
    assert arrays["late_source_weights"].shape == (2, 10, 3)
    validation = validate_node_record(arrays)
    assert validation["passed"], validation["checks"]

    assert torch.allclose(z_on.cpu(), z_off.cpu(), atol=1e-6)
    assert torch.allclose(aux_on.cpu(), aux_off.cpu(), atol=1e-6)
    assert torch.allclose(info_on["unimodal_logits"]["text"].cpu(), info_off["unimodal_logits"]["text"].cpu(), atol=1e-6)
    assert torch.allclose(info_on["unimodal_logits"]["visual"].cpu(), info_off["unimodal_logits"]["visual"].cpu(), atol=1e-6)
    with torch.no_grad():
        logits_on = head(z_on[val_idx])
    assert torch.allclose(logits_on.cpu(), logits_off.cpu(), atol=1e-6)
    assert state_dict_hash(model) == state_before
    assert parameter_hash(model) == param_before
    assert "_mechanism_observer" not in model.state_dict()

    # Training mode must not record.
    observer.reset()
    model._mechanism_observer = observer
    model.train()
    try:
        model(x, edge_index)
    finally:
        model._mechanism_observer = None
        model.eval()
    assert observer.filter_calls == []
    assert observer.late_calls == []
    assert observer.cross_nonzero == {}
    assert state_dict_hash(model) == state_before
    assert parameter_hash(model) == param_before




def test_observer_context_phase_mapping_and_incomplete_finalize() -> None:
    n = 5
    observer = MechanismObserver(torch.tensor([0, 2]), num_nodes=n)
    support = torch.ones(n, dtype=torch.bool)
    weights = torch.zeros(n, 4)
    weights[:, 0] = 0.6
    weights[:, 1] = 0.4
    top_ids = torch.tensor([[0, 1]] * n, dtype=torch.long)
    coefficients = torch.zeros(4, 4)
    # Wrong modality/relation/order at index 0 must be rejected.
    with pytest.raises(RuntimeError):
        observer.record_filter(
            modality_id=1, relation_id=0, max_order=3, support=support,
            route_weights=weights, top_ids=top_ids, coefficients=coefficients,
        )
    # Correct sequence but missing cross/late calls must fail finalize.
    for modality_id, relation_id, max_order, _ in EXPECTED_FILTER_SEQUENCE:
        observer.record_filter(
            modality_id=modality_id, relation_id=relation_id, max_order=max_order,
            support=support, route_weights=weights, top_ids=top_ids,
            coefficients=coefficients,
        )
    with pytest.raises(RuntimeError):
        observer.finalize(torch.zeros(4, 4))
    observer.record_cross_nonzero(modality="text", cross_nonzero=support)
    observer.record_cross_nonzero(modality="visual", cross_nonzero=support)
    with pytest.raises(RuntimeError):
        observer.record_late(
            target="visual", target_id=1, source="text",
            source_weights=torch.tensor([[0.0, 0.0, 1.0]] * n),
            support_sem=support, support_self=support,
        )
    observer.record_late(
        target="text", target_id=0, source="visual",
        source_weights=torch.tensor([[0.5, 0.4, 0.1]] * n),
        support_sem=support, support_self=support,
    )
    observer.record_late(
        target="visual", target_id=1, source="text",
        source_weights=torch.tensor([[0.3, 0.6, 0.1]] * n),
        support_sem=support, support_self=support,
    )
    arrays = observer.finalize(torch.zeros(4, 4))
    assert arrays["route_weights"].shape == (6, 2, 4)
    assert arrays["late_source_weights"].shape == (2, 2, 3)


def test_resume_status_conflict_and_protocol_hash(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "Grocery_seed42"
    run_dir.mkdir(parents=True)
    node_path = tmp_path / "node_records" / "Grocery_seed42.npz"
    atomic_write_npz(node_path, x=np.array([1, 2, 3], dtype=np.float32))
    node_sha = sha256_file(node_path)
    result = {
        "status": "complete",
        "protocol_hash": "proto-A",
        "checkpoint_sha256": "ckpt-A",
        "node_records_sha256": node_sha,
    }
    (run_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    original = (run_dir / "result.json").read_text(encoding="utf-8")
    assert (
        inspect_unit_status(
            run_dir,
            expected_protocol_hash="proto-A",
            expected_checkpoint_sha256="ckpt-A",
            node_records_path=node_path,
        )
        == "complete"
    )
    with pytest.raises(ProtocolConflictError):
        inspect_unit_status(
            run_dir,
            expected_protocol_hash="proto-B",
            expected_checkpoint_sha256="ckpt-A",
            node_records_path=node_path,
        )
    with pytest.raises(ProtocolConflictError):
        inspect_unit_status(
            run_dir,
            expected_protocol_hash="proto-A",
            expected_checkpoint_sha256="ckpt-B",
            node_records_path=node_path,
        )
    assert (run_dir / "result.json").read_text(encoding="utf-8") == original

    missing_dir = tmp_path / "runs" / "missing"
    assert (
        inspect_unit_status(
            missing_dir,
            expected_protocol_hash="proto-A",
            expected_checkpoint_sha256="ckpt-A",
            node_records_path=node_path,
        )
        == "missing"
    )
    incomplete_dir = tmp_path / "runs" / "incomplete"
    incomplete_dir.mkdir(parents=True)
    (incomplete_dir / "result.json").write_text(
        json.dumps({"status": "running", "protocol_hash": "proto-A"}),
        encoding="utf-8",
    )
    assert (
        inspect_unit_status(
            incomplete_dir,
            expected_protocol_hash="proto-A",
            expected_checkpoint_sha256="ckpt-A",
            node_records_path=node_path,
        )
        == "incomplete"
    )
    # Nested checkpoint provenance layout written by the runner is also supported.
    nested_result = {
        "status": "complete",
        "protocol_hash": "proto-A",
        "checkpoint": {"checkpoint_sha256": "ckpt-A"},
        "node_records_sha256": node_sha,
    }
    nested_dir = tmp_path / "runs" / "nested"
    nested_dir.mkdir(parents=True)
    (nested_dir / "result.json").write_text(json.dumps(nested_result), encoding="utf-8")
    assert (
        inspect_unit_status(
            nested_dir,
            expected_protocol_hash="proto-A",
            expected_checkpoint_sha256="ckpt-A",
            node_records_path=node_path,
        )
        == "complete"
    )
    with pytest.raises(ProtocolConflictError):
        inspect_unit_status(
            nested_dir,
            expected_protocol_hash="proto-A",
            expected_checkpoint_sha256="ckpt-B",
            node_records_path=node_path,
        )
    # Hash mismatch on archived node record => incomplete (rerun), not silently skip.
    result_bad_hash = dict(result, node_records_sha256="deadbeef")
    (run_dir / "result.json").write_text(json.dumps(result_bad_hash), encoding="utf-8")
    assert (
        inspect_unit_status(
            run_dir,
            expected_protocol_hash="proto-A",
            expected_checkpoint_sha256="ckpt-A",
            node_records_path=node_path,
        )
        == "incomplete"
    )
    (run_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ProtocolConflictError):
        inspect_unit_status(
            run_dir,
            expected_protocol_hash="proto-A",
            expected_checkpoint_sha256="ckpt-A",
            node_records_path=node_path,
            expected_node_records_sha256="another-hash",
        )
    # Protocol hash changes if any frozen analysis definition changes.
    cfg = load_experiment_config()
    base_hash = experiment_protocol_hash(cfg)
    changed = load_experiment_config(
        overrides={"statistics": {"std_seed_ddof": 0}}
    )
    assert experiment_protocol_hash(changed) != base_hash
    changed_scope = load_experiment_config(
        overrides={"scopes": {"routing_primary": "all_validation"}}
    )
    assert experiment_protocol_hash(changed_scope) != base_hash


def test_analyzer_recomputes_rows_from_synthetic_npz(tmp_path: Path) -> None:
    model, x, edge_index, model_cfg, data_info = _make_tiny_model_case(tmp_path)
    val_idx = torch.arange(0, 12)
    observer = MechanismObserver(val_idx, data_info["num_nodes"])
    model.eval()
    model._mechanism_observer = observer
    try:
        with torch.no_grad():
            model(x, edge_index)
    finally:
        model._mechanism_observer = None
    arrays = observer.finalize(model.filter_bank.theta, eps=1.0e-8)
    arrays["dataset"] = np.asarray("Synthetic")
    arrays["seed"] = np.asarray(42, dtype=np.int64)
    path = tmp_path / "Synthetic_seed42.npz"
    atomic_write_npz(path, **arrays)
    loaded = load_node_record(path)
    assert validate_node_record(loaded)["passed"]

    cfg = load_experiment_config(
        overrides={"datasets": ["Synthetic"], "training_seeds": [42]}
    )
    rows = build_all_rows(cfg, {("Synthetic", 42): loaded}, {}, tmp_path)
    assert len(rows["a_per_seed"]) == 2 * 4 * 4
    assert len(rows["a_summary"]) == 2 * 4 * 4
    # Semantic high orders are marked unavailable and plot values are blank.
    unavailable = [
        row for row in rows["a_plot"]
        if row["relation"] == "semantic" and row["order"] >= 2
    ]
    assert len(unavailable) == 8
    assert all(not row["available"] for row in unavailable)
    assert all(row["effective_alpha_mean_seed"] is None for row in unavailable)
    # B means sum to one for every context and both scopes.
    for context in ("T-P", "T-S", "V-P", "V-S"):
        for scope in ("common_supported_validation", "context_supported_validation"):
            group = [
                row for row in rows["b_per_seed"]
                if row["context"] == context and row["scope"] == scope and row["seed"] == 42
            ]
            if group and group[0]["n_nodes"] > 0:
                total = sum(row["mean_weight"] for row in group)
                assert total == pytest.approx(1.0, abs=1e-6)
    # C preserves signed weighted values and marks semantic high orders unavailable.
    for row in rows["c_per_seed"]:
        if row["relation"] == "semantic" and row["order"] >= 2:
            assert not row["order_available"]
            assert row["mean"] is None
        else:
            assert row["order_available"]
    # D TV values legal; E source means sum to 1.
    for row in rows["d_tv_per_seed"]:
        if row["mean_tv"] is not None:
            assert 0.0 - 1e-9 <= row["mean_tv"] <= 1.0 + 1e-9
    for target in ("text", "visual"):
        for scope in ("all_validation", "both_sources_available_validation"):
            group = [
                row for row in rows["e_per_seed"]
                if row["target_modality"] == target and row["scope"] == scope
            ]
            if group and group[0]["n_nodes"] > 0:
                assert sum(row["mean_weight"] for row in group) == pytest.approx(1.0, abs=1e-6)
    # Scope counts for every unit are internally consistent.
    for row in rows["scope_counts"]:
        if row["analysis_task"] == "E" and row["scope"] == "all_validation":
            assert row["forced_none_count"] == row["neither_count"]
            assert (
                row["both_sources_count"] + row["semantic_only_count"]
                + row["self_only_count"] + row["neither_count"]
            ) == row["n_validation"]
