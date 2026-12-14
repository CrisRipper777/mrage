from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from scripts.mrage_figure1_common import (
    A_EVAL_SCOPES,
    B_EVAL_SCOPES,
    FILTER_SPECS,
    ProtocolConflictError,
    apply_filter,
    atomic_write_npz,
    build_cross_modal_inputs,
    build_physical_operator,
    build_propagation_basis,
    build_semantic_operator,
    compute_coverage_metrics,
    experiment_protocol_hash,
    feature_signature,
    fit_feature_standardizer,
    inspect_run_status,
    load_experiment_config,
    run_protocol_hash,
    standardize_features,
    train_linear_probe,
    validate_node_alignment,
)
from src.models.ops.graph_ops import chunked_weighted_spmm
from src.models.ops.semantic_operators import build_modality_knn_operators

torch.set_num_threads(1)


def _dense_operator_spmm(x: torch.Tensor, edge_index: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    dense = torch.zeros((x.size(0), x.size(0)), dtype=x.dtype)
    for position in range(edge_index.size(1)):
        src = int(edge_index[0, position])
        dst = int(edge_index[1, position])
        dense[dst, src] += weight[position]
    return dense @ x


def test_graph_operator_and_basis_match_dense_reference() -> None:
    torch.manual_seed(11)
    n, d = 7, 5
    x = torch.randn(n, d)
    edges = torch.tensor(
        [
            [0, 1, 1, 2, 2, 0, 3, 4, 4, 3, 0, 5],
            [1, 0, 2, 1, 0, 2, 4, 3, 3, 4, 0, 5],
        ],
        dtype=torch.long,
    )
    operator = build_physical_operator(edges, n)
    # Self-loops on nodes 0 and 5 are removed; node 5 and node 6 are isolated.
    expected_support = torch.tensor([True, True, True, True, True, False, False])
    assert torch.equal(operator.support, expected_support)
    assert torch.equal(operator.weight, operator.weight)
    # Symmetric normalization: w_ij = 1/sqrt(d_i d_j).
    degree = torch.zeros(n)
    degree.index_add_(0, operator.edge_index[1], torch.ones(operator.edge_index.size(1)))
    expected_weight = (degree[operator.edge_index[0]].clamp_min(1).rsqrt()
                       * degree[operator.edge_index[1]].clamp_min(1).rsqrt())
    assert torch.allclose(operator.weight, expected_weight, atol=1e-6)

    sparse_result = chunked_weighted_spmm(x, operator.edge_index, operator.weight, chunk_size=2)
    dense_result = _dense_operator_spmm(x, operator.edge_index, operator.weight)
    assert torch.allclose(sparse_result, dense_result, atol=1e-6)

    basis = build_propagation_basis(
        x, operator, max_order=3, layer_norm_eps=1e-5, chunk_size=2, device="cpu"
    )
    assert len(basis) == 4
    assert torch.allclose(basis[0], F.layer_norm(x, (d,), eps=1e-5), atol=1e-6)
    for order in range(1, 4):
        reference = _dense_operator_spmm(basis[order - 1], operator.edge_index, operator.weight)
        reference = reference * operator.support.to(reference.dtype).unsqueeze(-1)
        assert torch.allclose(basis[order], reference, atol=1e-6)
        assert torch.equal(basis[order][~operator.support], torch.zeros_like(basis[order][~operator.support]))

    # Semantic V7B.1 row-normalized operator direction/normalization.
    unique = torch.tensor([[0, 2, 1], [1, 3, 4]], dtype=torch.long)
    flags = torch.tensor([[1, 0], [1, 0], [0, 1]], dtype=torch.uint8)
    operators = build_modality_knn_operators(unique, flags, n)
    semantic = build_semantic_operator(
        "text_semantic", operators["text"]["edge_index"], operators["text"]["weight"], n
    )
    dense_semantic = _dense_operator_spmm(x, semantic.edge_index, semantic.weight)
    sparse_semantic = chunked_weighted_spmm(x, semantic.edge_index, semantic.weight, chunk_size=2)
    assert torch.allclose(sparse_semantic, dense_semantic, atol=1e-6)
    # Row-normalized average: row sum of weights equals 1 for supported nodes.
    dense_matrix = torch.zeros((n, n))
    for position in range(semantic.edge_index.size(1)):
        dense_matrix[int(semantic.edge_index[1, position]), int(semantic.edge_index[0, position])] += float(
            semantic.weight[position]
        )
    supported_rows = dense_matrix.sum(dim=1) > 0
    assert torch.allclose(dense_matrix.sum(dim=1)[supported_rows], torch.ones(int(supported_rows.sum())), atol=1e-6)
    assert torch.equal(semantic.support, supported_rows)


def test_filter_formulas_match_definitions() -> None:
    torch.manual_seed(3)
    basis = [torch.randn(9, 4) for _ in range(4)]
    expected = {
        "F1": basis[0],
        "F2": (basis[0] + basis[1]) / 2.0,
        "F3": (basis[0] - basis[1]) / 2.0,
        "F4": (basis[1] + basis[2] + basis[3]) / 3.0,
    }
    assert [spec["filter_id"] for spec in FILTER_SPECS] == ["F1", "F2", "F3", "F4"]
    assert [spec["filter_name"] for spec in FILTER_SPECS] == ["Self", "Smooth", "Difference", "Multi-hop"]
    for spec in FILTER_SPECS:
        output = apply_filter(basis, spec["coefficients"])
        assert torch.allclose(output, expected[spec["filter_id"]], atol=1e-6)


def test_self_filter_is_relation_invariant_and_predictions_agree() -> None:
    torch.manual_seed(5)
    n, d, classes = 36, 6, 3
    x = torch.randn(n, d)
    nodes = torch.arange(n)
    edges_a = torch.stack(
        (torch.cat((nodes, (nodes + 1) % n)), torch.cat(((nodes + 1) % n, nodes))), dim=0
    ).long()
    edges_b = torch.stack(
        (torch.cat((nodes, (nodes + 4) % n)), torch.cat(((nodes + 4) % n, nodes))), dim=0
    ).long()
    op_a = build_physical_operator(edges_a, n)
    op_b = build_physical_operator(edges_b, n)
    basis_a = build_propagation_basis(x, op_a, max_order=3, chunk_size=5, device="cpu")
    basis_b = build_propagation_basis(x, op_b, max_order=3, chunk_size=5, device="cpu")
    self_a = apply_filter(basis_a, FILTER_SPECS[0]["coefficients"])
    self_b = apply_filter(basis_b, FILTER_SPECS[0]["coefficients"])
    assert torch.equal(self_a, self_b)

    train_idx = torch.arange(0, 20)
    val_idx = torch.arange(20, n)
    labels = torch.arange(n) % classes
    std_a = standardize_features(self_a, train_idx, eps=1e-6)
    std_b = standardize_features(self_b, train_idx, eps=1e-6)
    assert torch.equal(std_a, std_b)

    probe_a = train_linear_probe(std_a, labels, train_idx, val_idx, classes, seed=42, epochs=8, lr=0.05)
    probe_b = train_linear_probe(std_b, labels, train_idx, val_idx, classes, seed=42, epochs=8, lr=0.05)
    assert torch.equal(probe_a["val_predictions"], probe_b["val_predictions"])
    assert probe_a["train_final_loss"] == pytest.approx(probe_b["train_final_loss"], abs=1e-7)
    assert probe_a["trainable_parameters"] == probe_b["trainable_parameters"]


def test_feature_standardization_uses_train_only_and_guards_zero_variance() -> None:
    torch.manual_seed(7)
    features = torch.randn(50, 5)
    train_idx = torch.arange(0, 20)
    val_idx = torch.arange(20, 50)
    mean, denom = fit_feature_standardizer(features, train_idx, eps=1e-6)
    manual_mean = features[train_idx].mean(dim=0)
    manual_var = features[train_idx].var(dim=0, unbiased=False)
    assert torch.allclose(mean, manual_mean, atol=1e-6)
    assert torch.allclose(denom, torch.sqrt(manual_var + 1e-6), atol=1e-7)

    standardized = standardize_features(features, train_idx, eps=1e-6)
    assert torch.allclose(standardized[train_idx].mean(dim=0), torch.zeros(5), atol=1e-5)
    assert torch.allclose(standardized[train_idx].var(dim=0, unbiased=False), torch.ones(5), atol=1e-4)

    # Changing validation rows must not change fitted training statistics.
    mutated = features.clone()
    mutated[val_idx] = 1000.0
    mean_mutated, denom_mutated = fit_feature_standardizer(mutated, train_idx, eps=1e-6)
    assert torch.equal(mean, mean_mutated)
    assert torch.equal(denom, denom_mutated)

    # Near-zero variance dimension stays finite.
    constant = features.clone()
    constant[:, -1] = 5.0
    std_constant = standardize_features(constant, train_idx, eps=1e-6)
    assert torch.isfinite(std_constant).all()
    assert torch.allclose(std_constant[:, -1], torch.zeros(50), atol=1e-5)

    # Zero-padded auxiliary block in cross-modal intra setting remains exactly zero.
    z = torch.randn(50, 3)
    other_b0 = torch.randn(50, 4)
    other_b1 = torch.randn(50, 4)
    inputs, info = build_cross_modal_inputs(z, other_b0, other_b1, "intra", train_idx, eps=1e-6)
    assert torch.equal(inputs[:, 3:], torch.zeros(50, 4))
    assert info["aux_is_zero_padded"] is True


def test_cross_modal_construction_shapes_and_parameter_counts() -> None:
    torch.manual_seed(13)
    n, d_target, d_other, classes = 40, 4, 3, 5
    z_target = torch.randn(n, d_target)
    other_b0 = torch.randn(n, d_other)
    other_b1 = torch.randn(n, d_other)
    train_idx = torch.arange(0, 20)
    val_idx = torch.arange(20, n)
    labels = torch.arange(n) % classes

    inputs = {}
    for setting in ("intra", "same_node", "neighborhood"):
        features, info = build_cross_modal_inputs(
            z_target, other_b0, other_b1, setting, train_idx, eps=1e-6
        )
        inputs[setting] = features
        assert features.shape == (n, d_target + d_other)
        assert torch.isfinite(features).all()
    # Target block is identical across the three settings.
    assert torch.equal(inputs["intra"][:, :d_target], inputs["same_node"][:, :d_target])
    assert torch.equal(inputs["intra"][:, :d_target], inputs["neighborhood"][:, :d_target])
    # Auxiliary blocks match their mathematical definitions.
    assert torch.equal(inputs["intra"][:, d_target:], torch.zeros(n, d_other))
    std_b0 = standardize_features(other_b0, train_idx, eps=1e-6)
    std_b1 = standardize_features(other_b1, train_idx, eps=1e-6)
    assert torch.allclose(inputs["same_node"][:, d_target:], std_b0, atol=1e-6)
    assert torch.allclose(inputs["neighborhood"][:, d_target:], std_b1, atol=1e-6)

    # Same input dim -> identical probe parameter count and seeded init.
    parameters = []
    predictions = []
    for setting in ("intra", "same_node", "neighborhood"):
        result = train_linear_probe(
            inputs[setting], labels, train_idx, val_idx, classes, seed=42, epochs=3, lr=0.01
        )
        parameters.append(result["trainable_parameters"])
        predictions.append(result["val_predictions"])
    assert len(set(parameters)) == 1
    assert parameters[0] == (d_target + d_other + 1) * classes
    repeat = train_linear_probe(
        inputs["intra"], labels, train_idx, val_idx, classes, seed=42, epochs=3, lr=0.01
    )
    assert torch.equal(predictions[0], repeat["val_predictions"])


def test_node_alignment_detects_duplicates_order_and_label_errors(tmp_path: Path) -> None:
    node_ids = np.array([14, 15, 16, 17], dtype=np.int64)
    labels = np.array([0, 1, 2, 1], dtype=np.int64)
    validate_node_alignment(
        node_ids,
        labels,
        expected_node_ids=node_ids.copy(),
        num_nodes=100,
        num_classes=3,
    )
    with pytest.raises(ValueError):
        validate_node_alignment(np.array([1, 1, 2]), num_nodes=10)
    with pytest.raises(ValueError):
        validate_node_alignment(node_ids, expected_node_ids=node_ids[::-1])
    with pytest.raises(ValueError):
        validate_node_alignment(node_ids, expected_node_ids=node_ids[:3])
    with pytest.raises(ValueError):
        validate_node_alignment(np.array([-1, 2]), num_nodes=10)
    with pytest.raises(ValueError):
        validate_node_alignment(np.array([10, 2]), num_nodes=10)
    with pytest.raises(ValueError):
        validate_node_alignment(node_ids, labels[:2])
    with pytest.raises(ValueError):
        validate_node_alignment(node_ids, np.array([0, 1, 9, 1]), num_classes=3)

    path = tmp_path / "pred.npz"
    predictions = np.array([2, 1, 0, 0], dtype=np.int16)
    atomic_write_npz(
        path,
        node_ids=node_ids,
        labels=labels.astype(np.int16),
        predictions=predictions,
        correct=predictions == labels,
    )
    with np.load(path, allow_pickle=False) as payload:
        validate_node_alignment(
            payload["node_ids"],
            payload["labels"],
            expected_node_ids=node_ids,
            num_nodes=100,
            num_classes=3,
        )
        assert np.array_equal(payload["predictions"], predictions)
        assert np.array_equal(payload["correct"], predictions == labels)


def test_coverage_metrics_exact_and_properties() -> None:
    matrix = np.array(
        [
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [1, 1, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=bool,
    )
    metrics = compute_coverage_metrics(matrix)
    assert metrics["n_eval"] == 10
    assert metrics["all_correct_count"] == 3
    assert metrics["partially_correct_count"] == 5
    assert metrics["none_correct_count"] == 2
    assert metrics["all_correct_ratio"] == pytest.approx(0.3)
    assert metrics["partially_correct_ratio"] == pytest.approx(0.5)
    assert metrics["none_correct_ratio"] == pytest.approx(0.2)
    assert (
        metrics["all_correct_ratio"]
        + metrics["partially_correct_ratio"]
        + metrics["none_correct_ratio"]
        == pytest.approx(1.0)
    )
    assert metrics["self_accuracy"] == pytest.approx(0.5)
    assert metrics["smooth_accuracy"] == pytest.approx(0.5)
    assert metrics["difference_accuracy"] == pytest.approx(0.4)
    assert metrics["multihop_accuracy"] == pytest.approx(0.4)
    assert metrics["best_filter"] == "Self"
    assert metrics["best_global_accuracy"] == pytest.approx(0.5)
    assert metrics["union_accuracy"] == pytest.approx(0.8)
    assert metrics["coverage_gap"] == pytest.approx(0.3)
    assert metrics["coverage_gap_pp"] == pytest.approx(30.0)
    assert metrics["coverage_gap"] >= 0.0

    empty = compute_coverage_metrics(np.zeros((0, 4), dtype=bool))
    assert empty["n_eval"] == 0 and empty["coverage_gap"] is None

    rng = np.random.default_rng(0)
    for _ in range(25):
        random_matrix = rng.random((37, 4)) < 0.6
        result = compute_coverage_metrics(random_matrix)
        ratios = (
            result["all_correct_ratio"]
            + result["partially_correct_ratio"]
            + result["none_correct_ratio"]
        )
        assert ratios == pytest.approx(1.0)
        assert result["coverage_gap"] >= 0.0
        assert result["union_accuracy"] >= result["best_global_accuracy"] - 1e-12


def test_no_test_evaluation_paths_or_labels() -> None:
    root = Path(__file__).resolve().parents[1]
    for relative in (
        "scripts/mrage_figure1_common.py",
        "scripts/run_mrage_figure1.py",
        "scripts/analyze_mrage_figure1.py",
    ):
        source = (root / relative).read_text(encoding="utf-8")
        assert "test_idx" not in source
        assert "test_metrics" not in source
    cfg = load_experiment_config()
    assert cfg.probe.test_evaluation == "disabled"
    assert int(cfg.evaluation.test_evaluation_count_expected) == 0
    assert list(cfg.evaluation.experiment_a_scopes) == list(A_EVAL_SCOPES)
    assert list(cfg.evaluation.experiment_b_scopes) == list(B_EVAL_SCOPES)

    # Poisoning labels outside train/val must not affect the probe.
    torch.manual_seed(17)
    n, d, classes = 30, 4, 3
    features = torch.randn(n, d)
    train_idx = torch.arange(0, 15)
    val_idx = torch.arange(15, 25)
    labels_a = torch.arange(n) % classes
    labels_b = labels_a.clone()
    labels_b[25:] = classes - 1  # hypothetical Test rows
    result_a = train_linear_probe(features, labels_a, train_idx, val_idx, classes, seed=9, epochs=4)
    result_b = train_linear_probe(features, labels_b, train_idx, val_idx, classes, seed=9, epochs=4)
    assert torch.equal(result_a["val_predictions"], result_b["val_predictions"])
    assert result_a["train_final_loss"] == result_b["train_final_loss"]
    # Predictions correspond only to validation rows in the supplied val_idx.
    assert result_a["val_predictions"].numel() == val_idx.numel()


def test_resume_status_skip_conflict_and_incomplete(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_complete"
    run_dir.mkdir()
    result = {
        "run_id": "A__Tiny__seed42__T-P__F1",
        "status": "complete",
        "protocol_hash": "protocol-A",
        "val_predictions_file": "predictions_val.npz",
    }
    (run_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    atomic_write_npz(
        run_dir / "predictions_val.npz",
        node_ids=np.array([0], dtype=np.int64),
        labels=np.array([0], dtype=np.int16),
        predictions=np.array([0], dtype=np.int16),
        correct=np.array([True]),
    )
    original_result = (run_dir / "result.json").read_text(encoding="utf-8")
    assert inspect_run_status(run_dir, "protocol-A") == "complete"
    with pytest.raises(ProtocolConflictError):
        inspect_run_status(run_dir, "protocol-B")
    assert (run_dir / "result.json").read_text(encoding="utf-8") == original_result
    assert (run_dir / "predictions_val.npz").is_file()

    missing_dir = tmp_path / "run_missing"
    assert inspect_run_status(missing_dir, "protocol-A") == "missing"

    incomplete_dir = tmp_path / "run_incomplete"
    incomplete_dir.mkdir()
    (incomplete_dir / "result.json").write_text(
        json.dumps({"status": "running", "protocol_hash": "protocol-A"}), encoding="utf-8"
    )
    assert inspect_run_status(incomplete_dir, "protocol-A") == "incomplete"

    no_pred_dir = tmp_path / "run_no_pred"
    no_pred_dir.mkdir()
    (no_pred_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    assert inspect_run_status(no_pred_dir, "protocol-A") == "incomplete"

    # A protocol change in any bound field changes the protocol hash.
    cfg = load_experiment_config()
    base_hash = experiment_protocol_hash(cfg)
    changed = load_experiment_config(overrides={"probe": {"epochs": 201}})
    assert experiment_protocol_hash(changed) != base_hash
    identity = {"split_sha256": "s", "feature_fingerprint": "f",
                "physical_edge_fingerprint": "p", "semantic_cache_identity_fingerprint": "c",
                "macro_f1_labels": [0, 1]}
    spec_a = {"study": "A", "dataset": "Tiny", "seed": 42, "context": "T-P", "filter_id": "F1"}
    spec_b = dict(spec_a, filter_id="F2")
    assert run_protocol_hash(cfg, identity, spec_a) != run_protocol_hash(cfg, identity, spec_b)
    identity_changed = dict(identity, feature_fingerprint="f2")
    assert run_protocol_hash(cfg, identity, spec_a) != run_protocol_hash(cfg, identity_changed, spec_a)

    # Feature signature changes when features change and is deterministic otherwise.
    features = torch.randn(12, 3, generator=torch.Generator().manual_seed(0))
    train_idx = torch.arange(6)
    std, stats = standardize_features(features, train_idx, eps=1e-6, return_stats=True)
    sig1 = feature_signature(std, train_idx, stats)
    sig2 = feature_signature(std.clone(), train_idx, stats)
    assert sig1 == sig2
    std_changed = std.clone()
    std_changed[0, 0] += 1.0
    assert feature_signature(std_changed, train_idx, stats) != sig1
