# MRAGE Table 4 ablation protocol (four datasets)

This is the user-requested Table 4 execution with ele-fashion excluded. The fixed matrix has four datasets, five ablations, and three seeds: **60 training units**.

## Scope

- Datasets: Movies, Toys, Grocery, Reddit-S.
- Variants: `single_filter`, `context_global_routing`, `no_semantic_propagation`, `no_topological_collaboration` (Clean No Early), `no_semantic_refinement`.
- Training seeds: 42, 43, 44. NC split seed: 42.
- Full MRAGE is not trained in this batch.
- Output root: `outputs/mrage_table4_nc4_final/`; the earlier `outputs/mrage_ablation_nc5/` is not reused or overwritten.

## Reference configurations

Each dataset uses its seed-42 resolved config from `outputs/mrage_nc_benchmark_20261031/`. This is the completed validation-only Full benchmark, whose checkpoint selection/config selection used Validation and did not use Test. The extracted configs are in `full_configs/`; source paths and SHA256 values are in `full_config_sources.json`.

The runner preserves the dataset-specific Full model/task settings, including model width, hop counts, experts, dropout, optimizer, learning rate, weight decay, maximum epochs, early stopping, task loss weights, and `macro_f1_labels`. It changes only the model name/variant, training seed, device, and run-specific artifact paths. Full reference and ablation results remain separate training batches. This setup does not erase the historical Test-based selection history documented for the older adopted configs.

All four target configurations use the fixed MAGB NC split (`dataset_split_seed=42`), original modality features, graph, and validated V7B.1 semantic-cache construction. Run metadata records the split SHA256 and semantic graph identity fingerprint.

## Variant definitions

- **Single Filter:** one shared learnable polynomial filter replaces the four-expert bank and router; Physical orders 0–3 and Semantic orders 0–1 remain.
- **Context-global Routing:** each filter call separately averages Router logits over valid support nodes in FP32, broadcasts the differentiable mean, then applies the original Top-2 selection, selected-item softmax, and balance loss. The six calls are not combined or cached.
- **w/o Private Semantic Filtering:** the two Private Semantic responses and their balance values are zero; Physical Private paths, Early Collaboration, Late refinement, and the semantic neighbors read by Late remain.
- **w/o Topology-guided Collaboration:** Clean No Early. After Private propagation, both Collaborative representations are the exact Private tensors. Early aggregation and C5/C6 are skipped; their balance slots are zero; Late refinement remains active.
- **w/o Semantic-guided Refinement:** Late returns the Collaborative representation directly; Private propagation, Early Collaboration, and final Fusion remain.

## Training and reporting

The launcher runs Validation first for the complete matrix. Only after all requested runs have a Validation-selected checkpoint may the Final Test phase run. The Test phase checks the checkpoint hash and records one Test evaluation. Resume skips complete units; failed validation attempts remain failed unless explicitly archived with `--retry-failed` before a fresh training attempt.

Final per-seed CSV, aggregate CSV, paper tables, progress snapshot, and report are archived under `results/`. Checkpoints, semantic caches, and full training logs stay under `outputs/mrage_table4_nc4_final/`.

Task training loss is the NC task loss from the resolved Full config: main classification cross-entropy, the configured model auxiliary loss (MRAGE routing balance), and the configured unimodal cross-entropy weight. Checkpoints are selected by Validation Accuracy. The primary displayed metric remains Accuracy; Macro-F1 uses the resolved Full config's label set.

Aggregate standard deviations use the sample standard deviation (`ddof=1`). All summary metrics are percentages; `results_per_seed.csv` stores raw metric fractions in `[0,1]`. Failed, incomplete, or untested seeds remain explicit and are not imputed.

## Commands

```bash
python scripts/prepare_mrage_table4_nc4.py
python scripts/run_mrage_table4_nc4.py --devices cuda:0 cuda:1 --dry-run --stage validation
python scripts/run_mrage_table4_nc4.py --devices cuda:0 cuda:1 --stage validation --execute
python scripts/run_mrage_table4_nc4.py --devices cuda:0 cuda:1 --stage final-test --resume --execute
python scripts/summarize_mrage_table4_nc4.py
```

