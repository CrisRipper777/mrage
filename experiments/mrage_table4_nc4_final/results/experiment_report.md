# MRAGE Table 4 NC experiment report

## Scope and protocol

- GPUs requested for this stage: `cuda:0`.
- Training source commit(s): `929d83636aa50f78cc30c856a39273e595ef280b`.
- Devices recorded across completed runs: `cuda:0, cuda:1`; Final Test ran on GPU 0.
- User-requested datasets: Movies, Toys, Grocery, Reddit-S. ele-fashion is intentionally excluded.
- Variants: single_filter, context_global_routing, no_semantic_propagation, clean no_topological_collaboration, and no_semantic_refinement.
- Seeds: 42, 43, 44; fixed NC split seed 42; Best Validation Accuracy selects the checkpoint; Final Test is evaluated once after validation is complete.
- Full MRAGE is not trained in this batch. Its per-dataset validation-only benchmark configs are recorded in `experiments/mrage_table4_nc4_final/full_config_sources.json`.
- This rerun does not erase earlier adopted-config Test-based selection history; the Full reference remains a separate validation-only benchmark batch.
- Macro-F1 uses each resolved Full config's `task.macro_f1_labels` setting; raw per-run values are retained as 0–1 in `results_per_seed.csv`.
- The Full references use `balance_weight=0.01`, task `aux_weight=1.0`, and task `unimodal_weight=0.3`: main CE + 0.3 × mean(Text/Visual CE) + 1.0 × MRAGE balance loss. Per-seed records include realized model/head parameter counts and effective optimizer values.

## Implementation and verification

- Context-global Routing averages the four router logits over valid support nodes independently for each filter call in FP32, keeps the average differentiable, then applies the existing Top-2 and load-balance calculation. The hook is used in training and evaluation.
- Clean No Early returns each Private representation directly to Late refinement and bypasses Early aggregation and both collaborative C5/C6 expert calls. Their two zero balance values remain in the six-slot mean.
- Formal MRAGE forward was refactored only to extract the collaborative stage; parity tests compare outputs, auxiliary losses, unimodal logits, and parameter gradients.
- Focused synthetic implementation tests passed (18 tests). GPU 0 real-data Validation/checkpoint smoke runs passed for Single Filter, Context-global Routing, and Clean No Early; each used 2 epochs and Test evaluation count remained zero.

## Progress

- Status counts: `{"final_test_complete": 60}`.
- Detailed progress: [`progress.md`](/hdd1/DataInHere/YHF/mrage/outputs/mrage_table4_nc4_final/progress.md).
- Run logs: `/hdd1/DataInHere/YHF/mrage/outputs/mrage_table4_nc4_final/_logs`; checkpoints and per-seed records are under dataset/variant/config-hash/seed directories.

## Results and limitations

- Aggregate test results use the three seeds available in persisted Test metrics; standard deviations use sample ddof=1. Missing, failed, or not-yet-tested seeds remain visible in the CSV and are not imputed.
- Per-seed and aggregate results are in `results_per_seed.csv` and `nc5_ablation_summary.csv`; the two-dataset paper candidate and expanded table are generated alongside them.

## Failed attempts and recovery

2 initial Validation attempt(s) failed and were archived before retry. Their corresponding seeds were retrained on GPU 0 using unchanged configs and seeds.
- `_failed_attempts/Grocery/nc/mrage_ablation/7bb5ae01929b5fd0/seed-44`: RuntimeError('training process exited with code 1'); CUDA error: `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 18.00 MiB. GPU 1 has a total capacity of 23.69 GiB of which 5.00 MiB is free. Process 129564 has 1.83 GiB memory in use. Process 929323 has 18.90 GiB memory in use. Including non-PyTorch memory, this process has 1.55 GiB memory in use. Process 3469211 has 1.37 GiB memory in use. Of the allocated memory 1.08 GiB is allocated by PyTorch, and 165.07 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://pytorch.org/docs/stable/notes/cuda.html#environment-variables)`
- `_failed_attempts/Grocery/nc/mrage_ablation/8c282c0e3832402d/seed-42`: RuntimeError('training process exited with code 1'); CUDA error: `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 1 has a total capacity of 23.69 GiB of which 21.00 MiB is free. Process 129564 has 1.83 GiB memory in use. Process 929323 has 18.90 GiB memory in use. Process 3467316 has 1.62 GiB memory in use. Including non-PyTorch memory, this process has 1.29 GiB memory in use. Of the allocated memory 865.09 MiB is allocated by PyTorch, and 144.91 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://pytorch.org/docs/stable/notes/cuda.html#environment-variables)`

## Test metrics

| Dataset | Variant | Test Accuracy | Test Macro-F1 |
|---|---|---:|---:|
| Movies | single_filter | 53.89 ± 0.45 (n=3) | 47.41 ± 1.53 (n=3) |
| Movies | context_global_routing | 54.95 ± 0.25 (n=3) | 48.89 ± 0.69 (n=3) |
| Movies | no_semantic_propagation | 55.36 ± 0.65 (n=3) | 47.76 ± 0.42 (n=3) |
| Movies | no_topological_collaboration | 54.54 ± 1.33 (n=3) | 48.06 ± 1.02 (n=3) |
| Movies | no_semantic_refinement | 54.53 ± 0.59 (n=3) | 47.41 ± 0.89 (n=3) |
| Toys | single_filter | 78.25 ± 0.18 (n=3) | 75.56 ± 0.09 (n=3) |
| Toys | context_global_routing | 78.98 ± 0.22 (n=3) | 76.28 ± 0.18 (n=3) |
| Toys | no_semantic_propagation | 78.68 ± 0.30 (n=3) | 75.82 ± 0.19 (n=3) |
| Toys | no_topological_collaboration | 78.92 ± 0.92 (n=3) | 75.87 ± 0.89 (n=3) |
| Toys | no_semantic_refinement | 79.17 ± 0.32 (n=3) | 76.34 ± 0.20 (n=3) |
| Grocery | single_filter | 82.32 ± 0.33 (n=3) | 74.07 ± 0.72 (n=3) |
| Grocery | context_global_routing | 83.01 ± 0.35 (n=3) | 74.83 ± 0.71 (n=3) |
| Grocery | no_semantic_propagation | 83.13 ± 0.05 (n=3) | 75.28 ± 0.58 (n=3) |
| Grocery | no_topological_collaboration | 82.82 ± 0.38 (n=3) | 74.39 ± 0.87 (n=3) |
| Grocery | no_semantic_refinement | 82.89 ± 0.07 (n=3) | 74.01 ± 0.71 (n=3) |
| Reddit-S | single_filter | 96.26 ± 0.03 (n=3) | 92.65 ± 0.13 (n=3) |
| Reddit-S | context_global_routing | 96.61 ± 0.05 (n=3) | 92.81 ± 0.34 (n=3) |
| Reddit-S | no_semantic_propagation | 96.63 ± 0.09 (n=3) | 92.67 ± 0.27 (n=3) |
| Reddit-S | no_topological_collaboration | 96.51 ± 0.05 (n=3) | 92.78 ± 0.33 (n=3) |
| Reddit-S | no_semantic_refinement | 96.39 ± 0.07 (n=3) | 91.67 ± 0.37 (n=3) |

## Split and semantic-cache identities

| Dataset | NC split SHA256 | Semantic graph identity |
|---|---|---|
| Movies | `9089d5eb1d5a3edeae46bd9296e4f85815fccf8e489452bc87a2126a88546211` | `c3707e488389164e664bff86da4eedd5851ca1cece455e07390e3f95f827e1bd` |
| Toys | `cc0633526581d9281d0a92fa50d989309f8b81b982305409d3034f10a28e41d2` | `6f19b3748f8d53a827c5f98cb400eb44a46bdcce579350d95ba034283b45bad7` |
| Grocery | `3ca4581592fcb705b42672b18412375d33bf6109c72e4714786066878a54d58e` | `3d28632860c3d7108f2b172c179c1e1d26d1790d331fe77b2aec002eacd2f523` |
| Reddit-S | `2154e82ef061de9d3c018aa19674ea6e2220953f272bedebb1559396e43750a5` | `d474a8683253dbd83584e091c75842a9b8490d3baebfe3567f6bf54f68badaf4` |

## Difference from the validation-only Full reference

Positive values favor the ablation; differences are percentage points in Test means. Full comes from the separate validation-only benchmark and was not retrained here.

| Dataset | Variant | Accuracy Δ | Macro-F1 Δ |
|---|---|---:|---:|
| Movies | single_filter | -0.79 | -0.51 |
| Movies | context_global_routing | +0.27 | +0.97 |
| Movies | no_semantic_propagation | +0.68 | -0.16 |
| Movies | no_topological_collaboration | -0.14 | +0.13 |
| Movies | no_semantic_refinement | -0.15 | -0.51 |
| Toys | single_filter | -0.94 | -0.79 |
| Toys | context_global_routing | -0.21 | -0.08 |
| Toys | no_semantic_propagation | -0.51 | -0.53 |
| Toys | no_topological_collaboration | -0.27 | -0.49 |
| Toys | no_semantic_refinement | -0.02 | -0.02 |
| Grocery | single_filter | -0.79 | -0.71 |
| Grocery | context_global_routing | -0.11 | +0.05 |
| Grocery | no_semantic_propagation | +0.02 | +0.50 |
| Grocery | no_topological_collaboration | -0.29 | -0.39 |
| Grocery | no_semantic_refinement | -0.22 | -0.77 |
| Reddit-S | single_filter | -0.27 | +0.45 |
| Reddit-S | context_global_routing | +0.08 | +0.61 |
| Reddit-S | no_semantic_propagation | +0.10 | +0.47 |
| Reddit-S | no_topological_collaboration | -0.02 | +0.58 |
| Reddit-S | no_semantic_refinement | -0.14 | -0.53 |

## Archived review files

Small reports and CSVs are also copied into `experiments/mrage_table4_nc4_final/results/` for version control. Large checkpoints, semantic caches, and training logs remain under the output root.
