# Table 4 candidate: Grocery and Reddit-S

Values are mean ± sample standard deviation (percentage points), with completed seed count. Full MRAGE is read from the validation-only benchmark; it was not retrained in this ablation batch.

| Variant | Grocery Accuracy | Grocery Macro-F1 | Reddit-S Accuracy | Reddit-S Macro-F1 |
|---|---:|---:|---:|---:|
| Full MRAGE | 83.11 ± 0.49 (n=3) | 74.78 ± 0.97 (n=3) | 96.53 ± 0.07 (n=3) | 92.20 ± 0.26 (n=3) |
| single_filter | 82.32 ± 0.33 (n=3) | 74.07 ± 0.72 (n=3) | 96.26 ± 0.03 (n=3) | 92.65 ± 0.13 (n=3) |
| context_global_routing | 83.01 ± 0.35 (n=3) | 74.83 ± 0.71 (n=3) | 96.61 ± 0.05 (n=3) | 92.81 ± 0.34 (n=3) |
| no_semantic_propagation | 83.13 ± 0.05 (n=3) | 75.28 ± 0.58 (n=3) | 96.63 ± 0.09 (n=3) | 92.67 ± 0.27 (n=3) |
| no_topological_collaboration | 82.82 ± 0.38 (n=3) | 74.39 ± 0.87 (n=3) | 96.51 ± 0.05 (n=3) | 92.78 ± 0.33 (n=3) |
| no_semantic_refinement | 82.89 ± 0.07 (n=3) | 74.01 ± 0.71 (n=3) | 96.39 ± 0.07 (n=3) | 91.67 ± 0.37 (n=3) |
