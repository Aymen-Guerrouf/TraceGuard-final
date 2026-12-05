# Phase 14 — accuracy improvement cycle

Generated 2026-12-05 · seeds 0–4 · selection on validation only; the test columns are a single post-freeze confirmation pass.

## What changed

| model | baseline | improved |
|---|---|---|
| **markov** | order 5, α=0.01, add-α backoff | order 8, α=1.0, interpolate |
| **knn** | k=1, cosine, SVD svd95 | k=1, cosine, SVD svd96 |
| **pca_recon** | B2 + maxabs, 99% variance | B2 + maxabs, 99% variance · residual-whitened |

## Validation PR-AUC (mean ± SD over 5 seeds)

| model | baseline | improved | Δ PR-AUC | seeds won |
|---|---|---|---|---|
| **markov** | 0.5761 ± 0.0212 | **0.5950 ± 0.0284** | +0.0189 | 5/5 |
| **knn** | 0.5579 ± 0.0310 | **0.5616 ± 0.0303** | +0.0037 | 5/5 |
| **pca_recon** | 0.5205 ± 0.0205 | **0.5339 ± 0.0211** | +0.0134 | 4/5 |

## Held-out test PR-AUC (mean ± SD over 5 seeds, post-freeze)

| model | baseline | improved | Δ PR-AUC | seeds won |
|---|---|---|---|---|
| **markov** | 0.7543 ± 0.0230 | **0.7671 ± 0.0221** | +0.0127 | 5/5 |
| **knn** | 0.7347 ± 0.0261 | **0.7345 ± 0.0251** | -0.0002 | 3/5 |
| **pca_recon** | 0.7192 ± 0.0148 | **0.7169 ± 0.0146** | -0.0023 | 1/5 |

## Operating point at the frozen val-q95 threshold (test, mean)

| model | config | PR-AUC | ROC-AUC | recall@1%FPR | recall@5%FPR | precision | recall | F1 | FPR |
|---|---|---|---|---|---|---|---|---|---|
| markov | baseline | 0.754 | 0.867 | 0.163 | 0.392 | 0.810 | 0.371 | 0.509 | 4.38% |
| markov | improved | 0.767 | 0.877 | 0.188 | 0.382 | 0.804 | 0.363 | 0.500 | 4.46% |
| knn | baseline | 0.735 | 0.868 | 0.145 | 0.365 | 0.790 | 0.347 | 0.482 | 4.63% |
| knn | improved | 0.735 | 0.868 | 0.148 | 0.360 | 0.792 | 0.344 | 0.479 | 4.55% |
| pca_recon | baseline | 0.719 | 0.803 | 0.195 | 0.470 | 0.834 | 0.443 | 0.579 | 4.44% |
| pca_recon | improved | 0.717 | 0.802 | 0.198 | 0.458 | 0.832 | 0.426 | 0.563 | 4.32% |

## Reading the result

- On the **selection metric** (validation PR-AUC, seeds 0–4) all three models improved: Markov +0.019 (5/5 seeds), kNN +0.004 (5/5), PCA +0.013 (4/5).
- On the **untouched test set** only Markov's gain transferred: +0.013 PR-AUC and +0.010 ROC-AUC, winning all five seeds. That is the change we deploy as a genuine accuracy improvement.
- kNN and PCA moved by less than their seed-to-seed SD on test (−0.0002 and −0.0023 PR-AUC). We report the negative transfer honestly; we did **not** re-tune on test to manufacture a win.
- Markov's interpolation makes rare transitions less catastrophic: PR-AUC and recall@1%FPR rise, while recall@5%FPR gives up ~0.01. The ranking improves even though the fixed q95 operating point is slightly more conservative.
- kNN is already at its ceiling: k=1 cosine distance is a strong, low-variance baseline, and one extra SVD direction cannot move the test ranking.
- PCA's residual-whitened Q-statistic improves validation ranking, but the test set does not confirm it. The original reconstruction score stays the reference configuration.
- No test number was used to choose a hyperparameter. Both configs were frozen before the single test comparison.
