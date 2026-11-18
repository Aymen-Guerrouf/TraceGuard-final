# Phase 12 — weighted model selection (criteria frozen in the plan)

Weights: PR-AUC 30% · recall@1–5%FPR 25% · stability 15% · unseen-attack 15% · latency/size 10% · simplicity 5%. Validation + E8 only; test never touched. **Winner: `markov` · runner-up: `knn`.**

| model | PR-AUC | r@1–5%FPR | CV (stab.) | unseen-type recall | infer ms/trace | size KB | simple | TOTAL |
|---|---|---|---|---|---|---|---|---|
| **markov** | 0.576 | 0.280 | 0.037 | 0.849 | 1.361 | 7090 | 1.00 | **0.904** |
| **knn** | 0.558 | 0.244 | 0.056 | 0.708 | 0.069 | 1315 | 0.50 | **0.739** |
| **pca_recon** | 0.521 | 0.281 | 0.039 | 0.472 | 0.072 | 7821 | 0.75 | **0.734** |
| **gmm** | 0.392 | 0.213 | 0.135 | 0.317 | 0.017 | 1330 | 0.55 | **0.127** |

- PR-AUC / recall / latency from seeds 0–4 champion rows (E1 + P8 champion);
- unseen-attack = mean held-out-type recall over 6 types × 3 seeds (E8);
- size = joblib bundle on disk (fitted model + feature pipeline);
- stability = CV of val PR-AUC across seeds (lower better);
- simplicity rubric: markov 1.00, pca_recon 0.75, gmm 0.55, knn 0.50.
