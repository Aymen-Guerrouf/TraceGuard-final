"""Phase 7 — one-class detectors: plan grids + experiments E1–E3.

Run:  python -m src.phase7 grid|e1|e2|e3|all

Experiment map (plan §7.3–7.4)
------------------------------
  P7 grid : per model × rep {A, B2} × the plan's hyperparameter grid,
            seed 0, threshold val_q95, metrics on validation
  E1      : leaderboard — best config per model (best rep), seeds 0–4
  E2      : representation ablation A / B2 / B3 / A+B for IF / OCSVM / GMM / PCA,
            seeds 0–4 (per-rep best hyperparams; OCSVM gamma re-tuned per rep)
  E3      : scaler (none/standard/maxabs) × reducer (none/svd95) on rep A, seed 0
            (pca_recon excluded — it is itself a PCA)

Every row goes through run_experiment -> reports/results.csv. Best configs are
persisted to reports/phase7_best_configs.json so later phases can reuse them.
Selection metric: validation PR-AUC (threshold-free, imbalance-appropriate).
"""
from __future__ import annotations

import argparse
import json
from itertools import product

import pandas as pd

from src.data import PROJECT_ROOT
from src.scoring import grid_search, load_results, run_experiment, select_best_params

SEEDS = [0, 1, 2, 3, 4]
BEST_JSON = PROJECT_ROOT / "reports" / "phase7_best_configs.json"

BASE = dict(dataset="adfa", scaler="maxabs", threshold_strategy="val_q95", eval_split="val")

# distance/density models get SVD pre-reduction (plan §7.2 + Phase-5 evidence)
SEARCH_SETUP = {
    "iforest":   {"reps": ["A", "B2"], "reducer": None},
    "ocsvm":     {"reps": ["A", "B2"], "reducer": "svd95"},
    "lof":       {"reps": ["A", "B2"], "reducer": "svd95"},
    "knn":       {"reps": ["A", "B2"], "reducer": "svd95"},
    "pca_recon": {"reps": ["A", "B2"], "reducer": None},
    "gmm":       {"reps": ["A", "B2"], "reducer": "svd95"},
}

# plan §7.3 hyperparameter grids (verbatim)
GRIDS = {
    "iforest": lambda: [dict(n_estimators=n, max_samples=m)
                        for n, m in product([100, 300], [256, "auto"])],
    "ocsvm":   lambda: [dict(nu=nu, gamma=g)
                        for nu, g in product([0.01, 0.05, 0.1], ["scale", 1e-3, 1e-2])],
    "lof":     lambda: [dict(n_neighbors=k, metric=m)
                        for k, m in product([10, 20, 50], ["euclidean", "cosine"])],
    "knn":     lambda: [dict(k=k, metric=m)
                        for k, m in product([1, 5, 10], ["euclidean", "cosine"])],
    "pca_recon": lambda: [dict(var_target=t, max_components=None) for t in [0.90, 0.95, 0.99]],
    "gmm":     lambda: [dict(n_components=c, covariance_type=cv)
                        for c, cv in product([2, 4, 8, 16], ["diag", "full"])],
}

E2_MODELS = ["iforest", "ocsvm", "gmm", "pca_recon"]
E2_REPS = ["A", "B2", "B3", "AB"]
E3_MODELS = ["iforest", "ocsvm", "lof", "knn", "gmm"]


# --------------------------------------------------------------------------- #
def build_best_json() -> dict:
    """Rebuild the best-config table from the results.csv log (tags P7 grid/mini).

    Selection: mean validation PR-AUC across all logged rows of that
    (model, rep, hyperparams) cell — threshold-free and seed-agnostic.
    """
    df = load_results()
    g = df[df["tag"].isin(["P7 grid", "P7 mini"])].rename(
        columns={"representation": "rep", "hyperparams_json": "params"})
    if g.empty:
        raise SystemExit("no P7 grid rows in results.csv — run `python -m src.phase7 grid`")
    per_rep = select_best_params(g)

    best: dict = {}
    for model in SEARCH_SETUP:
        sub = per_rep[per_rep["model"] == model]
        reps = {row["rep"]: {"params": json.loads(row["params"]),
                             "pr_auc": float(row["pr_auc"]),
                             "roc_auc": float(row["roc_auc"]),
                             "recall_at_5fpr": float(row["recall_at_5fpr"])}
                for _, row in sub.iterrows()}
        b = sub.loc[sub["pr_auc"].idxmax()]
        best[model] = {"best_rep": b["rep"], "best_params": json.loads(b["params"]),
                       "reducer": SEARCH_SETUP[model]["reducer"], "reps": reps}
    BEST_JSON.write_text(json.dumps(best, indent=1))
    print("best per model (mean val PR-AUC over logged grid rows):")
    for m, i in best.items():
        print(f"  {m:<9} rep={i['best_rep']:<3} {json.dumps(i['best_params'])} "
              f"pr={i['reps'][i['best_rep']]['pr_auc']:.3f} r@5={i['reps'][i['best_rep']]['recall_at_5fpr']:.3f}")
    return best


def run_grid_search() -> dict:
    """All models × reps {A, B2} × plan grid on seed 0; persist best configs."""
    for model, setup in SEARCH_SETUP.items():
        for rep in setup["reps"]:
            base = {**BASE, "seed": 0, "model": model, "rep": rep,
                    "reducer": setup["reducer"]}
            grid_search(base, [dict(model_params=g) for g in GRIDS[model]()],
                        note=f"P7 grid|model={model}|rep={rep}")
    return build_best_json()


def run_e1(best: dict) -> None:
    """Leaderboard: best config per model over seeds 0–4."""
    for model, info in best.items():
        cfg = {**BASE, "model": model, "rep": info["best_rep"],
               "reducer": info["reducer"], "model_params": info["best_params"]}
        for seed in SEEDS:
            r = run_experiment({**cfg, "seed": seed, "notes": "E1 leaderboard"})
            print(f"E1 {model:<9} seed {seed}  pr={r['metrics']['pr_auc']:.3f} "
                  f"r@5={r['recall_at_5fpr']:.3f}")


# --------------------------------------------------------------------------- #
def _ocsvm_params_for(best: dict, rep: str) -> dict:
    """Best OCSVM params for a rep: from the grid log (A/B2) or a 3-point gamma
    mini-search at the best nu (B3/AB), reusing any mini rows already logged."""
    if rep in best["ocsvm"]["reps"]:
        return best["ocsvm"]["reps"][rep]["params"]
    df = load_results()
    m = df[(df["tag"] == "P7 mini") & (df["model"] == "ocsvm")
           & (df["representation"] == rep)].rename(columns={"hyperparams_json": "params"})
    if len(m) == 0:
        mini = grid_search(
            {**BASE, "seed": 0, "model": "ocsvm", "rep": rep, "reducer": "svd95"},
            [dict(model_params=dict(nu=best["ocsvm"]["best_params"]["nu"], gamma=g))
             for g in ["scale", 1e-3, 1e-2]],
            note=f"P7 mini|model=ocsvm|rep={rep}")
        m = mini.rename(columns={"rep": "representation"})
    sub = select_best_params(m)
    return json.loads(sub.loc[sub["pr_auc"].idxmax(), "params"])


def _gmm_params_for(best: dict, rep: str) -> dict:
    if rep in best["gmm"]["reps"]:
        return best["gmm"]["reps"][rep]["params"]
    p = dict(best["gmm"]["reps"].get("B2", best["gmm"])["params"]) \
        if "B2" in best["gmm"]["reps"] else dict(best["gmm"]["best_params"])
    if p.get("covariance_type") == "full":
        p["covariance_type"] = "diag"  # full cov degenerate at d≈300+ with n≈2000
    return p


def run_e2(best: dict) -> None:
    """Representation ablation A / B2 / B3 / A+B for IF / OCSVM / GMM / PCA."""
    for model in E2_MODELS:
        for rep in E2_REPS:
            if model == "ocsvm":
                params, reducer = _ocsvm_params_for(best, rep), "svd95"
            elif model == "gmm":
                params, reducer = _gmm_params_for(best, rep), "svd95"
            else:
                params = best[model]["reps"].get(rep, {}).get("params") \
                    or best[model]["best_params"]
                reducer = SEARCH_SETUP[model]["reducer"]
            for seed in SEEDS:
                r = run_experiment({**BASE, "seed": seed, "model": model, "rep": rep,
                                    "reducer": reducer, "model_params": params,
                                    "notes": "E2 rep-ablation"})
                print(f"E2 {model:<9} rep={rep:<3} seed {seed}  pr={r['metrics']['pr_auc']:.3f}")


def run_e3(best: dict) -> None:
    """Scaler × reducer ablation on rep A, seed 0 (pca_recon excluded)."""
    for model in E3_MODELS:
        params = best[model]["reps"]["A"]["params"]
        for scaler in ["none", "standard", "maxabs"]:
            for reducer in [None, "svd95"]:
                r = run_experiment({**BASE, "seed": 0, "model": model, "rep": "A",
                                    "scaler": scaler, "reducer": reducer,
                                    "model_params": params,
                                    "notes": "E3 scaling-reduction"})
                print(f"E3 {model:<9} {scaler:<8} +{str(reducer):<5}  "
                      f"pr={r['metrics']['pr_auc']:.3f} r@5={r['recall_at_5fpr']:.3f}")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 7 experiments (E1–E3)")
    ap.add_argument("task", nargs="?", default="all",
                    choices=["grid", "e1", "e2", "e3", "all"])
    args = ap.parse_args()

    if args.task in ("grid", "all"):
        run_grid_search()
    best = build_best_json()

    if args.task in ("e1", "all"):
        run_e1(best)
    if args.task in ("e2", "all"):
        run_e2(best)
    if args.task in ("e3", "all"):
        run_e3(best)
