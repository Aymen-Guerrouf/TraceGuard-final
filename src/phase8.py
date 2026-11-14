"""Phase 8 — sequence models: smoothed order-k Markov chains (E4/E5) + optional HMM.

Run:  python -m src.phase8 mgrid|hgrid|e4|e5|champion|all

Experiments (plan Phase 8)
--------------------------
  mgrid    : Markov grid — k ∈ {1,2,3,5} × α ∈ {0.01,0.1,1} × backoff {on,off},
             aggregation = mean, seed 0                          (24 rows, fast)
  hgrid    : HMM grid — states ∈ {5,10,20}, seed 0 + champion seeds 0–4
             (SLOW: ~2 min per fit)
  e4       : effect of order k — best (α, backoff) fixed, k varied, seeds 0–4
  e5       : effect of aggregation — best (k, α, backoff) fixed,
             aggregation ∈ {mean, max, top5_mean, top10_mean, frac_rare}, seeds 0–4
  champion : best full Markov config × seeds 0–4 (the Phase-12 candidate)

All rows: rep C (raw sequences), threshold val_q95, metrics on validation.
"""
from __future__ import annotations

import argparse
import json
from itertools import product

from src.data import PROJECT_ROOT
from src.scoring import grid_search, load_results, run_experiment, select_best_params

SEEDS = [0, 1, 2, 3, 4]
BEST_JSON = PROJECT_ROOT / "reports" / "phase8_best_configs.json"

# rep C consumes raw sequences; scaler/reducer are inert for it (kept for cache tags)
BASE = dict(dataset="adfa", rep="C", scaler="maxabs", reducer=None,
            threshold_strategy="val_q95", eval_split="val")

MARKOV_GRID = [dict(k=k, alpha=a, backoff=b, aggregation="mean")
               for k, a, b in product([1, 2, 3, 5], [0.01, 0.1, 1.0], [True, False])]
HMM_GRID = [dict(n_components=c) for c in [5, 10, 20]]
AGGREGATIONS = ["mean", "max", "top5_mean", "top10_mean", "frac_rare"]
ORDERS = [1, 2, 3, 5]


def build_best_json() -> dict:
    """Best per model from the P8 grid log (mean val PR-AUC)."""
    df = load_results()
    g = df[df["tag"] == "P8 grid"].rename(columns={"hyperparams_json": "params"})
    if g.empty:
        raise SystemExit("no P8 grid rows in results.csv — run `python -m src.phase8 mgrid`")
    per_rep = select_best_params(g, group=("model", "representation"))
    best: dict = {}
    for model in ("markov", "hmm"):
        sub = per_rep[per_rep["model"] == model]
        if len(sub) == 0:
            continue
        b = sub.loc[sub["pr_auc"].idxmax()]
        best[model] = {"best_params": json.loads(b["params"]),
                       "pr_auc": float(b["pr_auc"]), "roc_auc": float(b["roc_auc"])}
    BEST_JSON.write_text(json.dumps(best, indent=1))
    for m, i in best.items():
        print(f"best {m}: {json.dumps(i['best_params'])}  pr={i['pr_auc']:.3f}")
    return best


def run_mgrid() -> dict:
    grid_search({**BASE, "seed": 0, "model": "markov"},
                [dict(model_params=g) for g in MARKOV_GRID],
                note="P8 grid|model=markov")
    return build_best_json()


def run_hgrid() -> dict:
    """HMM grid (seed 0) — SLOW (~2 min per fit)."""
    grid_search({**BASE, "seed": 0, "model": "hmm"},
                [dict(model_params=g) for g in HMM_GRID],
                note="P8 grid|model=hmm")
    best = build_best_json()
    if "hmm" in best:
        for seed in SEEDS:
            run_experiment({**BASE, "seed": seed, "model": "hmm",
                            "model_params": best["hmm"]["best_params"],
                            "notes": "P8 champion"})
    return best


def run_e4(best: dict) -> None:
    """E4 — effect of the order k (best α/backoff fixed, aggregation=mean)."""
    p = best["markov"]["best_params"]
    fixed = {"alpha": p["alpha"], "backoff": p["backoff"], "aggregation": "mean"}
    for k in ORDERS:
        for seed in SEEDS:
            r = run_experiment({**BASE, "seed": seed, "model": "markov",
                                "model_params": {**fixed, "k": k},
                                "notes": "E4 order-effect"})
            print(f"E4 k={k} seed {seed}  pr={r['metrics']['pr_auc']:.3f} "
                  f"r@5={r['recall_at_5fpr']:.3f}")


def run_e5(best: dict) -> None:
    """E5 — effect of the trace-level aggregation rule (best k/α/backoff fixed)."""
    p = best["markov"]["best_params"]
    fixed = {"k": p["k"], "alpha": p["alpha"], "backoff": p["backoff"]}
    for agg in AGGREGATIONS:
        for seed in SEEDS:
            r = run_experiment({**BASE, "seed": seed, "model": "markov",
                                "model_params": {**fixed, "aggregation": agg},
                                "notes": "E5 aggregation-effect"})
            print(f"E5 agg={agg:<10} seed {seed}  pr={r['metrics']['pr_auc']:.3f} "
                  f"r@5={r['recall_at_5fpr']:.3f}")


def run_champion(best: dict) -> None:
    """Best full Markov config × seeds 0–4 (the Phase-12 candidate)."""
    for seed in SEEDS:
        r = run_experiment({**BASE, "seed": seed, "model": "markov",
                            "model_params": best["markov"]["best_params"],
                            "notes": "P8 champion"})
        print(f"champion markov seed {seed}  pr={r['metrics']['pr_auc']:.3f} "
              f"r@5={r['recall_at_5fpr']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 8 experiments (E4/E5, Markov/HMM)")
    ap.add_argument("task", nargs="?", default="all",
                    choices=["mgrid", "hgrid", "e4", "e5", "champion", "all"])
    args = ap.parse_args()

    best = None
    if args.task in ("mgrid", "all"):
        best = run_mgrid()
    if args.task in ("e4", "e5", "champion", "all") and best is None:
        best = build_best_json()
    if args.task in ("hgrid", "all"):
        run_hgrid()
    if args.task in ("e4", "all"):
        run_e4(best)
    if args.task in ("e5", "all"):
        run_e5(best)
    if args.task in ("champion", "all"):
        run_champion(best)
