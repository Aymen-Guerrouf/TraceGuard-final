"""Phase 9 — ablations and threshold study: E6 (thresholds), E7 (train size), E8 (LOTO).

Run:  python -m src.phase9 e6|e7|e8|all

Experiments (plan Phase 9)
--------------------------
  E6  thresholds : top-4 models (markov, knn, pca_recon, gmm), seeds 0-4;
                   ONE fit+score per (model, seed), evaluated at three
                   threshold strategies: val_q95 / val_q99 / val_best_f1.
                   3 logged rows per fit (60 rows).
  E7  train size : top-3 models × train_frac {10, 25, 50, 100}% × seeds 0-4.
                   Nested deterministic subsample (10% ⊂ 25% ⊂ 50%).
  E8  LOTO       : leave-one-attack-type-out for the top-3 models, seeds 0-2.
                   Threshold (best-F1) tuned on validation WITHOUT the held-out
                   type; recall of the held-out type reported on its test share
                   (70%), its val share (30%) and both combined.

Uses each model's champion config from reports/phase7_best_configs.json and
phase8_best_configs.json — the exact configs behind the E1/P8-champion numbers.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.data import PROCESSED_DIR, PROJECT_ROOT
from src.features import build_features
from src.metrics import evaluate, recall_at_fpr, threshold_best_f1
from src.models import make_model
from src.scoring import log_result, pick_threshold, run_experiment

SEEDS = [0, 1, 2, 3, 4]
SEEDS_E8 = [0, 1, 2]

_P7 = json.load(open(PROJECT_ROOT / "reports" / "phase7_best_configs.json"))
_P8 = json.load(open(PROJECT_ROOT / "reports" / "phase8_best_configs.json"))

# champion configs exactly as they produced the leaderboard rows
CHAMP = {
    "markov": dict(model="markov", rep="C", scaler="maxabs", reducer=None,
                   model_params=_P8["markov"]["best_params"]),
    "knn": dict(model="knn", rep="A", scaler="maxabs", reducer="svd95",
                model_params=_P7["knn"]["best_params"]),
    "pca_recon": dict(model="pca_recon", rep="B2", scaler="maxabs", reducer=None,
                      model_params=_P7["pca_recon"]["best_params"]),
    "gmm": dict(model="gmm", rep="A", scaler="maxabs", reducer="svd95",
                model_params=_P7["gmm"]["best_params"]),
}
E6_MODELS = ["markov", "knn", "pca_recon", "gmm"]
E7_MODELS = ["markov", "knn", "pca_recon"]
E8_MODELS = ["markov", "knn", "pca_recon"]
FRACS = [0.10, 0.25, 0.50, 1.00]
STRATEGIES = ["val_q95", "val_q99", "val_best_f1"]


# --------------------------------------------------------------------------- #
# E6 — threshold strategies (one fit, three operating points)
# --------------------------------------------------------------------------- #
def run_e6() -> pd.DataFrame:
    for model in E6_MODELS:
        cfg = CHAMP[model]
        for seed in SEEDS:
            r = run_experiment({**cfg, "seed": seed, "log": False})
            s, yv = r["scores_val"], r["y_val"]
            for strategy in STRATEGIES:
                thr = pick_threshold(strategy, s, yv)
                ev = evaluate(yv, s, thr)
                row = {**r["row"], "threshold_strategy": strategy,
                       "precision": ev["precision"], "recall": ev["recall"],
                       "f1": ev["f1"], "fpr": ev["fpr"],
                       "notes": f"E6 thresholds|model={model}|thr={thr:.3f}"}
                log_result(row)
            print(f"E6 {model:<9} seed {seed} done (3 rows)")
    return summarize_e6()


def summarize_e6() -> pd.DataFrame:
    from src.scoring import load_results
    df = load_results()
    e6 = df[df["tag"] == "E6 thresholds"]
    g = (e6.groupby(["model", "threshold_strategy"])
           .agg(precision=("precision", "mean"), recall=("recall", "mean"),
                f1=("f1", "mean"), fpr=("fpr", "mean"), pr_auc=("pr_auc", "mean"))
           .round(3))
    print("\nE6 — operating points (mean over seeds 0-4):")
    print(g.to_string())
    return g


# --------------------------------------------------------------------------- #
# E7 — training-set size (learning curve)
# --------------------------------------------------------------------------- #
def run_e7() -> pd.DataFrame:
    for model in E7_MODELS:
        cfg = CHAMP[model]
        for frac in FRACS:
            for seed in SEEDS:
                r = run_experiment({**cfg, "seed": seed, "train_frac": frac,
                                    "notes": f"E7 train-size|frac={frac}"})
                print(f"E7 {model:<9} frac={frac:<4} seed {seed}  "
                      f"pr={r['metrics']['pr_auc']:.3f} r@5={r['recall_at_5fpr']:.3f} "
                      f"train={r['row']['train_time_s']:.1f}s")
    from src.scoring import load_results
    df = load_results()
    e7 = df[df["tag"] == "E7 train-size"].copy()
    e7["frac"] = e7["notes"].str.extract(r"frac=([\d.]+)").astype(float)
    g = e7.groupby(["model", "frac"]).pr_auc.agg(["mean", "std"]).round(3)
    print("\nE7 — PR-AUC vs train size:")
    print(g.to_string())
    return g


# --------------------------------------------------------------------------- #
# E8 — leave-one-attack-type-out (threshold tuned without the held-out type)
# --------------------------------------------------------------------------- #
def run_e8() -> pd.DataFrame:
    df = pd.read_pickle(PROCESSED_DIR / "adfa_traces.pkl")
    types = sorted(df[df.label == 1].attack_type.unique())

    for model in E8_MODELS:
        cfg = CHAMP[model]
        for seed in SEEDS_E8:
            feats = build_features(rep=cfg["rep"], seed=seed, scaler=cfg["scaler"],
                                   reducer=cfg["reducer"], dataset="adfa")
            X = {s: feats.get(f"X_{s}") for s in ("train", "val", "test")}  # None for rep C
            model_obj = make_model(cfg["model"], cfg["model_params"])
            model_obj.fit(X["train"], feats.get("tokens_train"))
            s_val = np.asarray(model_obj.score(X["val"], feats.get("tokens_val")), float)
            s_test = np.asarray(model_obj.score(X["test"], feats.get("tokens_test")), float)
            y_val, y_test = feats["y_val"], feats["y_test"]
            t_val = df.set_index("trace_id").loc[feats["ids_val"]].attack_type.to_numpy()
            t_test = df.set_index("trace_id").loc[feats["ids_test"]].attack_type.to_numpy()

            for T in types:
                keep = ~((y_val == 1) & (t_val == T))      # tune WITHOUT the held-out type
                thr = threshold_best_f1(y_val[keep], s_val[keep])
                m_t = (y_test == 1) & (t_test == T)
                m_v = (y_val == 1) & (t_val == T)
                rec_test = float((s_test[m_t] >= thr).mean())
                rec_val = float((s_val[m_v] >= thr).mean())
                ev = evaluate(y_test, s_test, thr)
                row = {
                    "dataset": "adfa", "seed": seed, "model": cfg["model"],
                    "representation": cfg["rep"],
                    "preprocessing": f"{cfg['scaler']}+{cfg['reducer'] or 'none'}",
                    "hyperparams_json": json.dumps(cfg["model_params"], sort_keys=True),
                    "threshold_strategy": "val_best_f1",
                    "roc_auc": ev["roc_auc"], "pr_auc": ev["pr_auc"],
                    "precision": ev["precision"], "recall": ev["recall"],
                    "f1": ev["f1"], "fpr": ev["fpr"],
                    "recall_at_1fpr": float("nan"), "recall_at_5fpr": float("nan"),
                    "train_time_s": float("nan"), "infer_ms_per_trace": float("nan"),
                    "notes": (f"E8 LOTO|model={model}|heldout={T}"
                              f"|recall_heldout_test={rec_test:.4f}"
                              f"|recall_heldout_val={rec_val:.4f}"
                              f"|recall_heldout_all="
                              f"{((rec_test * m_t.sum() + rec_val * m_v.sum()) / (m_t.sum() + m_v.sum())):.4f}"),
                }
                log_result(row)
                print(f"E8 {model:<9} seed {seed} heldout={T:<17} "
                      f"rec_test={rec_test:.3f} rec_val={rec_val:.3f} (n_test={int(m_t.sum())})")
    return summarize_e8()


def summarize_e8() -> pd.DataFrame:
    from src.scoring import load_results
    df = load_results()
    e8 = df[df["tag"] == "E8 LOTO"].copy()
    e8["heldout"] = e8["notes"].str.extract(r"heldout=([A-Za-z_]+)")
    e8["rec_test"] = e8["notes"].str.extract(r"recall_heldout_test=([\d.]+)").astype(float)
    piv = e8.pivot_table(index="model", columns="heldout", values="rec_test", aggfunc="mean")
    print("\nE8 — held-out-type recall in test (mean over seeds 0-2):")
    print(piv.round(3).to_string())
    return piv


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 9 ablations (E6/E7/E8)")
    ap.add_argument("task", nargs="?", default="all", choices=["e6", "e7", "e8", "all"])
    args = ap.parse_args()
    if args.task in ("e6", "all"):
        run_e6()
    if args.task in ("e7", "all"):
        run_e7()
    if args.task in ("e8", "all"):
        run_e8()
