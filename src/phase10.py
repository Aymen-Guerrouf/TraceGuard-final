"""Phase 10 — E10: few-label semi-supervised learning (self-training + label spreading).

Run:  python -m src.phase10 e10|summary

Setup (plan Phase 10)
---------------------
  labeled  : `frac` of validation attacks + the SAME COUNT of validation normals
             (data.few_label_pool; test is never touched)
  unlabeled: train normals + the remaining validation traces
  eval     : remaining validation traces (labeled ones excluded)

Methods, all on B2+svd95 features (fair comparison):
  one_class_ref   champion Markov chain, NO labels (the bar to beat)
  rf_few          supervised RF on the few labeled rows only
  self_training   pseudo-labels from the champion Markov (train-q95 threshold),
                  then RF / LogReg, 3 refinement rounds keeping only confident
                  pseudo-labels (confidence c in {0.8, 0.9, 0.95})
  label_spreading sklearn LabelSpreading, kernels rbf / knn
  rf_upper_bound  RF trained on train normals + ALL validation labels,
                  evaluated in-sample — a deliberately leaky CEILING reference

Rows land in results.csv tagged "E10 semi-supervised".
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.semi_supervised import LabelSpreading
from scipy.sparse import vstack

from src.data import PROCESSED_DIR, PROJECT_ROOT, SPLITS_DIR, few_label_pool
from src.features import build_features
from src.metrics import threshold_percentile
from src.models import make_model
from src.scoring import log_result

SEEDS = [0, 1, 2]
FRACS = [0.01, 0.05, 0.10]
CONF = [0.8, 0.9, 0.95]
ROUNDS = 3
REP = dict(rep="B2", scaler="maxabs", reducer="svd95")  # shared feature space

_P8 = json.load(open(PROJECT_ROOT / "reports" / "phase8_best_configs.json"))


def _log(model: str, hyper: dict, seed: int, frac: float, y_true, scores,
         extra: str = "") -> None:
    ap = float(average_precision_score(y_true, scores))
    row = {
        "dataset": "adfa", "seed": seed, "model": model, "representation": "B2+svd95",
        "preprocessing": "maxabs+svd95",
        "hyperparams_json": json.dumps(hyper, sort_keys=True),
        "threshold_strategy": "none (PR-AUC only)",
        "roc_auc": float("nan"), "pr_auc": ap,
        "precision": float("nan"), "recall": float("nan"), "f1": float("nan"),
        "fpr": float("nan"), "recall_at_1fpr": float("nan"), "recall_at_5fpr": float("nan"),
        "train_time_s": float("nan"), "infer_ms_per_trace": float("nan"),
        "notes": f"E10 semi-supervised|frac={frac}|n_eval={len(y_true)}{extra}",
    }
    log_result(row)


def _clf(kind: str, seed: int):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                      random_state=seed, n_jobs=-1)
    return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)


def run_e10() -> pd.DataFrame:
    df = pd.read_pickle(PROCESSED_DIR / "adfa_traces.pkl")

    for seed in SEEDS:
        # --- shared per-seed assets --------------------------------------- #
        feats = build_features(**REP, seed=seed)              # B2 + svd95 matrices
        feats_c = build_features(rep="C", seed=seed, scaler="maxabs")  # tokens (markov)
        markov = make_model("markov", _P8["markov"]["best_params"]).fit(
            None, feats_c["tokens_train"])

        X_tr, X_va = feats["X_train"], feats["X_val"]
        ids_all = list(feats["ids_train"]) + list(feats["ids_val"])
        X_all = vstack([X_tr, X_va]).tocsr()
        pos = {tid: i for i, tid in enumerate(ids_all)}

        # markov scores on the whole train+val pool (for refs + pseudo-labels)
        m_scores = np.concatenate([
            np.asarray(markov.score(None, feats_c["tokens_train"]), float),
            np.asarray(markov.score(None, feats_c["tokens_val"]), float)])
        thr_pseudo = threshold_percentile(m_scores[:len(feats["ids_train"])], 95)

        split = json.loads((SPLITS_DIR / f"seed_{seed}.json").read_text())

        for frac in FRACS:
            pool = few_label_pool(df, split, frac, seed)
            labeled = set(pool["labeled_attacks"]) | set(pool["labeled_normals"])
            eval_ids = [t for t in feats["ids_val"] if t not in labeled]
            eval_idx = np.array([pos[t] for t in eval_ids])
            y_eval = df.set_index("trace_id").loc[eval_ids].label.to_numpy().astype(int)

            lab_idx = np.array([pos[t] for t in sorted(labeled)])
            y_lab = df.set_index("trace_id").loc[sorted(labeled)].label.to_numpy().astype(int)
            unlab_idx = np.setdiff1d(np.arange(len(ids_all)), lab_idx)

            X_lab, X_un = X_all[lab_idx], X_all[unlab_idx]
            y_un_pseudo0 = (m_scores[unlab_idx] >= thr_pseudo).astype(int)

            # 1. one-class reference (no labels)
            _log("one_class_ref", {"model": "markov", "labels_used": 0}, seed, frac,
                 y_eval, m_scores[eval_idx])

            # 2. supervised RF on the few labels only
            rf = _clf("rf", seed).fit(X_lab, y_lab)
            _log("rf_few", {"base": "rf", "n_labeled": len(lab_idx)}, seed, frac,
                 y_eval, rf.predict_proba(X_all[eval_idx])[:, 1])

            # 3. self-training: markov pseudo-labels -> RF/LogReg refinement
            for base in ("rf", "logreg"):
                for c in CONF:
                    keep = np.ones(len(unlab_idx), bool)     # round 0: markov pseudo for all
                    pseudo = y_un_pseudo0.copy()
                    clf = None
                    for _ in range(ROUNDS):
                        X_fit = vstack([X_lab, X_un[keep]]).tocsr()
                        y_fit = np.concatenate([y_lab, pseudo[keep]])
                        clf = _clf(base, seed).fit(X_fit, y_fit)
                        proba = clf.predict_proba(X_un)[:, 1]
                        new = np.full(len(unlab_idx), -1)
                        new[proba >= c] = 1
                        new[proba <= 1 - c] = 0
                        confident = new != -1
                        if confident.sum() == 0:
                            break
                        # both stay FULL-LENGTH (aligned with unlab_idx) so that
                        # pseudo[keep] keeps working in the next round
                        pseudo, keep = new, confident
                    scores_eval = clf.predict_proba(X_all[eval_idx])[:, 1]
                    _log("self_training", {"base": base, "conf": c, "rounds": ROUNDS,
                                           "n_labeled": len(lab_idx),
                                           "n_pseudo": int(keep.sum())}, seed, frac,
                         y_eval, scores_eval)

            # 4. label spreading (transductive: eval rows are in the graph)
            for kernel in ("rbf", "knn"):
                # (no random_state: sklearn 1.9 removed it — LS is deterministic)
                ls = LabelSpreading(kernel=kernel)
                ls.fit(vstack([X_lab, X_un]).tocsr(),
                       np.concatenate([y_lab, -np.ones(len(unlab_idx), int)]))
                # eval rows live in the unlabeled block at offset len(lab_idx)+j;
                # the class-1 column must be resolved from classes_ (-1 may shift it)
                unlab_pos = {int(u): j for j, u in enumerate(unlab_idx)}
                col = int(np.where(np.asarray(ls.classes_) == 1)[0][0])
                dist = ls.label_distributions_[
                    [len(lab_idx) + unlab_pos[int(e)] for e in eval_idx], col]
                _log("label_spreading", {"kernel": kernel, "n_labeled": len(lab_idx)},
                     seed, frac, y_eval, dist)

            # 5. fully-supervised upper bound (IN-SAMPLE, leaky by design)
            X_up = vstack([X_tr, X_va]).tocsr()
            y_up = np.concatenate([feats["y_train"], feats["y_val"]])
            rf_up = _clf("rf", seed).fit(X_up, y_up)
            _log("rf_upper_bound", {"base": "rf", "in_sample": True}, seed, frac,
                 y_eval, rf_up.predict_proba(X_all[eval_idx])[:, 1])

            print(f"E10 seed {seed} frac={frac} done (11 rows)")

    return summarize_e10()


def summarize_e10() -> pd.DataFrame:
    from src.scoring import load_results
    df = load_results()
    e10 = df[df["tag"] == "E10 semi-supervised"].copy()
    e10["frac"] = e10["notes"].str.extract(r"frac=([\d.]+)").astype(float)
    g = (e10.groupby(["model", "frac"])
           .agg(pr_mean=("pr_auc", "mean"), pr_std=("pr_auc", "std")).round(3))
    print("\nE10 — PR-AUC vs labeled fraction (seeds 0-2):")
    print(g.to_string())
    return g


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 10 — E10 semi-supervised")
    ap.add_argument("task", nargs="?", default="e10", choices=["e10", "summary"])
    args = ap.parse_args()
    run_e10() if args.task == "e10" else summarize_e10()
