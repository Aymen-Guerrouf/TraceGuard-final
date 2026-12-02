"""Official-split sanity check (ADFA-LD).

The project's headline protocol is a custom pooled split with a validation set.
The dataset also ships its own protocol, recorded in ``src.data.official_split``:

    train = Training_Data_Master   (normal, deduplicated)
    test  = Validation_Data_Master (normal) + Attack_Data_Master

That protocol has **no validation split**, so the alarm threshold is taken from
train-normal scores (q95), exactly as the ``official_split`` docstring states.

This is a sanity check, not a headline result. The official split is
duplicate-heavy: many Validation_Data_Master normals repeat a
Training_Data_Master trace, so absolute numbers are optimistic. The question it
answers is narrow but useful: does the champion behave sensibly on the
dataset's own split?

Champion: Markov (k=5, alpha=0.01, backoff, mean aggregation), representation C.
Runner-up: kNN (k=1, cosine), representation A + MaxAbs + SVD95. kNN is reported
on ranking metrics only: scoring a trace against the train set it was fitted on
gives distance 0, so a train-q95 threshold is degenerate. ROC-AUC, PR-AUC and
recall at a fixed FPR are threshold-free and remain meaningful.

Run:  PYTHONPATH=. python reports/official_sanity.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import MaxAbsScaler

from src.data import PROCESSED_DIR, official_split
from src.features import TraceRepresenter, VarianceReducer
from src.metrics import evaluate, per_type_recall, recall_at_fpr
from src.models import make_model
from src.scoring import log_result

MARKOV = {"k": 5, "alpha": 0.01, "backoff": True, "aggregation": "mean"}
KNN = {"k": 1, "metric": "cosine"}
OUT_CSV = PROCESSED_DIR.parent.parent / "reports" / "official_sanity.csv"


def _rank(y, s) -> tuple[float, float, float, float]:
    r1, _, _ = recall_at_fpr(y, s, 0.01)
    r5, _, _ = recall_at_fpr(y, s, 0.05)
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s)), r1, r5


def main() -> None:
    df = pd.read_pickle(PROCESSED_DIR / "adfa_traces.pkl")
    split = official_split(df, dedupe_train=True)
    tid = df.set_index("trace_id")

    train = tid.loc[split["train"]]
    test = tid.loc[split["test"]]
    assert (train.label == 0).all(), "official train must be all normal"
    y = test.label.to_numpy().astype(int)

    tr_tokens = [list(map(int, t)) for t in train.tokens]
    te_tokens = [list(map(int, t)) for t in test.tokens]

    print(
        f"official split: train {len(train)} normal "
        f"(dedupe removed {split['train_duplicates_removed']}), "
        f"test {len(test)} ({int((y == 0).sum())} normal + {int(y.sum())} attack, "
        f"prevalence {y.mean():.3f})"
    )

    rows: list[dict] = []

    # ------------------------------------------------------------------ #
    # champion: Markov, representation C
    # ------------------------------------------------------------------ #
    model = make_model("markov", MARKOV)
    model.fit(tr_tokens, tr_tokens)
    s_tr = np.asarray(model.score(tr_tokens, tr_tokens), float)
    s_te = np.asarray(model.score(te_tokens, te_tokens), float)
    thr = float(np.quantile(s_tr, 0.95))  # train is 100% normal
    ev = evaluate(y, s_te, thr)
    r1, r5 = recall_at_fpr(y, s_te, 0.01)[0], recall_at_fpr(y, s_te, 0.05)[0]
    per_type = per_type_recall(y, s_te, thr, test.attack_type.to_numpy())

    print(f"\nMarkov (k=5, alpha=0.01, backoff, mean) @ train-q95 = {thr:.3f}")
    print(
        f"  ROC-AUC {ev['roc_auc']:.3f}  PR-AUC {ev['pr_auc']:.3f}  "
        f"P {ev['precision']:.3f}  R {ev['recall']:.3f}  F1 {ev['f1']:.3f}  "
        f"FPR {ev['fpr']:.3f}  R@1% {r1:.3f}  R@5% {r5:.3f}"
    )
    print("  per-type recall:", ", ".join(f"{k}={v:.2f}" for k, v in per_type.items()))

    markov_row = {
        "dataset": "adfa",
        "seed": -1,
        "model": "markov",
        "representation": "C",
        "preprocessing": "maxabs+none",
        "hyperparams_json": json.dumps(MARKOV, sort_keys=True),
        "threshold_strategy": "train_q95",
        "roc_auc": ev["roc_auc"],
        "pr_auc": ev["pr_auc"],
        "precision": ev["precision"],
        "recall": ev["recall"],
        "f1": ev["f1"],
        "fpr": ev["fpr"],
        "recall_at_1fpr": r1,
        "recall_at_5fpr": r5,
        "train_time_s": 0.0,
        "infer_ms_per_trace": 0.0,
        "notes": "official split sanity|train=Training_Data_Master|test=Validation+Attack|train_q95",
    }
    log_result(markov_row)
    rows.append({**markov_row, "per_type": json.dumps(per_type)})

    # ------------------------------------------------------------------ #
    # Markov, honest threshold: fit on 80% of official train, calibrate q95
    # on the held-out 20%. Shows how much of the train-q95 result is
    # calibration optimism rather than ranking quality.
    # ------------------------------------------------------------------ #
    rng = np.random.RandomState(0)
    order = np.arange(len(tr_tokens))
    rng.shuffle(order)
    n_cal = max(1, int(round(0.20 * len(order))))
    cal_idx, fit_idx = order[:n_cal], order[n_cal:]
    fit_tokens = [tr_tokens[i] for i in fit_idx]
    cal_tokens = [tr_tokens[i] for i in cal_idx]

    m2 = make_model("markov", MARKOV)
    m2.fit(fit_tokens, fit_tokens)
    s_cal = np.asarray(m2.score(cal_tokens, cal_tokens), float)
    s_te2 = np.asarray(m2.score(te_tokens, te_tokens), float)
    thr2 = float(np.quantile(s_cal, 0.95))
    ev2 = evaluate(y, s_te2, thr2)
    r1b, r5b = recall_at_fpr(y, s_te2, 0.01)[0], recall_at_fpr(y, s_te2, 0.05)[0]

    print(
        f"\nMarkov, fit {len(fit_tokens)} / calibrate {len(cal_tokens)} "
        f"@ held-out q95 = {thr2:.3f}"
    )
    print(
        f"  ROC-AUC {ev2['roc_auc']:.3f}  PR-AUC {ev2['pr_auc']:.3f}  "
        f"P {ev2['precision']:.3f}  R {ev2['recall']:.3f}  F1 {ev2['f1']:.3f}  "
        f"FPR {ev2['fpr']:.3f}  R@1% {r1b:.3f}  R@5% {r5b:.3f}"
    )

    cal_row = {
        "dataset": "adfa",
        "seed": -1,
        "model": "markov",
        "representation": "C",
        "preprocessing": "maxabs+none",
        "hyperparams_json": json.dumps(MARKOV, sort_keys=True),
        "threshold_strategy": "heldout_q95",
        "roc_auc": ev2["roc_auc"],
        "pr_auc": ev2["pr_auc"],
        "precision": ev2["precision"],
        "recall": ev2["recall"],
        "f1": ev2["f1"],
        "fpr": ev2["fpr"],
        "recall_at_1fpr": r1b,
        "recall_at_5fpr": r5b,
        "train_time_s": 0.0,
        "infer_ms_per_trace": 0.0,
        "notes": "official split sanity|train80/cal20|test=Validation+Attack|heldout_q95",
    }
    log_result(cal_row)
    rows.append(cal_row)

    # ------------------------------------------------------------------ #
    # runner-up: kNN, representation A + MaxAbs + SVD95 (ranking only)
    # ------------------------------------------------------------------ #
    rep = TraceRepresenter(rep="A", use_idf=False).fit(tr_tokens)
    Xtr = rep.transform(tr_tokens)
    Xte = rep.transform(te_tokens)
    scaler = MaxAbsScaler().fit(Xtr)
    Xtr = scaler.transform(Xtr)
    Xte = scaler.transform(Xte)
    reducer = VarianceReducer(target=0.95).fit(Xtr)
    Xtr = reducer.transform(Xtr)
    Xte = reducer.transform(Xte)

    knn = make_model("knn", KNN)
    knn.fit(Xtr)
    s_te_k = np.asarray(knn.score(Xte), float)
    roc_k, pr_k, r1_k, r5_k = _rank(y, s_te_k)

    print("\nkNN (k=1, cosine) — ranking only (train self-distance is 0)")
    print(f"  ROC-AUC {roc_k:.3f}  PR-AUC {pr_k:.3f}  R@1% {r1_k:.3f}  R@5% {r5_k:.3f}")

    knn_row = {
        "dataset": "adfa",
        "seed": -1,
        "model": "knn",
        "representation": "A",
        "preprocessing": "maxabs+svd95",
        "hyperparams_json": json.dumps(KNN, sort_keys=True),
        "threshold_strategy": "none",
        "roc_auc": roc_k,
        "pr_auc": pr_k,
        "precision": float("nan"),
        "recall": float("nan"),
        "f1": float("nan"),
        "fpr": float("nan"),
        "recall_at_1fpr": r1_k,
        "recall_at_5fpr": r5_k,
        "train_time_s": 0.0,
        "infer_ms_per_trace": 0.0,
        "notes": "official split sanity|ranking-only (train scores degenerate for kNN)|test=Validation+Attack",
    }
    log_result(knn_row)
    rows.append(knn_row)

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"\nwrote {OUT_CSV}")


if __name__ == "__main__":
    main()
