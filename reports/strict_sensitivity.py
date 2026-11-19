"""Strict duplicate sensitivity check for the champion (ADFA-LD).

The standard split removes duplicates from the TRAINING side only. Because 40%
of normal traces are exact repeats, 43% of test normals are copies of training
normals. This script removes those copies from validation and test, recomputes
the q95 threshold on the cleaned validation set, and evaluates the frozen
champion on the cleaned test set. Seeds 0-4.

Run:  PYTHONPATH=. .venv/bin/python reports/strict_sensitivity.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data import PROCESSED_DIR, SPLITS_DIR
from src.metrics import evaluate, recall_at_fpr
from src.models import make_model
from src.scoring import log_result

PARAMS = {"k": 5, "alpha": 0.01, "backoff": True, "aggregation": "mean"}
SEEDS = range(5)


def main() -> None:
    df = pd.read_pickle(PROCESSED_DIR / "adfa_traces.pkl")
    tid = df.set_index("trace_id")
    keys = tid.tokens.map(tuple).to_dict()

    rows = []
    for seed in SEEDS:
        split = json.loads((SPLITS_DIR / f"seed_{seed}.json").read_text())
        train_keys = {keys[i] for i in split["train"]}

        strict = {"train": split["train"]}
        for part in ("val", "test"):
            strict[part] = [i for i in split[part]
                            if tid.loc[i, "label"] == 1 or keys[i] not in train_keys]

        frames = {s: tid.loc[strict[s]] for s in ("train", "val", "test")}
        model = make_model("markov", PARAMS)
        model.fit(frames["train"].tokens.tolist(), frames["train"].tokens.tolist())

        scores = {s: np.asarray(model.score(frames[s].tokens.tolist(),
                                           frames[s].tokens.tolist()), float)
                  for s in ("val", "test")}
        y = {s: frames[s].label.to_numpy().astype(int) for s in ("val", "test")}
        thr = float(np.quantile(scores["val"][y["val"] == 0], 0.95))
        ev = evaluate(y["test"], scores["test"], thr)
        r1, _, _ = recall_at_fpr(y["test"], scores["test"], 0.01)
        r5, _, _ = recall_at_fpr(y["test"], scores["test"], 0.05)

        row = {
            "dataset": "adfa", "seed": seed, "model": "markov",
            "representation": "C", "preprocessing": "maxabs+none",
            "hyperparams_json": json.dumps(PARAMS, sort_keys=True),
            "threshold_strategy": "val_q95", "roc_auc": ev["roc_auc"],
            "pr_auc": ev["pr_auc"], "precision": ev["precision"],
            "recall": ev["recall"], "f1": ev["f1"], "fpr": ev["fpr"],
            "recall_at_1fpr": r1, "recall_at_5fpr": r5,
            "train_time_s": 0.0, "infer_ms_per_trace": 0.0,
            "notes": "strict-duplicate sensitivity|drop_val_test_dupes_of_train",
        }
        log_result(row)
        rows.append({
            "seed": seed, "n_val_norm": int((y["val"] == 0).sum()),
            "n_test_norm": int((y["test"] == 0).sum()),
            "n_test_attack": int(y["test"].sum()),
            "pr_auc": ev["pr_auc"], "r1": r1, "r5": r5,
            "precision": ev["precision"], "recall": ev["recall"],
            "fpr": ev["fpr"], "thr": thr,
        })
        print(f"seed {seed}: PR={ev['pr_auc']:.3f} R@1={r1:.3f} "
              f"R@5={r5:.3f} P={ev['precision']:.3f} R={ev['recall']:.3f} "
              f"FPR={ev['fpr']:.3f} (val normals {(y['val']==0).sum()}, "
              f"test normals {(y['test']==0).sum()}, attacks {y['test'].sum()})")

    out = pd.DataFrame(rows)
    print("\nmeans:")
    print(out.drop(columns="seed").mean().round(3).to_string())


if __name__ == "__main__":
    main()
