"""Strict duplicate sensitivity check for the deployed champion (ADFA-LD).

The standard split removes duplicates from the TRAINING side only. Because 40%
of normal traces are exact repeats, 43% of test normals are copies of training
normals. This script removes those copies from validation and test, recomputes
the q95 threshold on the cleaned validation set, and evaluates the frozen
champion on the cleaned test set. Seeds 0-4.

The model parameters are read from models/final_config.json, so the check
always matches the served bundle. Results are written to
reports/strict_sensitivity.csv; the append-only results ledger is untouched.

Run:  PYTHONPATH=. .venv/bin/python reports/strict_sensitivity.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data import PROCESSED_DIR, PROJECT_ROOT, SPLITS_DIR
from src.metrics import evaluate, recall_at_fpr
from src.models import make_model

SEEDS = range(5)


def deployed_params() -> dict:
    cfg = json.loads((PROJECT_ROOT / "models" / "final_config.json").read_text())
    return dict(cfg["final_models"]["markov"]["config"]["model_params"])


def main() -> None:
    params = deployed_params()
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
        model = make_model("markov", params)
        model.fit(frames["train"].tokens.tolist(), frames["train"].tokens.tolist())

        scores = {s: np.asarray(model.score(frames[s].tokens.tolist(),
                                           frames[s].tokens.tolist()), float)
                  for s in ("val", "test")}
        y = {s: frames[s].label.to_numpy().astype(int) for s in ("val", "test")}
        thr = float(np.quantile(scores["val"][y["val"] == 0], 0.95))
        ev = evaluate(y["test"], scores["test"], thr)
        r1, _, _ = recall_at_fpr(y["test"], scores["test"], 0.01)
        r5, _, _ = recall_at_fpr(y["test"], scores["test"], 0.05)

        rows.append({
            "seed": seed,
            "n_val_norm": int((y["val"] == 0).sum()),
            "n_test_norm": int((y["test"] == 0).sum()),
            "n_test_attack": int(y["test"].sum()),
            "threshold": thr,
            "pr_auc": ev["pr_auc"], "roc_auc": ev["roc_auc"],
            "precision": ev["precision"], "recall": ev["recall"],
            "f1": ev["f1"], "fpr": ev["fpr"],
            "recall_at_1fpr": r1, "recall_at_5fpr": r5,
        })
        print(f"seed {seed}: PR={ev['pr_auc']:.3f} R@1={r1:.3f} "
              f"R@5={r5:.3f} P={ev['precision']:.3f} R={ev['recall']:.3f} "
              f"FPR={ev['fpr']:.3f} thr={thr:.3f} "
              f"(val normals {(y['val']==0).sum()}, "
              f"test normals {(y['test']==0).sum()}, attacks {y['test'].sum()})")

    out = pd.DataFrame(rows)
    out.to_csv(PROJECT_ROOT / "reports" / "strict_sensitivity.csv", index=False)
    print("\nmeans:")
    print(out.drop(columns="seed").mean().round(3).to_string())


if __name__ == "__main__":
    main()
