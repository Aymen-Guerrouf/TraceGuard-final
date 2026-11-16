"""Phase 11 — E9: HDFS generalization check (plan: secondary dataset, "does it transfer?").

Run:  python -m src.phase11 splits|e9|all

Two HDFS variants — the duplicate problem, quantified
-----------------------------------------------------
HDFS block logs are extremely repetitive: of 50,000 normal traces only 3,564
token sequences are unique (~93% exact duplicates), and 2 sequences appear
with BOTH labels. The standard split recipe (dedupe train only, as on ADFA)
therefore leaves most val/test normal sequences already seen in train —
a memorization shortcut. So E9 runs BOTH:

  hdfs    : standard recipe (make_split — dedupe train only). Like-for-like
            with ADFA, but leaky in the duplicate sense.
  hdfs_u  : leak-free — dedupe by (label, token sequence) BEFORE splitting
            (one representative trace per sequence: 3,564 normals + 4,124
            attacks), then the same 60/20/20 + 30/70 recipe and its own
            frozen split files (hdfs_u_seed_{k}.json).

Models: top-3 from Phases 7/8 at their champion configs, seeds 0-2, plus fresh
ADFA rows so the comparison table is uniform (tag "E9 generalization").
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.data import PROCESSED_DIR, SPLITS_DIR, check_split, make_split
from src.phase9 import CHAMP
from src.scoring import load_results, run_experiment

SEEDS = [0, 1, 2]
DATASETS = ["adfa", "hdfs", "hdfs_u"]
E9_MODELS = ["markov", "knn", "pca_recon"]


# --------------------------------------------------------------------------- #
# split builders
# --------------------------------------------------------------------------- #
def build_hdfs_u_pickle() -> pd.DataFrame:
    """Dedupe HDFS by (label, token sequence) — one representative trace each."""
    out = PROCESSED_DIR / "hdfs_u_traces.pkl"
    df = pd.read_pickle(PROCESSED_DIR / "hdfs_traces.pkl")
    df = df.assign(_key=df.tokens.map(tuple))
    reps = df.drop_duplicates(subset=["label", "_key"], keep="first").copy()
    reps = reps.drop(columns="_key").reset_index(drop=True)
    reps["length"] = reps.tokens.map(len)
    reps.to_pickle(out)
    print(f"[hdfs_u] {len(df)} traces -> {len(reps)} representatives "
          f"({int((reps.label == 0).sum())} normal + {int((reps.label == 1).sum())} attack)")
    return reps


def build_e9_splits(seeds: list[int] = SEEDS) -> None:
    """Frozen split files for hdfs (standard) and hdfs_u (sequence-deduped)."""
    for ds in ("hdfs", "hdfs_u"):
        df = pd.read_pickle(PROCESSED_DIR / f"{ds}_traces.pkl")
        for seed in seeds:
            split = make_split(df, seed)
            check_split(df, split, name=f"{ds} seed={seed}")
            out = SPLITS_DIR / f"{ds}_seed_{seed}.json"
            out.write_text(json.dumps(split, indent=1))
            print(f"  wrote {out}")


# --------------------------------------------------------------------------- #
# leakage quantification (feeds the notebook)
# --------------------------------------------------------------------------- #
def leakage_stats() -> dict:
    """How much of the eval set has the model 'already seen'? (hdfs vs hdfs_u, seed 0)."""
    out = {}
    for ds in ("hdfs", "hdfs_u"):
        df = pd.read_pickle(PROCESSED_DIR / f"{ds}_traces.pkl")
        tid = df.set_index("trace_id")
        keys = tid.tokens.map(tuple)
        split = json.loads((SPLITS_DIR / f"{ds}_seed_0.json").read_text())
        train_keys = set(keys.loc[split["train"]])
        seen = {}
        for s in ("val", "test"):
            norm = [i for i in split[s] if tid.loc[i, "label"] == 0]
            seen[s] = float(np.mean([keys.loc[i] in train_keys for i in norm]))
        # attack traces whose exact sequence also exists somewhere as NORMAL
        norm_keys = set(keys[tid.label == 0])
        att = df[df.label == 1]
        dual = int(att.tokens.map(tuple).isin(norm_keys).sum())
        out[ds] = {"dupes_removed_train": split["train_duplicates_removed"],
                   "train_norm": len(split["train"]),
                   "val_normal_seen_in_train": seen["val"],
                   "test_normal_seen_in_train": seen["test"],
                   "attack_traces_matching_a_normal_seq": dual}
    return out


# --------------------------------------------------------------------------- #
# E9 runs
# --------------------------------------------------------------------------- #
def run_e9() -> pd.DataFrame:
    for ds in DATASETS:
        for model in E9_MODELS:
            cfg = CHAMP[model]
            for seed in SEEDS:
                r = run_experiment({**cfg, "seed": seed, "dataset": ds,
                                    "notes": f"E9 generalization|dataset={ds}"})
                m = r["metrics"]
                print(f"E9 {ds:<6} {model:<9} seed {seed}  "
                      f"pr={m['pr_auc']:.3f} r@5={r['recall_at_5fpr']:.3f} "
                      f"fpr={m['fpr']:.3f} infer={r['row']['infer_ms_per_trace']:.2f}ms")
    return summarize_e9()


def summarize_e9() -> pd.DataFrame:
    df = load_results()
    e9 = df[df["tag"] == "E9 generalization"].copy()
    e9["dataset"] = e9["notes"].str.extract(r"dataset=(\w+)")
    g = (e9.groupby(["dataset", "model"])
           .agg(pr_mean=("pr_auc", "mean"), pr_std=("pr_auc", "std"),
                r5_mean=("recall_at_5fpr", "mean"),
                infer_ms=("infer_ms_per_trace", "mean")).round(3))
    print("\nE9 — PR-AUC by dataset (mean ± sd over seeds 0-2):")
    print(g.to_string())
    return g


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 11 — E9 HDFS generalization")
    ap.add_argument("task", nargs="?", default="all",
                    choices=["splits", "e9", "all", "summary", "leak"])
    args = ap.parse_args()
    if args.task in ("splits", "all"):
        build_hdfs_u_pickle()
        build_e9_splits()
    if args.task in ("e9", "all"):
        run_e9()
    if args.task == "summary":
        summarize_e9()
    if args.task == "leak":
        for ds, st in leakage_stats().items():
            print(ds, st)
