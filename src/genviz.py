"""Phase 11 — E9 generalization figures: ADFA vs HDFS (standard vs leak-free).

Reads reports/results.csv (tag "E9 generalization"). Figure -> reports/figures/.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.eda import FIG_DIR
from src.scoring import load_results

sns.set_theme(style="whitegrid", context="notebook")

DS_COLORS = {"adfa": "#4a4a4a", "hdfs": "#9ec5e8", "hdfs_u": "#2a9d8f"}
DS_TITLES = {"adfa": "ADFA-LD", "hdfs": "HDFS standard\n(dup-heavy)", "hdfs_u": "HDFS leak-free\n(sequence-deduped)"}
MODEL_TITLES = {"markov": "Markov chain", "knn": "kNN distance", "pca_recon": "PCA reconstruction"}


def _e9_frame() -> pd.DataFrame:
    df = load_results()
    e9 = df[df["tag"] == "E9 generalization"].copy()
    e9["dataset"] = e9["notes"].str.extract(r"dataset=(\w+)")
    return e9


def fig_e9_datasets(out=FIG_DIR / "phase11_e9_datasets.png"):
    e9 = _e9_frame()
    metrics = [("pr_auc", "PR-AUC"), ("recall_at_5fpr", "recall @ 5% FPR")]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    models = ["markov", "knn", "pca_recon"]
    datasets = ["adfa", "hdfs", "hdfs_u"]
    width = 0.26

    for ax, (metric, label) in zip(axes, metrics):
        g = e9.groupby(["model", "dataset"])[metric].agg(["mean", "std"])
        for j, ds in enumerate(datasets):
            xs = [i + (j - 1) * width for i, m in enumerate(models)]
            ys = [g.loc[(m, ds), "mean"] for m in models]
            errs = [g.loc[(m, ds), "std"] for m in models]
            ax.bar(xs, ys, width=width, yerr=errs, capsize=2.5,
                   color=DS_COLORS[ds], label=DS_TITLES[ds], edgecolor="white")
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.3f}", (x, y), fontsize=6.5, ha="center",
                            xytext=(0, 2), textcoords="offset points")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([MODEL_TITLES[m] for m in models], fontsize=9)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(label)
        ax.set_title(label, fontsize=11)
        if metric == "pr_auc":
            ax.legend(fontsize=7.5, loc="lower right")

    fig.suptitle("Phase 11 · E9 — transfer to HDFS (seeds 0–2, val_q95 thresholds): "
                 "every model transfers; the duplicate-heavy protocol inflates the FPR side",
                 y=1.03)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, e9.groupby(["dataset", "model"]).pr_auc.agg(["mean", "std"]).round(3)


def run_all_genviz() -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    _, stats["e9"] = fig_e9_datasets()
    print("saved phase11_* figures ->", FIG_DIR)
    return stats


if __name__ == "__main__":
    run_all_genviz()
