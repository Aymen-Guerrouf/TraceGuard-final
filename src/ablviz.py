"""Phase 9 — ablation figures: E6 operating points, E7 learning curve, E8 LOTO matrix.

Reads reports/results.csv (tag-filtered). Figures -> reports/figures/phase9_*.png.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.eda import FIG_DIR
from src.scoring import load_results

sns.set_theme(style="whitegrid", context="notebook")

STRATEGY_TITLES = {"val_q95": "q95 (5% FPR budget)", "val_q99": "q99 (1% FPR budget)",
                   "val_best_f1": "F1-optimal (tuned)"}
MODEL_TITLES = {"markov": "Markov chain", "knn": "kNN distance",
                "pca_recon": "PCA reconstruction", "gmm": "GMM"}
MARKERS = {"val_q95": "o", "val_q99": "s", "val_best_f1": "^"}
COLORS = {"markov": "#2a9d8f", "knn": "#3b7dd8", "pca_recon": "#e07b39", "gmm": "#8d6cab"}


def _e6_agg() -> pd.DataFrame:
    df = load_results()
    e6 = df[df["tag"] == "E6 thresholds"]
    return (e6.groupby(["model", "threshold_strategy"])
              .agg(precision=("precision", "mean"), recall=("recall", "mean"),
                   f1=("f1", "mean"), fpr=("fpr", "mean")))


def fig_e6_tradeoff(out=FIG_DIR / "phase9_e6_thresholds.png"):
    g = _e6_agg()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    for model, sub in g.groupby(level=0):
        pts = sub.reindex([("val_q95"), ("val_q99"), ("val_best_f1")], level=1)
        xs, ys = pts["recall"].to_numpy(), pts["precision"].to_numpy()
        ax.plot(xs, ys, "-o", color=COLORS[model], label=MODEL_TITLES[model], ms=5)
        for (m, strat), row in pts.iterrows():
            ax.annotate(STRATEGY_TITLES[strat].split(" (")[0], (row.recall, row.precision),
                        fontsize=6.5, xytext=(0, 5), textcoords="offset points", ha="center")
    ax.set_xlabel("recall (detection rate)"), ax.set_ylabel("precision")
    ax.set_title("operating points: q95 → q99 → F1-optimal", fontsize=11)
    ax.legend(fontsize=8, loc="lower right")

    piv = g.reset_index().pivot(index="model", columns="threshold_strategy", values="f1")
    piv = piv.reindex(index=["markov", "knn", "pca_recon", "gmm"],
                      columns=["val_q95", "val_q99", "val_best_f1"])
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="Blues", ax=axes[1], cbar=False,
                annot_kws={"fontsize": 9})
    axes[1].set_title("F1 at each operating point", fontsize=11)
    axes[1].set_xlabel(""), axes[1].set_ylabel("")
    axes[1].set_xticklabels([STRATEGY_TITLES[c] for c in piv.columns], rotation=12, fontsize=8)
    axes[1].set_yticklabels([MODEL_TITLES[m] for m in piv.index], rotation=0, fontsize=9)
    fig.suptitle("Phase 9 · E6 — threshold strategies (mean over seeds 0–4, validation)", y=1.03)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, g.round(3)


def fig_e7_learning_curve(out=FIG_DIR / "phase9_e7_learning_curve.png"):
    df = load_results()
    e7 = df[df["tag"] == "E7 train-size"].copy()
    e7["frac"] = e7["notes"].str.extract(r"frac=([\d.]+)").astype(float)
    g = e7.groupby(["model", "frac"]).pr_auc.agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for model, sub in g.groupby("model"):
        sub = sub.sort_values("frac")
        ax.errorbar(sub.frac * 100, sub["mean"], yerr=sub["std"], marker="o", ms=5,
                    capsize=3, color=COLORS[model], label=MODEL_TITLES[model])
        ax.annotate(f"{sub['mean'].iloc[-1]:.3f}", (100, sub["mean"].iloc[-1]),
                    fontsize=8, xytext=(3, -3), textcoords="offset points", color=COLORS[model])
    ax.set_xlabel("% of train normals used (10 ⊂ 25 ⊂ 50 ⊂ 100, nested)")
    ax.set_ylabel("PR-AUC (mean ± sd, seeds 0–4)")
    ax.set_xticks([10, 25, 50, 100])
    ax.set_title("Phase 9 · E7 — learning curve: the sequence model is the most data-efficient")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, g.pivot(index="frac", columns="model", values="mean").round(3)


def fig_e8_matrix(out=FIG_DIR / "phase9_e8_loto_matrix.png"):
    df = load_results()
    e8 = df[df["tag"] == "E8 LOTO"].copy()
    e8["heldout"] = e8["notes"].str.extract(r"heldout=([A-Za-z_]+)")
    e8["rec_test"] = e8["notes"].str.extract(r"recall_heldout_test=([\d.]+)").astype(float)
    piv = e8.pivot_table(index="model", columns="heldout", values="rec_test", aggfunc="mean")
    piv = piv.reindex(index=["markov", "knn", "pca_recon"])
    order = [c for c in ["Adduser", "Hydra_FTP", "Hydra_SSH", "Java_Meterpreter",
                         "Meterpreter", "Web_Shell"] if c in piv.columns]
    piv = piv[order]

    fig, ax = plt.subplots(figsize=(9, 3.4))
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="Greens", vmin=0, vmax=1, ax=ax,
                cbar_kws={"label": "held-out-type recall (test share)"})
    ax.set_title("Phase 9 · E8 — recall on attack types the model never saw during "
                 "threshold tuning (mean over seeds 0–2)")
    ax.set_ylabel(""), ax.set_xlabel("held-out attack type")
    ax.set_yticklabels([MODEL_TITLES[m] for m in piv.index], rotation=0)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, piv.round(3)


def run_all_ablviz() -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    _, stats["e6"] = fig_e6_tradeoff()
    _, stats["e7"] = fig_e7_learning_curve()
    _, stats["e8"] = fig_e8_matrix()
    print("saved 3 phase9_* figures ->", FIG_DIR)
    return stats


if __name__ == "__main__":
    run_all_ablviz()
