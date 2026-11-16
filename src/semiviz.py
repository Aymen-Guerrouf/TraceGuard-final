"""Phase 10 — E10 semi-supervised figures: few-label curves + the 10% showdown.

Reads reports/results.csv (tag "E10 semi-supervised"). Figure -> reports/figures/.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.eda import FIG_DIR
from src.scoring import load_results

sns.set_theme(style="whitegrid", context="notebook")

COLORS = {"rf_few": "#d62828", "one_class_ref": "#2a9d8f",
          "self_training": "#3b7dd8", "label_spreading": "#8d6cab",
          "rf_upper_bound": "#999999"}
TITLES = {"rf_few": "RF on few labels (supervised)",
          "one_class_ref": "Markov chain, NO labels",
          "self_training": "self-training (2 bases × 3 conf)",
          "label_spreading": "label spreading (2 kernels)",
          "rf_upper_bound": "RF in-sample ceiling (leaky)"}
XTICKS = [1, 5, 10]


def _e10_frame() -> pd.DataFrame:
    df = load_results()
    e10 = df[df["tag"] == "E10 semi-supervised"].copy()
    e10["frac_pct"] = e10["notes"].str.extract(r"frac=([\d.]+)").astype(float) * 100
    return e10


def fig_e10_curves(out=FIG_DIR / "phase10_e10_curves.png"):
    e10 = _e10_frame()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6),
                             gridspec_kw={"width_ratios": [1.35, 1.0]})

    # ---- left: PR-AUC vs labeled fraction -------------------------------- #
    ax = axes[0]
    for model in ("rf_upper_bound", "one_class_ref", "self_training",
                  "label_spreading", "rf_few"):
        sub = (e10[e10.model == model].groupby("frac_pct")
               .pr_auc.agg(["mean", "std"]).reset_index().sort_values("frac_pct"))
        ls = "--" if model == "rf_upper_bound" else "-"
        lw = 2.2 if model in ("rf_few", "one_class_ref") else 1.4
        ax.errorbar(sub.frac_pct, sub["mean"], yerr=sub["std"], ls=ls, marker="o",
                    ms=4.5, capsize=3, lw=lw, color=COLORS[model],
                    label=TITLES[model])
        ax.annotate(f"{sub['mean'].iloc[-1]:.3f}", (10, sub["mean"].iloc[-1]),
                    fontsize=8, xytext=(4, -3), textcoords="offset points",
                    color=COLORS[model], fontweight="bold")
    ax.set_xlabel("labeled attacks (+ equal count of labeled normals)")
    ax.set_ylabel("PR-AUC on held-out validation (mean ± sd, seeds 0–2)")
    ax.set_xticks(XTICKS)
    ax.set_ylim(0, 1.02)
    ax.set_title("a few real labels beat the whole one-class paradigm", fontsize=11)
    ax.legend(fontsize=7.5, loc="lower right", framealpha=0.95)

    # ---- right: the 10%-labels showdown ---------------------------------- #
    ax = axes[1]
    bars = (e10[(e10.model != "rf_upper_bound") & (e10.frac_pct == 10)]
            .groupby("model").pr_auc.agg(["mean", "std"]).sort_values("mean"))
    names = [TITLES[m].split(" (")[0] for m in bars.index]
    ax.barh(names, bars["mean"], xerr=bars["std"], capsize=3,
            color=[COLORS[m] for m in bars.index], height=0.62)
    ub = e10[e10.model == "rf_upper_bound"].pr_auc.mean()
    ax.axvline(ub, ls="--", color="#777777", lw=1.4)
    ax.annotate("leaky in-sample\nceiling (1.0)", (ub, 0.1), fontsize=7.5,
                color="#777777", ha="right", xytext=(-4, 2),
                textcoords="offset points")
    for y, (m, row) in enumerate(bars.iterrows()):
        ax.annotate(f"{row['mean']:.3f}", (row["mean"], y), fontsize=8.5,
                    xytext=(4, -3), textcoords="offset points", fontweight="bold")
    ax.set_xlabel("PR-AUC at 10% labels (44 traces)")
    ax.set_xlim(0, 1.05)
    ax.set_title("the 10%-label leaderboard", fontsize=11)

    fig.suptitle("Phase 10 · E10 — semi-supervised: does a few labels help? "
                 "(B2+svd95 features, eval = remaining validation)", y=1.04)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, bars.round(3)


def run_all_semiviz() -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    _, stats["e10"] = fig_e10_curves()
    print("saved phase10_* figures ->", FIG_DIR)
    return stats


if __name__ == "__main__":
    run_all_semiviz()
