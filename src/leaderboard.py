"""Phase 7 leaderboard + ablation figures.

Everything reads reports/results.csv (tag-filtered); the score-based figures
re-fit the champion models with log=False so no new rows are logged.
Figures land in reports/figures/phase7_*.png.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

from src.data import PROJECT_ROOT
from src.eda import ATTACK_TYPES, FIG_DIR, PALETTE
from src.scoring import load_results, run_experiment

sns.set_theme(style="whitegrid", context="notebook")

BEST_JSON = PROJECT_ROOT / "reports" / "phase7_best_configs.json"
MODEL_TITLES = {"iforest": "Isolation Forest", "ocsvm": "One-Class SVM", "lof": "LOF",
                "knn": "kNN distance", "pca_recon": "PCA reconstruction", "gmm": "GMM"}


def _e1_agg() -> pd.DataFrame:
    df = load_results()
    e1 = df[df["tag"] == "E1 leaderboard"]
    return (e1.groupby("model")
              .agg(pr_mean=("pr_auc", "mean"), pr_std=("pr_auc", "std"),
                   r5_mean=("recall_at_5fpr", "mean"), r5_std=("recall_at_5fpr", "std"),
                   roc_mean=("roc_auc", "mean"), rep=("representation", "first")))


def _champion_cfg(model: str, seed: int = 0) -> dict:
    info = json.loads(BEST_JSON.read_text())[model]
    return {"model": model, "rep": info["best_rep"], "reducer": info["reducer"],
            "model_params": info["best_params"], "seed": seed, "log": False,
            "threshold_strategy": "val_q95"}


def _run_val(model: str, seed: int = 0) -> dict:
    r = run_experiment(_champion_cfg(model, seed))
    return {"scores": r["scores_val"], "y": r["y_val"], "per_type": r["per_type_recall"]}


# --------------------------------------------------------------------------- #
def fig_leaderboard(out=FIG_DIR / "phase7_leaderboard.png"):
    g = _e1_agg().sort_values("pr_mean")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    y = np.arange(len(g))
    labels = [f"{MODEL_TITLES[m]} ({r.rep})" for m, r in g.iterrows()]

    axes[0].barh(y, g.pr_mean, xerr=g.pr_std, color="#3b7dd8", alpha=0.85)
    axes[0].axvline(0.176, ls="--", lw=1, color="gray")
    axes[0].annotate("random (prevalence)", (0.19, 0.1), fontsize=8, color="gray")
    axes[0].set_xlabel("PR-AUC on validation (mean ± std, seeds 0–4)")
    axes[1].barh(y, g.r5_mean, xerr=g.r5_std, color="#e07b39", alpha=0.85)
    axes[1].set_xlabel("recall at 5% FPR")
    for ax in axes:
        ax.set_yticks(y, labels)
    fig.suptitle("Phase 7 · E1 leaderboard — one-class detectors (train normal only)", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, g.sort_values("pr_mean", ascending=False)


def fig_curves(seed: int = 0, models=("knn", "pca_recon", "gmm", "lof"),
               out=FIG_DIR / "phase7_roc_pr_curves.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for model in models:
        d = _run_val(model, seed)
        fpr, tpr, _ = roc_curve(d["y"], d["scores"])
        prec, rec, _ = precision_recall_curve(d["y"], d["scores"])
        axes[0].plot(fpr, tpr, label=f"{MODEL_TITLES[model]} (AUC {np.trapezoid(tpr, fpr):.2f})")
        axes[1].plot(rec, prec, label=MODEL_TITLES[model])
    axes[1].axhline(0.176, ls="--", lw=1, color="gray")
    axes[1].annotate("random (prevalence)", (0.55, 0.19), fontsize=8, color="gray")
    axes[0].set_title("ROC (validation)"), axes[1].set_title("Precision–Recall (validation)")
    axes[0].set_xlabel("FPR"), axes[0].set_ylabel("TPR")
    axes[1].set_xlabel("recall"), axes[1].set_ylabel("precision")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle(f"Phase 7 · champion-model curves (val, seed {seed})", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig


def fig_score_distributions(seed: int = 0, models=("knn", "pca_recon", "gmm"),
                            out=FIG_DIR / "phase7_score_distributions.png"):
    fig, axes = plt.subplots(1, len(models), figsize=(4.1 * len(models), 3.6))
    for ax, model in zip(np.atleast_1d(axes), models):
        d = _run_val(model, seed)
        s, y = d["scores"], d["y"]
        lo, hi = np.min(s), np.max(s)
        bins = np.linspace(lo, hi, 35)
        ax.hist(s[y == 0], bins=bins, alpha=0.65, label="normal", color=PALETTE["normal"])
        ax.hist(s[y == 1], bins=bins, alpha=0.65, label="attack", color=PALETTE["attack"])
        ax.set_yscale("log")
        ax.set_title(f"{MODEL_TITLES[model]} — anomaly score", fontsize=11)
        ax.set_xlabel("score (higher = weirder)")
    axes[0].set_ylabel("traces (log)")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Phase 7 · score distributions normal vs attack (val, seed {seed})", y=1.03)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig


def fig_per_type(model: str = "knn", seeds=(0, 1, 2, 3, 4),
                 out=FIG_DIR / "phase7_per_type_recall.png"):
    rows = []
    for seed in seeds:
        d = _run_val(model, seed)
        for t, r in d["per_type"].items():
            rows.append({"attack_type": t, "recall": r, "seed": seed})
    df = pd.DataFrame(rows)
    order = df.groupby("attack_type")["recall"].mean().sort_values().index

    fig, ax = plt.subplots(figsize=(8, 3.8))
    sns.barplot(data=df, x="attack_type", y="recall", order=order, ax=ax,
                color="#3b7dd8", errorbar="sd")
    ax.axhline(df.recall.mean(), ls="--", lw=1, color="gray")
    ax.annotate(f"overall recall (mean) = {df.recall.mean():.2f}", (0.02, df.recall.mean() + 0.02),
                fontsize=8, color="gray")
    ax.set_title(f"Phase 7 · per-attack-type recall — {MODEL_TITLES[model]}, "
                 f"mean ± sd over seeds {seeds[0]}–{seeds[-1]}")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, df.groupby("attack_type")["recall"].agg(["mean", "std", "count"])


def fig_e2_heatmap(out=FIG_DIR / "phase7_e2_heatmap.png"):
    df = load_results()
    e2 = df[df["tag"] == "E2 rep-ablation"]
    piv = e2.pivot_table(index="model", columns="representation",
                         values="pr_auc", aggfunc="mean")
    piv = piv.reindex(index=[m for m in MODEL_TITLES if m in piv.index],
                      columns=[c for c in ["A", "B2", "B3", "AB"] if c in piv.columns])
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="Blues", ax=ax,
                cbar_kws={"label": "PR-AUC (mean over seeds 0–4)"})
    ax.set_title("Phase 7 · E2 — representation ablation (IF / OCSVM / GMM / PCA-recon)")
    ax.set_ylabel(""), ax.set_xlabel("representation")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, piv


def fig_e3_heatmap(out=FIG_DIR / "phase7_e3_heatmap.png"):
    df = load_results()
    e3 = df[df["tag"] == "E3 scaling-reduction"].copy()
    e3["preproc"] = e3["preprocessing"].str.replace("+", " + ")
    piv = e3.pivot_table(index="model", columns="preproc", values="pr_auc", aggfunc="mean")
    piv = piv.reindex(index=[m for m in MODEL_TITLES if m in piv.index])
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="Blues", ax=ax,
                cbar_kws={"label": "PR-AUC (seed 0)"})
    ax.set_title("Phase 7 · E3 — scaler × SVD ablation (rep A: 'raw' = no reducer)")
    ax.set_ylabel(""), ax.set_xlabel("preprocessing")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, piv


def run_all_leaderboard() -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    _, stats["leaderboard"] = fig_leaderboard()
    fig_curves()
    fig_score_distributions()
    _, stats["per_type_knn"] = fig_per_type("knn")
    _, stats["e2"] = fig_e2_heatmap()
    _, stats["e3"] = fig_e3_heatmap()
    print("saved 6 phase7_* figures ->", FIG_DIR)
    return stats


if __name__ == "__main__":
    run_all_leaderboard()
