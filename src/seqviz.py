"""Phase 8 — sequence-model figures (Markov grid, E4/E5, leaderboard, segments).

Everything reads reports/results.csv (tag-filtered); the suspicious-segments
figure re-fits the champion Markov chain with log=False. The per-transition
surprisal view (fig_suspicious_segments) is the prototype of the Phase-12
app's "suspicious segments" panel.
Figures land in reports/figures/phase8_*.png.
"""
from __future__ import annotations

import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data import PROJECT_ROOT
from src.eda import FIG_DIR, PALETTE
from src.scoring import load_results, run_experiment

sns.set_theme(style="whitegrid", context="notebook")

BEST_JSON = PROJECT_ROOT / "reports" / "phase8_best_configs.json"
SYSCALL_TBL = PROJECT_ROOT / "data" / "raw" / "syscall_32.tbl"

MODEL_TITLES = {**{"iforest": "Isolation Forest", "ocsvm": "One-Class SVM",
                   "lof": "LOF", "knn": "kNN distance",
                   "pca_recon": "PCA reconstruction", "gmm": "GMM",
                   "markov": "Markov chain (order-5)", "hmm": "Hidden Markov Model"}}


def _syscall_names() -> dict[int, str]:
    """id -> syscall name from the Linux 32-bit syscall table (ADFA platform)."""
    names: dict[int, str] = {}
    with open(SYSCALL_TBL) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 3 and parts[0].isdigit():
                names[int(parts[0])] = parts[2]
    return names


def _champion_markov_run(seed: int = 0) -> dict:
    params = json.loads(BEST_JSON.read_text())["markov"]["best_params"]
    return run_experiment({"dataset": "adfa", "rep": "C", "scaler": "maxabs",
                           "reducer": None, "seed": seed, "model": "markov",
                           "model_params": params, "log": False,
                           "threshold_strategy": "val_q95", "eval_split": "val"})


# --------------------------------------------------------------------------- #
def fig_markov_grid(out=FIG_DIR / "phase8_markov_grid.png"):
    """E4 grid: val PR-AUC of every (k, alpha) cell, backoff on vs off (seed 0)."""
    df = load_results()
    mk = df[(df["tag"] == "P8 grid") & (df["model"] == "markov")].copy()
    mk["k"] = mk["hyperparams_json"].map(lambda s: json.loads(s)["k"])
    mk["alpha"] = mk["hyperparams_json"].map(lambda s: json.loads(s)["alpha"])
    mk["backoff"] = mk["hyperparams_json"].map(lambda s: json.loads(s)["backoff"])

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    for ax, backoff, title in zip(axes, [True, False],
                                  ["with backoff (order k → 1)", "no backoff (full order k only)"]):
        sub = mk[mk["backoff"] == backoff]
        piv = sub.pivot_table(index="k", columns="alpha", values="pr_auc", aggfunc="mean")
        sns.heatmap(piv, annot=True, fmt=".3f", cmap="Blues", ax=ax,
                    vmin=0.42, vmax=0.58, cbar=False)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("smoothing α")
        ax.set_ylabel("order k" if backoff else "")
    fig.suptitle("Phase 8 · Markov grid — mean val PR-AUC (seed 0); best: k=5, α=0.01, backoff",
                 y=1.04)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, mk.groupby(["backoff", "k"])["pr_auc"].mean().unstack(0).round(3)


def fig_e4_order(out=FIG_DIR / "phase8_e4_order_effect.png"):
    """E4: PR-AUC and recall@5FPR as a function of the Markov order k (seeds 0–4)."""
    df = load_results()
    e4 = df[df["tag"] == "E4 order-effect"].copy()
    e4["k"] = e4["hyperparams_json"].map(lambda s: json.loads(s)["k"])
    g = (e4.groupby("k")
           .agg(pr=("pr_auc", "mean"), pr_sd=("pr_auc", "std"),
                r5=("recall_at_5fpr", "mean"), r5_sd=("recall_at_5fpr", "std"))
           .reindex([1, 2, 3, 5]))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    axes[0].errorbar(g.index, g.pr, yerr=g.pr_sd, marker="o", ms=6, capsize=3,
                     color="#3b7dd8")
    axes[0].set_ylabel("PR-AUC (mean ± sd, seeds 0–4)")
    axes[1].errorbar(g.index, g.r5, yerr=g.r5_sd, marker="s", ms=6, capsize=3,
                     color="#e07b39")
    axes[1].set_ylabel("recall at 5% FPR")
    for ax in axes:
        ax.set_xlabel("Markov order k")
        ax.set_xticks([1, 2, 3, 5])
    fig.suptitle("Phase 8 · E4 — order effect: longer contexts → better and more stable",
                 y=1.03)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, g.round(3)


def fig_e5_aggregation(out=FIG_DIR / "phase8_e5_aggregation.png"):
    """E5: trace-level score = how the per-transition surprisal is aggregated."""
    df = load_results()
    e5 = df[df["tag"] == "E5 aggregation-effect"]
    e5 = e5.assign(agg=e5["hyperparams_json"].map(lambda s: json.loads(s)["aggregation"]))
    g = e5.groupby("agg").agg(pr=("pr_auc", "mean"), sd=("pr_auc", "std"),
                              r5=("recall_at_5fpr", "mean")).sort_values("pr")
    titles = {"mean": "mean surprisal", "max": "max surprisal", "top5_mean": "top-5 mean",
              "top10_mean": "top-10 mean", "frac_rare": "frac. rare transitions"}
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.barh([titles[i] for i in g.index], g.pr, xerr=g.sd, color="#3b7dd8",
            alpha=0.85, capsize=3)
    for i, (idx, row) in enumerate(g.iterrows()):
        ax.text(row.pr + row.sd + 0.008, i, f"{row.pr:.3f}", va="center", fontsize=9)
    ax.set_xlabel("PR-AUC (mean ± sd, seeds 0–4) — champion config k=5, α=0.01, backoff")
    ax.set_xlim(0, 0.68)
    ax.set_title("Phase 8 · E5 — how to aggregate per-transition surprisal into one trace score")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, g.round(3)


def fig_leaderboard_seq(out=FIG_DIR / "phase8_leaderboard.png"):
    """Phase 7 E1 champions + Phase 8 champions (markov/hmm), one comparison."""
    df = load_results()
    rows = df[df["tag"].isin(["E1 leaderboard", "P8 champion"])]
    g = (rows.groupby("model")
             .agg(pr=("pr_auc", "mean"), sd=("pr_auc", "std"),
                  rep=("representation", "first"))
             .sort_values("pr"))
    labels = [f"{MODEL_TITLES.get(m, m)}" for m in g.index]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    colors = ["#2a9d8f" if m in ("markov", "hmm") else "#3b7dd8" for m in g.index]
    ax.barh(labels, g.pr, xerr=g.sd, color=colors, alpha=0.85, capsize=3)
    ax.axvline(0.176, ls="--", lw=1, color="gray")
    ax.annotate("random (prevalence)", (0.19, 0.2), fontsize=8, color="gray")
    ax.set_xlabel("PR-AUC on validation (mean ± std, seeds 0–4)")
    ax.set_title("Phase 8 · sequence models on the project leaderboard "
                 "(teal = Phase 8, blue = Phase 7)")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, g.iloc[::-1].round(3)


def fig_suspicious_segments(seed: int = 0,
                            out=FIG_DIR / "phase8_suspicious_segments.png"):
    """Per-transition surprisal for one high-scoring attack vs one median normal.

    This is the prototype of the Phase-12 app's 'suspicious segments' panel:
    the shaded windows are the top-5 most surprising 10-transition segments,
    annotated with the syscall names (Linux 32-bit table).
    """
    r = _champion_markov_run(seed)
    s, y = r["scores_val"], r["y_val"]
    toks = r["feats"]["tokens_val"]
    model = r["model"]
    names = _syscall_names()

    traces = pd.read_pickle(PROJECT_ROOT / "data" / "processed" / "adfa_traces.pkl")
    types = traces.set_index("trace_id")["attack_type"]

    # q95 of per-transition surprisal over TRAIN NORMAL traces (reference line)
    ztrain = np.concatenate([model.transition_scores(t) for t in r["feats"]["tokens_train"]])
    q95 = float(np.quantile(ztrain, 0.95))

    i_att = int(np.argmax(np.where(y == 1, s, -np.inf)))
    i_norm = int(np.where(y == 0)[0][np.argsort(s[y == 0])[len(y[y == 0]) // 2]])
    ids_val = r["feats"]["ids_val"]

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 5.6))
    for ax, i, title, annotate in [
        (axes[0], i_att, f"attack trace · {types.loc[ids_val[i_att]]}"
                         f" · trace score {s[i_att]:.2f}", True),
        (axes[1], i_norm, f"normal trace (median score) · trace score {s[i_norm]:.2f}", False),
    ]:
        z = model.transition_scores(toks[i])
        t = np.arange(len(z))
        ax.plot(t, z, lw=0.7, color=PALETTE["attack"] if i == i_att else PALETTE["normal"])
        ax.axhline(q95, color="gray", ls="--", lw=1)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_ylabel("surprisal  $-\\log P$")
        if annotate:
            top = np.argsort(z)[-5:][::-1]
            for t0 in top:
                ax.axvspan(t0 - 8, t0 + 2, color="red", alpha=0.12)
                peak = int(t0)
                label = names.get(toks[i][peak], f"id{toks[i][peak]}")
                ax.annotate(label, (peak, z[peak] + 0.15), rotation=90,
                            fontsize=6, color="darkred", ha="center")
    axes[0].annotate(f"gray dashed: 95th pct of train-normal per-transition surprisal ({q95:.2f})",
                     (0.99, 0.03), xycoords="axes fraction", ha="right", fontsize=7, color="gray")
    for ax in axes:
        ax.set_xlabel("transition index")
    fig.suptitle("Phase 8 · suspicious segments — champion Markov chain (order-5, "
                 "per-transition surprisal, val seed 0)", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, {"attack_trace_score": float(s[i_att]), "normal_trace_score": float(s[i_norm]),
                 "q95_transition": q95}


def run_all_seqviz() -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    _, stats["grid"] = fig_markov_grid()
    _, stats["e4"] = fig_e4_order()
    _, stats["e5"] = fig_e5_aggregation()
    _, stats["leaderboard"] = fig_leaderboard_seq()
    _, stats["segments"] = fig_suspicious_segments()
    print("saved 5 phase8_* figures ->", FIG_DIR)
    return stats


if __name__ == "__main__":
    run_all_seqviz()
