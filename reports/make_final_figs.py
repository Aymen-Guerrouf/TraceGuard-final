"""Regenerate the report's model-dependent figures for the deployed champion.

The baseline study used an order-5 Markov chain; the deployed champion is an
order-8 interpolated chain (threshold 3.3841). This script draws the same five
figures at the report's print size so the document and the served bundle agree.

Run:  PYTHONPATH=. .venv/bin/python reports/make_final_figs.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from src.data import PROCESSED_DIR, PROJECT_ROOT, SPLITS_DIR
from src.explain import explain_trace
from src.scoring import run_experiment

OUT = PROJECT_ROOT / "reports" / "report_assets" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#0d1b2a"
MUTED = "#6c8090"
TEAL = "#0f766e"
RED = "#c2412d"
GRID = "#dce4e2"
BLUE = "#3b7dd8"
AMBER = "#c2760a"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.6,
    "axes.titlesize": 7.8,
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.9,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "text.color": INK,
})


def deployed_config() -> dict:
    cfg = json.loads((PROJECT_ROOT / "models" / "final_config.json").read_text())
    cfg = cfg["final_models"]["markov"]["config"]
    return {k: cfg[k] for k in ("model", "rep", "scaler", "reducer", "model_params")}


CFG = deployed_config()


def _test_run(seed: int = 0) -> dict:
    return run_experiment({**CFG, "seed": seed, "eval_split": "test", "log": False})


# --------------------------------------------------------------------------- #
def fig_curves(r: dict) -> None:
    y = r["y_test"]
    s = np.asarray(r["scores_test"], float)
    thr = r["threshold"]
    fig, axes = plt.subplots(1, 2, figsize=(7.55, 2.82), dpi=300)

    fpr, tpr, _ = roc_curve(y, s)
    axes[0].plot(fpr, tpr, color=BLUE, lw=1.7,
                 label=f"Markov (ROC-AUC {r['metrics']['roc_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#999", lw=0.9)
    axes[0].set_xlabel("false-positive rate")
    axes[0].set_ylabel("true-positive rate")
    axes[0].set_title("ROC — test (seed 0)", fontsize=7.6, fontweight="semibold", loc="left")
    axes[0].legend(frameon=False, loc="lower right")

    p, rc, t = precision_recall_curve(y, s)
    axes[1].plot(rc, p, color=RED, lw=1.7,
                 label=f"PR-AUC {r['metrics']['pr_auc']:.3f}")
    i = int(np.argmin(np.abs(t - thr))) if t.size else 0
    axes[1].plot(rc[i], p[i], "o", ms=5.5, color=TEAL,
                 label=f"val_q95 (prec {p[i]:.2f}, rec {rc[i]:.2f})")
    prev = float(np.mean(y))
    axes[1].axhline(prev, ls=":", color="#777", lw=1.0)
    axes[1].annotate(f"prevalence {prev:.2f}", (0.68, prev + 0.012),
                     fontsize=6.4, color="#777")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_title("precision–recall — test (seed 0)", fontsize=7.6,
                      fontweight="semibold", loc="left")
    axes[1].legend(frameon=False, loc="lower left")

    for ax in axes:
        ax.grid(color=GRID, linewidth=0.45, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(pad=0.4, w_pad=1.4)
    fig.savefig(OUT / "final_curves.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved final_curves.png")


# --------------------------------------------------------------------------- #
def fig_confusion(r: dict) -> None:
    y = r["y_test"]
    s = np.asarray(r["scores_test"], float)
    thr = r["threshold"]
    cm = confusion_matrix(y, (s >= thr).astype(int))

    fig, axes = plt.subplots(1, 2, figsize=(7.55, 2.88), dpi=300)
    ax = axes[0]
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    fontsize=9, color="white" if cm[i, j] > cm.max() * 0.55 else INK,
                    fontweight="semibold")
    ax.set_xticks([0, 1]), ax.set_yticks([0, 1])
    ax.set_xticklabels(["normal", "attack"]), ax.set_yticklabels(["normal", "attack"])
    ax.set_xlabel("predicted"), ax.set_ylabel("true")
    ax.set_title(f"confusion matrix @ val_q95 = {thr:.2f}", fontsize=7.5,
                 fontweight="semibold", loc="left")
    ax.grid(False)

    ax = axes[1]
    ax.hist(s[y == 0], bins=60, alpha=0.65, color="#2a9d8f", label="normals")
    ax.hist(s[y == 1], bins=60, alpha=0.65, color=RED, label="attacks")
    ax.axvline(thr, color="#333", lw=1.4, ls="--")
    ax.annotate(f"threshold {thr:.2f}", (thr, ax.get_ylim()[1] * 0.9),
                fontsize=6.6, ha="left", xytext=(3, 0), textcoords="offset points")
    ax.set_xlabel("mean per-transition surprisal")
    ax.set_yscale("log")
    ax.set_ylabel("traces (log)")
    ax.set_title("score distributions", fontsize=7.5, fontweight="semibold", loc="left")
    ax.legend(frameon=False)
    ax.grid(color=GRID, linewidth=0.45, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(pad=0.4, w_pad=1.6)
    fig.savefig(OUT / "final_confusion.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved final_confusion.png")


# --------------------------------------------------------------------------- #
def fig_errors(r: dict) -> None:
    df = pd.read_pickle(PROCESSED_DIR / "adfa_traces.pkl").set_index("trace_id")
    y = r["y_test"]
    s = np.asarray(r["scores_test"], float)
    thr = r["threshold"]
    types = df.loc[r["feats"]["ids_test"]].attack_type.to_numpy()
    lengths = np.array([len(t) for t in r["feats"]["tokens_test"]])

    fn = (y == 1) & (s < thr)
    tp = (y == 1) & (s >= thr)
    order = pd.Series(types[y == 1]).value_counts()
    det = [int(((types == t) & tp).sum()) for t in order.index]
    mis = [int(((types == t) & fn).sum()) for t in order.index]

    fig, axes = plt.subplots(1, 2, figsize=(7.9, 2.85), dpi=300)
    ax = axes[0]
    yy = np.arange(len(order))
    ax.barh(yy, det, color="#2a9d8f", height=0.6, label="detected (TP)")
    ax.barh(yy, mis, left=det, color=RED, height=0.6, label="missed (FN)")
    for i, (d, m) in enumerate(zip(det, mis)):
        ax.text(d + m + 2, i, f"{d}/{d+m}", va="center", fontsize=6.3)
    ax.set_yticks(yy), ax.set_yticklabels(order.index)
    ax.invert_yaxis()
    ax.set_xlabel("test attack traces")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("detection vs miss by attack type (seed 0)", fontsize=7.5,
                 fontweight="semibold", loc="left")

    ax = axes[1]
    groups = [(lengths[fn], "FN attacks"), (lengths[tp], "TP attacks")]
    bp = ax.boxplot([g[0] for g in groups], tick_labels=[g[1] for g in groups],
                    showfliers=False, patch_artist=True, widths=0.5)
    for box in bp["boxes"]:
        box.set_facecolor(RED)
        box.set_alpha(0.55)
    for i, (vals, _) in enumerate(groups, 1):
        ax.annotate(f"median {int(np.median(vals))}", (i + 0.26, np.median(vals)),
                    fontsize=6.4, va="center")
    ax.set_ylabel("trace length (syscalls)")
    ax.set_title(f"missed attacks are longer "
                 f"(median {int(np.median(lengths[fn]))} vs {int(np.median(lengths[tp]))})",
                 fontsize=7.4, fontweight="semibold", loc="left")

    for ax in axes:
        ax.grid(axis="x" if ax is axes[1] else "x", color=GRID, linewidth=0.45, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(pad=0.4, w_pad=1.4)
    fig.savefig(OUT / "error_anatomy.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved error_anatomy.png")


# --------------------------------------------------------------------------- #
def fig_improvement() -> None:
    df = pd.read_csv(PROJECT_ROOT / "reports" / "improvement_cycle.csv")
    df = df[df.model.isin(["markov", "knn", "pca_recon"])]
    models = ["markov", "knn", "pca_recon"]
    labels = ["Markov", "kNN", "PCA"]
    splits = [("val", "validation"), ("test", "test")]

    fig, axes = plt.subplots(1, 2, figsize=(7.55, 2.75), dpi=300, sharey=False)
    x = np.arange(len(models))
    w = 0.36
    for ax, (split, title) in zip(axes, splits):
        base, imp, err_b, err_i = [], [], [], []
        for m in models:
            g = df[(df.model == m) & (df.eval_split == split)]
            b = g[g.config == "baseline"].pr_auc
            i = g[g.config == "improved"].pr_auc
            base.append(b.mean()); imp.append(i.mean())
            err_b.append(b.std()); err_i.append(i.std())
        ax.bar(x - w / 2, base, w, color="#9aa7b8", label="baseline",
               yerr=err_b, capsize=2, error_kw={"lw": 0.7})
        ax.bar(x + w / 2, imp, w, color=TEAL, label="improved",
               yerr=err_i, capsize=2, error_kw={"lw": 0.7})
        for xi, b, i in zip(x, base, imp):
            ax.text(xi - w / 2, b + 0.015, f"{b:.3f}", ha="center", fontsize=6.0)
            ax.text(xi + w / 2, i + 0.015, f"{i:.3f}", ha="center", fontsize=6.0)
        ax.set_xticks(x), ax.set_xticklabels(labels)
        ax.set_ylim(0, 0.9)
        ax.set_ylabel("PR-AUC (mean ± SD, 5 seeds)")
        ax.set_title(f"{title}: before vs after", fontsize=7.5,
                     fontweight="semibold", loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.45, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout(pad=0.4, w_pad=1.4)
    fig.savefig(OUT / "improvement_cycle.png", dpi=300,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved improvement_cycle.png")


# --------------------------------------------------------------------------- #
CASES = [
    ("Attack_Data_Master/Adduser_1/UAD-Adduser-1-1613.txt",
     "true positive", RED),
    ("Validation_Data_Master/UVD-4207.txt",
     "false positive (a normal trace)", AMBER),
    ("Attack_Data_Master/Hydra_SSH_2/UAD-Hydra-SSH-2-2462.txt",
     "false negative", TEAL),
]


def fig_explanation() -> None:
    df = pd.read_pickle(PROCESSED_DIR / "adfa_traces.pkl").set_index("trace_id")
    fig, axes = plt.subplots(3, 1, figsize=(6.9, 3.45), dpi=300, sharey=True)
    for ax, (tid, role, color) in zip(axes, CASES):
        tokens = df.loc[tid, "tokens"]
        res = explain_trace(tokens)
        z = np.asarray(res["series"]["surprisal"], float)
        q = float(res["series"]["q95"])
        xx = np.arange(z.size)
        ax.plot(xx, z, lw=0.4, color=color, zorder=3)
        ax.fill_between(xx, q, z, where=z >= q, color=color, alpha=0.14,
                        linewidth=0, zorder=2)
        ax.axhline(q, ls="--", lw=0.7, color=MUTED, zorder=1,
                   label=f"q95 = {q:.2f}" if role == "true positive" else None)
        verdict = res["verdict"].upper()
        ax.set_title(
            f"{role}  ·  {len(tokens):,} calls  ·  score {res['score']:.2f}  "
            f"{'≥' if res['score'] >= res['threshold'] else '<'} {res['threshold']:.2f}"
            f"  →  {verdict}",
            loc="left", fontsize=6.2, color=INK, pad=2.5)
        ax.set_ylabel("surprisal", fontsize=6.0, color=MUTED)
        ax.set_xlim(0, z.size - 1)
        ax.set_ylim(0, 22.0)
        ax.tick_params(labelsize=5.8, length=2, pad=1.5)
        ax.xaxis.grid(False)
        ax.grid(axis="y", color=GRID, linewidth=0.4, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].legend(loc="upper right", bbox_to_anchor=(0.93, 1.0),
                   frameon=False, fontsize=5.8, handlelength=1.6,
                   borderaxespad=0.0, borderpad=0.1)
    axes[-1].set_xlabel("position in the trace (transition index)", fontsize=6.2,
                        color=MUTED)
    fig.tight_layout(pad=0.3, h_pad=0.55)
    fig.savefig(OUT / "explanation_demo.png", dpi=300,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved explanation_demo.png")


if __name__ == "__main__":
    r0 = _test_run(0)
    fig_curves(r0)
    fig_confusion(r0)
    fig_errors(r0)
    fig_improvement()
    fig_explanation()
