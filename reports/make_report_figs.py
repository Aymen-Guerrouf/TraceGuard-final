"""Regenerate report-sized figures (legible at 100–170 mm print width)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

from src.eda_after import _frames
from src.eda import load_syscall_names
from src.features import VarianceReducer, build_features

OUT = Path("reports/report_assets/figures")
OUT.mkdir(parents=True, exist_ok=True)

INK = "#0d1b2a"
MUTED = "#6c8090"
TEAL = "#0f766e"
RED = "#c2412d"
GRID = "#dce4e2"
BLUE = "#3b7dd8"
AMBER = "#c2760a"
RAW = "#9aa7b8"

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


def nn_fig(seed: int = 0, k: int = 5):
    r, _ = _frames(seed)
    red = VarianceReducer(target=0.95)
    Xtr = red.fit_transform(r["X_train"])
    Xva = red.transform(r["X_val"])
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Xtr)
    d, _ = nn.kneighbors(Xva)
    d1, dk = d[:, 1], d[:, k]
    is_att = r["y_val"] == 1

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.28), dpi=300)
    for ax, dd, title in [
        (axes[0], d1, "nearest normal trace"),
        (axes[1], dk, f"{k}th nearest normal trace"),
    ]:
        bins = np.linspace(0, 2.6, 34)
        ax.hist(dd[~is_att], bins=bins, alpha=0.55, label="normal", color="#6f9fae")
        ax.hist(dd[is_att], bins=bins, histtype="step", linewidth=1.15,
                label="attack", color=RED)
        ax.set_xlim(0, 2.6)
        ax.set_yscale("log")
        ax.set_xlabel("cosine distance")
        ax.legend(frameon=False, loc="upper right")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.45, alpha=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("traces (log scale)")
    fig.tight_layout(pad=0.4, w_pad=1.2)
    fig.savefig(OUT / "after_nn_distances.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def heatmap_fig(seed: int = 0, top: int = 15):
    rC = build_features(rep="C", seed=seed)
    train_seqs = rC["tokens_train"]
    counts = Counter(t for s in train_seqs for t in s)
    top_ids = [i for i, _ in counts.most_common(top)]
    names = load_syscall_names()
    label = lambda t: names.get(t, f"UNK({t})")

    M = np.zeros((top, top))
    idx = {t: j for j, t in enumerate(top_ids)}
    for s in train_seqs:
        for a, b in zip(s[:-1], s[1:]):
            if a in idx and b in idx:
                M[idx[a], idx[b]] += 1
    row = M.sum(axis=1, keepdims=True)
    P = np.divide(M, row, out=np.zeros_like(M), where=row > 0)

    fig, ax = plt.subplots(figsize=(4.30, 3.92), dpi=300)
    sns.heatmap(
        pd.DataFrame(P, index=[label(t) for t in top_ids], columns=[label(t) for t in top_ids]),
        ax=ax, cmap="viridis", square=True, linewidths=0,
        cbar_kws={"label": "P(next | current)", "shrink": 0.66, "pad": 0.025},
    )
    ax.tick_params(axis="x", rotation=90, labelsize=6.2, length=0)
    ax.tick_params(axis="y", labelsize=6.4, length=0)
    ax.collections[0].colorbar.ax.tick_params(labelsize=6.2, length=2)
    ax.collections[0].colorbar.set_label("P(next | current)", fontsize=6.4, color=MUTED, labelpad=3)
    ax.set_xlabel("next call", fontsize=6.6, color=MUTED, labelpad=2)
    ax.set_ylabel("current call", fontsize=6.6, color=MUTED, labelpad=2)
    fig.tight_layout(pad=0.25)
    fig.savefig(OUT / "transition_heatmap.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def explanation_fig():
    """Three real traces through the explanation API: TP, FP, FN."""
    from src.explain import explain_trace
    df = pd.read_pickle("data/processed/adfa_traces.pkl").set_index("trace_id")
    cases = [
        ("Attack_Data_Master/Adduser_1/UAD-Adduser-1-1613.txt",
         "true positive", "#c2412d"),
        ("Training_Data_Master/UTD-0124.txt",
         "false positive (a normal trace)", "#c2760a"),
        ("Attack_Data_Master/Hydra_SSH_2/UAD-Hydra-SSH-2-2462.txt",
         "false negative", "#0f766e"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(6.9, 3.45), dpi=300, sharey=True)
    for ax, (tid, role, color) in zip(axes, cases):
        tokens = df.loc[tid, "tokens"]
        res = explain_trace(tokens)
        z = np.asarray(res["series"]["surprisal"], float)
        q = float(res["series"]["q95"])
        x = np.arange(z.size)
        ax.plot(x, z, lw=0.4, color=color, zorder=3)
        ax.fill_between(x, q, z, where=z >= q, color=color, alpha=0.18,
                        linewidth=0, zorder=2)
        ax.axhline(q, ls="--", lw=0.7, color=MUTED, zorder=1,
                   label="q95 = 2.46" if role == "true positive" else None)
        verdict = res["verdict"].upper()
        ax.set_title(
            f"{role}  ·  {len(tokens):,} calls  ·  score {res['score']:.2f}  "
            f"{'≥' if res['score'] >= res['threshold'] else '<'} {res['threshold']:.2f}"
            f"  →  {verdict}",
            loc="left", fontsize=6.2, color=INK, pad=2.5)
        ax.set_ylabel("surprisal", fontsize=6.0, color=MUTED)
        ax.set_xlim(0, z.size - 1)
        ax.set_ylim(0, 13.6)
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


def cross_dataset_fig():
    """E9 test: HDFS with duplicates vs leak-free, three models."""
    df = pd.read_csv("reports/results.csv")
    e = df[df.notes.fillna("").str.contains("E9 test", regex=False)].copy()
    e["ds"] = e.notes.str.extract(r"dataset=(\w+)")
    models = ["markov", "knn", "pca_recon"]
    names = ["Markov chain", "kNN distance", "PCA reconstruction"]
    g = e.groupby(["ds", "model"])[["pr_auc", "recall_at_5fpr"]].mean()

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5), dpi=300)
    x = np.arange(len(models))
    w = 0.34
    for ax, metric, title, lo in [
        (axes[0], "pr_auc", "PR-AUC", 0.90),
        (axes[1], "recall_at_5fpr", "recall @ 5% FPR", 0.48),
    ]:
        a = [g.loc[("hdfs", m), metric] for m in models]
        b = [g.loc[("hdfs_u", m), metric] for m in models]
        bars1 = ax.bar(x - w / 2, a, w, color="#9dc3e6", label="HDFS · duplicate-heavy")
        bars2 = ax.bar(x + w / 2, b, w, color=TEAL, label="HDFS · leak-free")
        for bars in (bars1, bars2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004,
                        f"{h:.2f}", ha="center", va="bottom", fontsize=5.7,
                        color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=6.0)
        ax.set_ylim(lo, 1.02)
        ax.set_title(title, pad=4, fontweight="semibold")
        ax.grid(axis="y", color=GRID, linewidth=0.45, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=6.0, length=2)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    axes[0].set_ylabel("PR-AUC", fontsize=6.4, color=MUTED)
    axes[1].set_ylabel("recall", fontsize=6.4, color=MUTED)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(OUT / "cross_dataset.png", dpi=300, bbox_inches="tight",
                pad_inches=0.02)
    plt.close(fig)


def few_labels_fig():
    """E10: PR-AUC vs labelled attack fraction."""
    df = pd.read_csv("reports/results.csv")
    e = df[df.notes.fillna("").str.contains("E10 semi-supervised", regex=False)].copy()
    e["frac"] = e.notes.str.extract(r"frac=([0-9.]+)").astype(float) * 100
    models = {"one_class_ref": ("One-class Markov (no labels)", TEAL, "o", "-"),
              "rf_few": ("Random forest on few labels", RED, "o", "-"),
              "self_training": ("Self-training", "#3b7dd8", "s", "--"),
              "label_spreading": ("Label spreading", "#7a5aa6", "D", "--")}
    g = e.groupby(["model", "frac"]).pr_auc.mean()

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.55), dpi=300,
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    xs = [1, 5, 10]
    for key, (label, color, marker, ls) in models.items():
        ys = [g.loc[(key, x)] for x in xs]
        ax.plot(xs, ys, marker=marker, ms=3.0, lw=1.2, ls=ls, color=color,
                label=label)
    ax.axhline(1.0, ls=":", lw=0.8, color="#8b9aa7")
    ax.text(1.05, 0.975, "in-sample ceiling (leaky)", fontsize=5.4,
            color=MUTED, va="top")
    ax.set_xticks(xs)
    ax.set_xticklabels(["1%", "5%", "10%"])
    ax.set_xlim(0.3, 10.7)
    ax.set_ylim(0.15, 1.04)
    ax.set_xlabel("labelled attacks (plus equal normals)", fontsize=6.2)
    ax.set_ylabel("PR-AUC on held-out validation", fontsize=6.2)
    ax.set_title("a few real labels change the ranking", pad=4,
                 fontweight="semibold")
    ax.legend(frameon=False, fontsize=5.5, loc="lower right",
              handlelength=1.4, borderpad=0.1, labelspacing=0.3)
    ax.grid(color=GRID, linewidth=0.45, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=6.0, length=2)

    ax = axes[1]
    keys = ["rf_few", "one_class_ref", "self_training", "label_spreading"]
    labels = ["Random forest\n(10% labels)", "Markov\n(no labels)",
              "Self-training\n(10%)", "Label spreading\n(10%)"]
    vals = [g.loc[(k, 10.0)] for k in keys]
    colors = [RED, TEAL, "#3b7dd8", "#7a5aa6"]
    ypos = np.arange(len(keys))[::-1]
    ax.barh(ypos, vals, color=colors, height=0.55)
    for y, v in zip(ypos, vals):
        ax.text(v + 0.012, y, f"{v:.2f}", va="center", fontsize=6.0, color=INK)
    ax.axvline(1.0, ls=":", lw=0.8, color="#8b9aa7")
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=5.7)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("PR-AUC at 10% labels", fontsize=6.2)
    ax.set_title("the 10%-label leaderboard", pad=4, fontweight="semibold")
    ax.yaxis.grid(False)
    ax.grid(axis="x", color=GRID, linewidth=0.45, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=6.0, length=2)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(OUT / "few_labels.png", dpi=300, bbox_inches="tight",
                pad_inches=0.02)
    plt.close(fig)


def threshold_fig():
    """E6 operating points at report size (means over seeds 0-4)."""
    df = pd.read_csv("reports/results.csv")
    e6 = df[df.notes.fillna("").str.contains("E6 thresholds", regex=False)].copy()
    order = ["q99", "q95", "F1-opt"]
    pretty = {"val_q99": "q99", "val_q95": "q95", "val_best_f1": "F1-opt"}
    e6["strategy"] = e6.threshold_strategy.map(pretty)
    agg = e6.groupby(["model", "strategy"])[["precision", "recall", "f1"]] \
            .mean().reset_index()
    colors = {"markov": TEAL, "knn": "#3b7dd8", "pca_recon": "#7a5aa6", "gmm": "#c2760a"}
    names = {"markov": "Markov chain", "knn": "kNN distance",
             "pca_recon": "PCA reconstruction", "gmm": "GMM"}

    fig, axes = plt.subplots(1, 2, figsize=(6.95, 2.55), dpi=300,
                             gridspec_kw={"width_ratios": [1.12, 1]})
    ax = axes[0]
    for model in ["markov", "knn", "pca_recon", "gmm"]:
        d = agg[agg.model == model].set_index("strategy").loc[order]
        ax.plot(d.recall, d.precision, "-o", ms=3.4, lw=1.25,
                color=colors[model], label=names[model], zorder=3)
        if model == "markov":
            for st, dx, dy, ha in [("q99", 0.012, 0.006, "left"),
                                   ("q95", 0.014, 0.004, "left"),
                                   ("F1-opt", -0.012, -0.010, "right")]:
                ax.annotate(st, (d.loc[st, "recall"] + dx, d.loc[st, "precision"] + dy),
                            fontsize=5.8, color=colors[model], ha=ha, va="bottom")
    ax.set_xlim(0.08, 0.97)
    ax.set_ylim(0.42, 0.83)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("operating points: q99 → q95 → F1-opt", pad=4, fontweight="semibold")
    ax.legend(frameon=False, loc="upper right", fontsize=6.0, handlelength=1.5,
              borderpad=0.1, labelspacing=0.35)
    ax.grid(color=GRID, linewidth=0.45, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    piv = (agg.pivot(index="model", columns="strategy", values="f1")
              .loc[["markov", "knn", "pca_recon", "gmm"], order])
    sns.heatmap(piv, ax=ax, cmap="Blues", annot=True, fmt=".2f",
                annot_kws={"fontsize": 6.2}, linewidths=0.8, linecolor="white",
                vmin=0.15, vmax=0.62,
                cbar_kws={"shrink": 0.55, "pad": 0.02, "label": "F1"})
    ax.set_yticklabels([names[m] for m in piv.index], fontsize=6.2, rotation=0)
    ax.set_xticklabels(["q99  (1% FPR)", "q95  (5% FPR)", "F1-optimised"],
                       fontsize=5.8, rotation=18, ha="right")
    ax.tick_params(length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("F1 at each operating point", pad=4, fontweight="semibold")
    ax.collections[0].colorbar.ax.tick_params(labelsize=5.6, length=2)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(OUT / "threshold_strategies.png", dpi=300,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def unseen_fig():
    """E8 held-out-type recall, no title, report size."""
    df = pd.read_csv("reports/results.csv")
    e8 = df[df.notes.fillna("").str.contains("E8 LOTO", regex=False)].copy()
    e8["held"] = e8.notes.map(
        lambda s: float(pd.Series([s]).str.extract(r"recall_heldout_test=([0-9.]+)")[0][0]))
    e8["type"] = e8.notes.str.extract(r"heldout=([A-Za-z_]+)")
    types = ["Adduser", "Hydra_FTP", "Hydra_SSH", "Java_Meterpreter",
             "Meterpreter", "Web_Shell"]
    models = ["markov", "knn", "pca_recon", "gmm"]
    names = {"markov": "Markov chain", "knn": "kNN distance",
             "pca_recon": "PCA reconstruction", "gmm": "Gaussian mixture"}
    piv = (e8.pivot_table(index="model", columns="type", values="held", aggfunc="mean")
             .loc[models, types])

    fig, ax = plt.subplots(figsize=(5.55, 2.30), dpi=300)
    sns.heatmap(piv, ax=ax, cmap="Greens", annot=True, fmt=".2f",
                annot_kws={"fontsize": 6.4}, linewidths=0.8, linecolor="white",
                vmin=0.15, vmax=1.0,
                cbar_kws={"shrink": 0.62, "pad": 0.02,
                          "label": "held-out recall (test)"})
    ax.set_yticklabels([names[m] for m in models], fontsize=6.4, rotation=0)
    ax.set_xticklabels(types, fontsize=5.9, rotation=32, ha="right")
    ax.tick_params(length=0)
    ax.set_xlabel("attack type never seen during threshold tuning", fontsize=6.2,
                  color=MUTED, labelpad=2)
    ax.set_ylabel("")
    ax.collections[0].colorbar.ax.tick_params(labelsize=5.8, length=2)
    ax.collections[0].colorbar.set_label("held-out recall (test)", fontsize=5.9,
                                         color=MUTED, labelpad=3)
    fig.tight_layout(pad=0.25)
    fig.savefig(OUT / "unseen_types.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def preprocessing_fig(seed: int = 0):
    r_raw, _ = _frames(seed, "A", "none")
    r_scl, _ = _frames(seed, "A", "maxabs")
    rep = r_raw["meta"]["pipeline"].named_steps["rep"]
    names = load_syscall_names()
    labels = [names.get(t, f"UNK({t})") for t in rep.vocab_list_] + [
        "log1p_len", "n_distinct", "unk_ratio"
    ]
    feats = [("read", labels.index("read")),
             ("n_distinct", labels.index("n_distinct")),
             ("log1p_len", labels.index("log1p_len"))]

    fig = plt.figure(figsize=(6.9, 6.15), dpi=300)
    outer = fig.add_gridspec(
        2, 2,
        left=0.074, right=0.985, top=0.878, bottom=0.072,
        width_ratios=[1.12, 1.0], height_ratios=[1.0, 1.0],
        wspace=0.38, hspace=0.42,
    )
    left = outer[:, 0].subgridspec(len(feats), 2, hspace=0.55, wspace=0.20)

    for row, (name, j) in enumerate(feats):
        raw = r_raw["X_train"][:, j].toarray().ravel()
        scl = r_scl["X_train"][:, j].toarray().ravel()
        for col, (vals, title, color) in enumerate([
            (raw, f"{name} — raw", RAW),
            (scl, f"{name} — MaxAbs", TEAL),
        ]):
            ax = fig.add_subplot(left[row, col])
            ax.hist(vals, bins=34, density=True, color=color, alpha=0.92,
                    edgecolor="white", linewidth=0.22)
            ax.set_title(title, fontsize=6.85, pad=2.6)
            ax.set_yticks([])
            ax.tick_params(labelsize=5.95, length=2.2, pad=1.3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left"]].set_visible(False)
            ax.grid(axis="x", color=GRID, linewidth=0.4, alpha=0.75)
            ax.set_axisbelow(True)
            if row == len(feats) - 1:
                ax.set_xlabel("value", fontsize=6.1, labelpad=1.4)

    fig.text(0.074, 0.980,
             "(a) Feature distributions before and after MaxAbs",
             fontsize=7.6, fontweight="semibold", color=INK, ha="left", va="top")

    # ---- (b) SVD cumulative variance curves ----------------------------- #
    ax_b = fig.add_subplot(outer[0, 1])
    for rep_name, color, label in [
        ("A", TEAL, "A · 173 features"),
        ("B2", BLUE, "B2 · 1,000 features"),
    ]:
        r = build_features(rep=rep_name, seed=seed, scaler="maxabs", cache=True)
        X = r["X_train"]
        k = min(X.shape[1] - 1, X.shape[0] - 1)
        svd = TruncatedSVD(n_components=k, random_state=0).fit(X)
        cum = np.cumsum(svd.explained_variance_ratio_)
        k95 = int(np.searchsorted(cum, 0.95) + 1)
        ax_b.plot(np.arange(1, len(cum) + 1), cum, color=color, lw=1.35,
                  label=f"{label} · 95% at {k95}")
        ax_b.axvline(k95, color=color, lw=0.65, ls=":", alpha=0.8)
    ax_b.axhline(0.95, color=AMBER, lw=0.8, ls="--")
    ax_b.text(620, 0.902, "95% target", fontsize=6.0, color=AMBER, va="bottom")
    ax_b.set_xlim(0, 1000)
    ax_b.set_ylim(0, 1.02)
    ax_b.set_xlabel("SVD components", fontsize=6.2, labelpad=1.6)
    ax_b.set_ylabel("cumulative variance", fontsize=6.2, labelpad=1.6)
    ax_b.set_title("(b) SVD variance curve", fontsize=7.5, fontweight="semibold",
                   loc="left", pad=4.0)
    ax_b.legend(frameon=False, fontsize=5.9, loc="lower right",
                handlelength=1.5, borderpad=0.1, labelspacing=0.4)
    ax_b.tick_params(labelsize=6.0, length=2.2, pad=1.3)
    ax_b.grid(color=GRID, linewidth=0.42, alpha=0.75)
    ax_b.set_axisbelow(True)
    ax_b.spines[["top", "right"]].set_visible(False)

    # ---- (c) sparsity ---------------------------------------------------- #
    ax_c = fig.add_subplot(outer[1, 1])
    reps = ["A", "A_idf", "B2", "B3"]
    rows = []
    for rep_name in reps:
        r = build_features(rep=rep_name, seed=seed, scaler="maxabs", cache=True)
        for split in ("train", "val", "test"):
            rows.append({"representation": rep_name, "split": split,
                         "sparsity": r["meta"]["sparsity_pct"][split]})
    data = pd.DataFrame(rows)
    piv = data.pivot(index="representation", columns="split", values="sparsity").loc[reps]
    y = np.arange(len(reps))[::-1]
    h = 0.25
    colors = {"train": "#9ec5f5", "val": "#5a9de0", "test": TEAL}
    for i, split in enumerate(("train", "val", "test")):
        vals = piv[split].to_numpy()
        off = (i - 1) * h
        ax_c.barh(y + off, vals, height=h, color=colors[split], label=split)
        for yy, v in zip(y + off, vals):
            ax_c.text(v + 0.9, yy, f"{v:.1f}", va="center", fontsize=5.1,
                      color=INK)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(reps, fontsize=6.4)
    ax_c.set_xlim(0, 103)
    ax_c.set_xlabel("zeros (%)", fontsize=6.2, labelpad=1.6)
    ax_c.set_title("(c) sparsity", fontsize=7.5,
                   fontweight="semibold", loc="left", pad=4.0)
    ax_c.legend(frameon=False, fontsize=5.9, loc="lower left",
                bbox_to_anchor=(0.45, 1.005), ncol=3, handlelength=1.1,
                columnspacing=0.6, borderpad=0.05)
    ax_c.tick_params(labelsize=6.0, length=2.2, pad=1.3)
    ax_c.grid(axis="x", color=GRID, linewidth=0.42, alpha=0.75)
    ax_c.set_axisbelow(True)
    ax_c.spines[["top", "right"]].set_visible(False)

    fig.savefig(OUT / "preprocessing_effect.png", dpi=300,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", OUT / "preprocessing_effect.png")


if __name__ == "__main__":
    preprocessing_fig()
    nn_fig()
    heatmap_fig()
    threshold_fig()
    unseen_fig()
    explanation_fig()
    cross_dataset_fig()
    few_labels_fig()
    print("saved", OUT / "preprocessing_effect.png", OUT / "after_nn_distances.png",
          OUT / "transition_heatmap.png", OUT / "threshold_strategies.png",
          OUT / "unseen_types.png", OUT / "explanation_demo.png")
