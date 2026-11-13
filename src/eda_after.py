"""Exploratory data analysis — AFTER preprocessing (Phase 5).

Uses the leakage-safe feature matrices from src.features.build_features
(fit on train only). Every figure function saves a 200-dpi PNG into
reports/figures/ with the `after_` prefix and returns the figure.

Figures
-------
- after_scaling_effect.png      : raw vs. MaxAbs-scaled distributions of 4 features
- after_sparsity.png            : sparsity per representation
- after_pca_variance.png        : cumulative explained variance (A and B2)
- after_projection_class.png    : 2D PCA / t-SNE / UMAP colored by class
- after_projection_attacktype.png: same, colored by attack type
- after_nn_distances.png        : nearest-neighbor distances, normal vs. attack
- after_transition_heatmap.png  : order-1 transition probabilities (train normal)

Usage:
    from src.eda_after import run_all_after
    stats = run_all_after(seed=0)
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data import PROCESSED_DIR, PROCESSED_DIR as _P
from src.eda import FIG_DIR, PALETTE, ATTACK_TYPES, load_syscall_names
from src.features import build_features, VarianceReducer

sns.set_theme(style="whitegrid", context="notebook")
ATTACK_COLORS = dict(zip(ATTACK_TYPES, sns.color_palette("tab10", len(ATTACK_TYPES))))


def _frames(seed: int = 0, rep: str = "A", scaler: str = "maxabs", cache: bool = False):
    r = build_features(rep=rep, seed=seed, scaler=scaler, cache=cache)
    df = pd.read_pickle(PROCESSED_DIR / "adfa_traces.pkl").set_index("trace_id")
    att = {tid: df.at[tid, "attack_type"] for tid in r["ids_test"]}
    return r, att


# --------------------------------------------------------------------------- #
def fig_scaling_effect(seed: int = 0, out_dir: Path = FIG_DIR):
    feats = [("read", None), ("futex", None), ("log1p_len", -3), ("unk_ratio", -1)]
    r_raw, _ = _frames(seed, "A", scaler="none")
    r_scl, _ = _frames(seed, "A", scaler="maxabs")
    rep = r_raw["meta"]["pipeline"].named_steps["rep"]
    names = load_syscall_names()
    labels = [names.get(t, f"UNK({t})") for t in rep.vocab_list_] + ["log1p_len", "n_distinct", "unk_ratio"]

    fig, axes = plt.subplots(len(feats), 2, figsize=(10, 2.1 * len(feats)))
    for row, (name, pos) in enumerate(feats):
        j = labels.index(name) if pos is None else rep.vocab_list_.__len__() + (3 + pos)
        raw = r_raw["X_train"][:, j].toarray().ravel()
        scl = r_scl["X_train"][:, j].toarray().ravel()
        axes[row, 0].hist(raw, bins=40, density=True, color="#9aa7b8")
        axes[row, 0].set_title(f"{name} — raw", fontsize=10)
        axes[row, 1].hist(scl, bins=40, density=True, color="#3b7dd8")
        axes[row, 1].set_title(f"{name} — MaxAbs scaled", fontsize=10)
        axes[row, 0].set_ylabel("density")
    for ax in axes.ravel():
        ax.set_yticklabels([])
    fig.suptitle("AFTER preprocessing — feature distributions before vs. after scaling (train)", y=1.0)
    fig.tight_layout()
    fig.savefig(out_dir / "after_scaling_effect.png", dpi=200, bbox_inches="tight")
    return fig


def fig_sparsity(seed: int = 0, out_dir: Path = FIG_DIR):
    reps = ["A", "A_idf", "B2", "B3"]
    rows = []
    for rep in reps:
        r = build_features(rep=rep, seed=seed, cache=False)
        for s in ("train", "val", "test"):
            rows.append({"representation": rep, "split": s,
                         "sparsity %": r["meta"]["sparsity_pct"][s]})
    data = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sns.barplot(data=data, x="representation", y="sparsity %", hue="split", ax=ax,
                palette=["#9ec5f5", "#5a9de0", "#2b6cb8"])
    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f", fontsize=8)
    ax.set_title("AFTER preprocessing — feature-matrix sparsity per representation")
    ax.set_ylabel("zeros (%)")
    fig.tight_layout()
    fig.savefig(out_dir / "after_sparsity.png", dpi=200, bbox_inches="tight")
    return fig, data


def fig_pca_variance(seed: int = 0, out_dir: Path = FIG_DIR):
    from sklearn.decomposition import TruncatedSVD
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    info = {}
    for ax, rep in zip(axes, ["A", "B2"]):
        r = build_features(rep=rep, seed=seed, cache=False)
        X = r["X_train"]
        k = min(X.shape[1] - 1, X.shape[0] - 1)
        svd = TruncatedSVD(n_components=k, random_state=0)
        svd.fit(X)
        cum = np.cumsum(svd.explained_variance_ratio_)
        k95 = int(np.searchsorted(cum, 0.95) + 1)
        info[rep] = {"k95": k95, "n_features": X.shape[1]}
        ax.plot(np.arange(1, len(cum) + 1), cum, color="#3b7dd8")
        for q in (0.90, 0.95, 0.99):
            ax.axhline(q, ls="--", lw=0.8, color="gray")
            ax.annotate(f"{int(q*100)}%", (1, q), fontsize=8, va="bottom")
        ax.set_title(f"{rep} — cumulative explained variance (95% at {k95}/{X.shape[1]} features)")
        ax.set_xlabel("# SVD components")
        ax.set_ylabel("cumulative explained variance")
    fig.suptitle("AFTER preprocessing — PCA explained-variance curves", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "after_pca_variance.png", dpi=200, bbox_inches="tight")
    return fig, info


def _projections(seed: int = 0, max_train: int = 1500, pca_dim: int = 30):
    r, att = _frames(seed)
    X_tr, X_te = r["X_train"], r["X_test"]
    rng = np.random.RandomState(0)
    tr_idx = rng.choice(X_tr.shape[0], size=min(max_train, X_tr.shape[0]), replace=False)

    pca30 = TruncatedSVD_safe(pca_dim)
    Z_tr = pca30.fit_transform(X_tr[tr_idx])
    Z_te = pca30.transform(X_te)

    tsne = TSNE_safe(2).fit_transform(np.vstack([Z_tr, Z_te]))
    import umap
    ump = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
    ump = ump.fit_transform(np.vstack([Z_tr, Z_te]))
    p2 = PCA2().fit_transform(np.vstack([Z_tr, Z_te]))

    n_tr = len(tr_idx)
    meta = {
        "pca2": p2, "tsne": tsne, "umap": ump, "n_train": n_tr,
        "is_attack": np.concatenate([np.zeros(n_tr), r["y_test"]]).astype(bool),
        "attack_type": [None] * n_tr + [att[t] for t in r["ids_test"]],
    }
    return meta


def TruncatedSVD_safe(n_components: int):
    from sklearn.decomposition import TruncatedSVD
    return TruncatedSVD(n_components=n_components, random_state=0)


def TSNE_safe(n_components: int):
    from sklearn.manifold import TSNE
    return TSNE(n_components=n_components, perplexity=30, random_state=42, init="pca")


def PCA2():
    from sklearn.decomposition import PCA
    return PCA(n_components=2, random_state=0)


def _plot_projections(proj: dict, color_mode: str, fname: str, out_dir: Path = FIG_DIR):
    panels = [("PCA", "pca2"), ("t-SNE", "tsne"), ("UMAP", "umap")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    n_tr = proj["n_train"]
    for ax, (title, key) in zip(axes, panels):
        Z = proj[key]
        if color_mode == "class":
            ax.scatter(*Z[~proj["is_attack"]].T, s=6, c="#9ec5f5", label="normal (train+test)", lw=0)
            ax.scatter(*Z[proj["is_attack"]].T, s=9, c=PALETTE["attack"], label="attack (test)", lw=0)
            ax.legend(markerscale=2.2, fontsize=8)
        else:
            normal_mask = ~proj["is_attack"]
            ax.scatter(*Z[normal_mask].T, s=5, c="#c9d4e4", label="normal", lw=0)
            for at in ATTACK_TYPES:
                m = [i for i, t in enumerate(proj["attack_type"]) if t == at]
                ax.scatter(*Z[m].T, s=11, color=ATTACK_COLORS[at], label=at, lw=0)
            ax.legend(markerscale=2.2, fontsize=8, loc="best")
        ax.set_title(title, fontsize=11)
        ax.set_xticks([]), ax.set_yticks([])
    kind = "class" if color_mode == "class" else "attack type"
    fig.suptitle(f"AFTER preprocessing — 2D projections (rep A, MaxAbs, 30-dim PCA pre-reduction), colored by {kind}", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / fname, dpi=200, bbox_inches="tight")
    return fig


def fig_nn_distances(seed: int = 0, k: int = 5, out_dir: Path = FIG_DIR):
    from sklearn.neighbors import NearestNeighbors
    r, _ = _frames(seed)
    red = VarianceReducer(target=0.95)
    Xtr = red.fit_transform(r["X_train"])
    Xte = red.transform(r["X_test"])
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Xtr)
    d, _ = nn.kneighbors(Xte)
    d1, dk = d[:, 1], d[:, k]
    is_att = r["y_test"] == 1

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for ax, dd, title in [(axes[0], d1, f"distance to 1st nearest train neighbor"),
                          (axes[1], dk, f"distance to {k}th nearest train neighbor")]:
        bins = np.linspace(0, max(dd.max(), 1e-9), 40)
        ax.hist(dd[~is_att], bins=bins, alpha=0.65, label="test normal", color=PALETTE["normal"])
        ax.hist(dd[is_att], bins=bins, alpha=0.65, label="test attack", color=PALETTE["attack"])
        ax.set_yscale("log")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("distance"), ax.set_ylabel("traces (log)")
        ax.legend(fontsize=9)
    med = {"normal_k1": float(np.median(d1[~is_att])), "attack_k1": float(np.median(d1[is_att])),
           "normal_k5": float(np.median(dk[~is_att])), "attack_k5": float(np.median(dk[is_att]))}
    fig.suptitle("AFTER preprocessing — nearest-neighbor distance distributions (SVD-95% space, rep A)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "after_nn_distances.png", dpi=200, bbox_inches="tight")
    return fig, med


def fig_transition_heatmap(seed: int = 0, top: int = 15, out_dir: Path = FIG_DIR):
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

    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(pd.DataFrame(P, index=[label(t) for t in top_ids], columns=[label(t) for t in top_ids]),
                ax=ax, cmap="viridis", cbar_kws={"label": "P(next | current)"}, square=True)
    ax.set_title(f"AFTER preprocessing — order-1 transition probabilities, top-{top} syscalls "
                 f"(train normal, Phase-8 Markov preview)")
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(out_dir / "after_transition_heatmap.png", dpi=200, bbox_inches="tight")
    return fig, P


# --------------------------------------------------------------------------- #
def run_all_after(seed: int = 0) -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stats: dict = {}

    fig_scaling_effect(seed)
    _, sp = fig_sparsity(seed)
    stats["sparsity"] = sp.to_dict("records")
    print("sparsity:", stats["sparsity"])

    fig, info = fig_pca_variance(seed)
    stats["pca"] = info
    print("pca:", info)

    proj = _projections(seed)
    _plot_projections(proj, "class", "after_projection_class.png")
    _plot_projections(proj, "attacktype", "after_projection_attacktype.png")

    fig, med = fig_nn_distances(seed)
    stats["nn_median"] = med
    print("nn medians:", med)

    fig, _ = fig_transition_heatmap(seed)
    print(f"saved 7 'after_' figures -> {FIG_DIR}")
    return stats
