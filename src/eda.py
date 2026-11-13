"""Exploratory data analysis — BEFORE preprocessing (Phase 2).

Every figure function saves a 200-dpi PNG into reports/figures/ with the
`before_` prefix and returns the matplotlib figure. All functions take the
standard traces DataFrame (columns: trace_id, tokens, length, label,
attack_type, source_folder) from src.data.load_adfa / adfa_traces.pkl.

Usage (notebook or script):
    from src.data import load_adfa
    from src.eda import run_all
    df = load_adfa()            # or pd.read_pickle("data/processed/adfa_traces.pkl")
    stats = run_all(df)         # prints key numbers, writes all before_*.png
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LogNorm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
# ADFA-LD syscall ids follow the 32-bit i386 table (verified: all 175 ids present;
# top ids read/open/close/poll/mmap2/stat64/fstat64/futex; max id 340 =
# open_by_handle_at, kernel 2.6.39). Do NOT use the asm-generic header shipped
# with some mirrors - it mislabels everything.
SYSCALL_TABLE = PROJECT_ROOT / "data" / "raw" / "syscall_32.tbl"

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {"normal": "#3b7dd8", "attack": "#d62728"}

ATTACK_TYPES = ["Adduser", "Hydra_FTP", "Hydra_SSH", "Java_Meterpreter", "Meterpreter", "Web_Shell"]

_DEFINE_RE = re.compile(r"^#define\s+__NR_([a-zA-Z0-9_]+)\s+(\d+)\s*$")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def load_syscall_names(path: str | Path = SYSCALL_TABLE) -> dict[int, str]:
    """Parse the i386 syscall table (syscall_32.tbl) -> {num: name}."""
    names: dict[int, str] = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0].isdigit():
            names[int(parts[0])] = parts[2]
    return names


def syscall_label(name_map: dict[int, str], sid: int) -> str:
    return name_map.get(sid, f"syscall_{sid}")


def rel_freq_matrix(df: pd.DataFrame, vocab: list[int]) -> dict[str, np.ndarray]:
    """Mean relative frequency of each syscall in vocab, per class ('normal' + attack types)."""
    groups: dict[str, pd.DataFrame] = {"normal": df[df.label == 0]}
    for at in ATTACK_TYPES:
        sub = df[(df.label == 1) & (df.attack_type == at)]
        if len(sub):
            groups[at] = sub
    out = {}
    for name, sub in groups.items():
        acc = np.zeros(len(vocab))
        for tokens in sub.tokens:
            counts = Counter(tokens)
            n = len(tokens)
            if n:
                acc += np.array([counts.get(s, 0) / n for s in vocab])
        out[name] = acc / len(sub)
    return out


def summary_stats(df: pd.DataFrame) -> dict:
    """Key numbers used in the written observations."""
    normal, attack = df[df.label == 0], df[df.label == 1]
    vocab_normal = set().union(*normal.tokens)
    vocab_attack = set().union(*attack.tokens)
    unseen = sorted(vocab_attack - vocab_normal)

    per_type_unseen: dict[str, int] = {}
    for at in ATTACK_TYPES:
        sub = attack[attack.attack_type == at]
        if len(sub):
            per_type_unseen[at] = len(set().union(*sub.tokens) - vocab_normal)

    dup = df.assign(key=df.tokens.apply(tuple))
    dup_groups = dup.groupby("label").key.apply(lambda s: int(s.duplicated().sum()))

    return {
        "n_normal": int(len(normal)),
        "n_attack": int(len(attack)),
        "vocab_normal": len(vocab_normal),
        "vocab_all": len(vocab_normal | vocab_attack),
        "n_unseen_in_normal": len(unseen),
        "unseen_ids": unseen,
        "unseen_per_attack_type": per_type_unseen,
        "length_median_normal": float(normal.length.median()),
        "length_mean_normal": float(normal.length.mean()),
        "length_median_attack": float(attack.length.median()),
        "length_mean_attack": float(attack.length.mean()),
        "length_p95_normal": float(normal.length.quantile(0.95)),
        "length_max": int(df.length.max()),
        "length_min": int(df.length.min()),
        "duplicates_by_label": dup_groups.to_dict(),  # repeat copies beyond first
        "top_syscall_normal": int(normal.explode("tokens").value_counts(subset="tokens").index[0]),
    }


# --------------------------------------------------------------------------- #
# figures (each saves reports/figures/before_<name>.png, dpi=200)
# --------------------------------------------------------------------------- #
def fig_class_balance(df: pd.DataFrame, out_dir: Path = FIG_DIR):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    n_norm, n_att = int((df.label == 0).sum()), int((df.label == 1).sum())
    axes[0].bar(["normal", "attack"], [n_norm, n_att], color=[PALETTE["normal"], PALETTE["attack"]])
    axes[0].bar_label(axes[0].containers[0], fontsize=11)
    axes[0].set_title("Class balance (all traces)")
    axes[0].set_ylabel("traces")

    att = df[df.label == 1].attack_type.value_counts().reindex(ATTACK_TYPES)
    axes[1].bar(att.index, att.values, color=PALETTE["attack"])
    axes[1].bar_label(axes[1].containers[0], fontsize=10)
    axes[1].set_title("Attack traces per attack type")
    axes[1].tick_params(axis="x", rotation=30)
    fig.suptitle("BEFORE preprocessing — class balance", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "before_class_balance.png", dpi=200, bbox_inches="tight")
    return fig


def fig_length_dist(df: pd.DataFrame, out_dir: Path = FIG_DIR):
    normal = df[df.label == 0].length
    attack = df[df.label == 1].length
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    bins = np.logspace(np.log10(max(1, df.length.min())), np.log10(df.length.max()), 45)
    axes[0].hist(normal, bins=bins, alpha=0.65, label="normal", color=PALETTE["normal"])
    axes[0].hist(attack, bins=bins, alpha=0.65, label="attack", color=PALETTE["attack"])
    axes[0].set_xscale("log")
    axes[0].set_xlabel("trace length (syscalls, log scale)")
    axes[0].set_ylabel("traces")
    axes[0].set_title("Trace length histogram")
    axes[0].legend()

    axes[1].boxplot(
        [normal, attack],
        tick_labels=["normal", "attack"],
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#cfe0f5"},
    )
    axes[1].set_yscale("log")
    axes[1].set_ylabel("trace length (log scale)")
    axes[1].set_title("Trace length box plot (outliers hidden)")
    fig.suptitle("BEFORE preprocessing — trace length, normal vs. attack", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "before_length_dist.png", dpi=200, bbox_inches="tight")
    return fig


def fig_top_syscalls(df: pd.DataFrame, k: int = 20, out_dir: Path = FIG_DIR, name_map: dict | None = None):
    name_map = name_map or load_syscall_names()
    counts = Counter(tok for tokens in df.tokens for tok in tokens)
    top = counts.most_common(k)
    labels = [syscall_label(name_map, sid) for sid, _ in top]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.bar(range(k), [c for _, c in top], color="#3b7dd8")
    ax.set_xticks(range(k))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("total occurrences")
    ax.set_title(f"BEFORE preprocessing — top-{k} syscalls (all traces)")
    fig.tight_layout()
    fig.savefig(out_dir / "before_top_syscalls.png", dpi=200, bbox_inches="tight")
    return fig


def fig_zipf(df: pd.DataFrame, out_dir: Path = FIG_DIR, name_map: dict | None = None):
    name_map = name_map or load_syscall_names()
    counts = Counter(tok for tokens in df.tokens for tok in tokens)
    ranked = counts.most_common()
    ranks = np.arange(1, len(ranked) + 1)
    freqs = np.array([c for _, c in ranked], dtype=float)
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.plot(ranks, freqs, lw=1.5, color="#3b7dd8")
    top1 = syscall_label(name_map, ranked[0][0])
    ax.annotate(f"rank 1 = {top1}", (1, freqs[0]), xytext=(15, -15), textcoords="offset points", fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("rank (log)")
    ax.set_ylabel("occurrences (log)")
    ax.set_title("BEFORE preprocessing — rank–frequency (Zipf-like) plot")
    fig.tight_layout()
    fig.savefig(out_dir / "before_zipf.png", dpi=200, bbox_inches="tight")
    return fig


def fig_freq_heatmap(df: pd.DataFrame, top: int = 30, out_dir: Path = FIG_DIR, name_map: dict | None = None):
    name_map = name_map or load_syscall_names()
    normal = df[df.label == 0]
    counts = Counter(tok for tokens in normal.tokens for tok in tokens)
    vocab = [sid for sid, _ in counts.most_common(top)]
    mat = rel_freq_matrix(df, vocab)
    data = pd.DataFrame(mat).T  # rows = classes (normal + attack types), cols = vocab
    data = data.loc[["normal"] + [a for a in ATTACK_TYPES if a in data.index]]
    data.columns = [syscall_label(name_map, s) for s in vocab]

    fig, ax = plt.subplots(figsize=(14, 4.8))
    sns.heatmap(
        data,
        ax=ax,
        cmap="mako",
        norm=LogNorm(vmin=max(data.values[data.values > 0].min(), 1e-6), vmax=data.values.max()),
        cbar_kws={"label": "mean relative frequency (log scale)"},
    )
    ax.set_xlabel("syscall (top-30 by normal-trace frequency)")
    ax.set_ylabel("class")
    ax.set_title("BEFORE preprocessing — mean relative syscall frequency: normal vs. attack types")
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(out_dir / "before_freq_heatmap.png", dpi=200, bbox_inches="tight")
    return fig


def fig_unseen_syscalls(df: pd.DataFrame, out_dir: Path = FIG_DIR):
    stats = summary_stats(df)
    per_type = stats["unseen_per_attack_type"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    keys = [a for a in ATTACK_TYPES if a in per_type]
    ax.bar(keys, [per_type[a] for a in keys], color=PALETTE["attack"])
    ax.bar_label(ax.containers[0], fontsize=10)
    ax.set_ylabel("# syscalls unseen in normal data")
    ax.set_title(f"BEFORE preprocessing — syscalls appearing ONLY in attacks "
                 f"(total {stats['n_unseen_in_normal']} distinct)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out_dir / "before_unseen_syscalls.png", dpi=200, bbox_inches="tight")
    return fig


def fig_duplicates(df: pd.DataFrame, out_dir: Path = FIG_DIR):
    dup = df.assign(key=df.tokens.apply(tuple)).groupby("label").agg(
        total=("key", "size"), unique=("key", "nunique")
    )
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = ["normal", "attack"]
    total = [dup.loc[0, "total"], dup.loc[1, "total"]]
    unique = [dup.loc[0, "unique"], dup.loc[1, "unique"]]
    ax.bar(x, total, color="#b8c9e0", label="total traces")
    ax.bar(x, unique, color="#3b7dd8", label="unique traces")
    for i, (t, u) in enumerate(zip(total, unique)):
        ax.text(i, t * 1.02, f"{t} total / {u} unique", ha="center", fontsize=10)
    ax.set_ylabel("traces")
    ax.set_title("BEFORE preprocessing — exact duplicate traces per class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "before_duplicates.png", dpi=200, bbox_inches="tight")
    return fig


def fig_example_traces(df: pd.DataFrame, out_dir: Path = FIG_DIR, seed: int = 0):
    rng = np.random.RandomState(seed)
    normal_pool = df[(df.label == 0) & (df.source_folder == "Validation_Data_Master")]
    attack_pool = df[(df.label == 1) & (df.attack_type == "Web_Shell")]
    n_trace = normal_pool.sort_values("length").iloc[len(normal_pool) // 2].tokens
    a_trace = attack_pool.sort_values("length").iloc[len(attack_pool) // 2].tokens

    fig, axes = plt.subplots(2, 1, figsize=(12, 5.6), sharex=False)
    axes[0].plot(range(len(n_trace)), n_trace, lw=0.7, color=PALETTE["normal"])
    axes[0].set_title(f"Example NORMAL trace (length {len(n_trace)})")
    axes[0].set_ylabel("syscall id")
    axes[1].plot(range(len(a_trace)), a_trace, lw=0.7, color=PALETTE["attack"])
    axes[1].set_title(f"Example ATTACK trace — Web_Shell (length {len(a_trace)})")
    axes[1].set_ylabel("syscall id")
    axes[1].set_xlabel("position in trace")
    fig.suptitle("BEFORE preprocessing — example traces: syscall id over position", y=1.0)
    fig.tight_layout()
    fig.savefig(out_dir / "before_example_traces.png", dpi=200, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------- #
def run_all(df: pd.DataFrame, out_dir: Path = FIG_DIR) -> dict:
    """Generate every 'before' figure and return the summary stats dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    name_map = load_syscall_names()

    fig_class_balance(df, out_dir)
    fig_length_dist(df, out_dir)
    fig_top_syscalls(df, out_dir=out_dir, name_map=name_map)
    fig_zipf(df, out_dir, name_map)
    fig_freq_heatmap(df, out_dir=out_dir, name_map=name_map)
    fig_unseen_syscalls(df, out_dir)
    fig_duplicates(df, out_dir)
    fig_example_traces(df, out_dir)

    stats = summary_stats(df)
    print(f"saved 8 'before_' figures -> {out_dir}")
    return stats
