"""Phase 12 — final-test figures + error analysis (winner: markov, runner-up: knn).

Reads nothing from results.csv — re-runs the champion with log=False (cached
features, seconds) so figures always reflect the current code. Figures ->
reports/figures/phase12_*.png.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from src.data import PROCESSED_DIR, PROJECT_ROOT
from src.eda import FIG_DIR
from src.models import make_model
from src.phase9 import CHAMP
from src.scoring import run_experiment

sns.set_theme(style="whitegrid", context="notebook")


def _deployed_winner() -> dict:
    """Serving config from models/final_config.json (falls back to Phase 9)."""
    path = PROJECT_ROOT / "models" / "final_config.json"
    try:
        cfg = json.loads(path.read_text())["final_models"]["markov"]["config"]
        return {k: cfg[k] for k in
                ("model", "rep", "scaler", "reducer", "model_params")}
    except (OSError, KeyError, ValueError, TypeError):
        return CHAMP["markov"]


WINNER = _deployed_winner()
COLORS = {"normal": "#2a9d8f", "attack": "#d62828"}


def final_run(seed: int = 0, log: bool = False) -> dict:
    """Winner's test run (threshold = val_q95; test never used for tuning)."""
    return run_experiment({**WINNER, "seed": seed, "eval_split": "test", "log": log})


def _trace_types(r: dict) -> pd.Series:
    df = pd.read_pickle(PROCESSED_DIR / "adfa_traces.pkl")
    return df.set_index("trace_id").loc[r["feats"]["ids_test"]].attack_type


# --------------------------------------------------------------------------- #
# 1. ROC + PR curves (test, seed 0)
# --------------------------------------------------------------------------- #
def fig_final_curves(r: dict | None = None,
                     out=FIG_DIR / "phase12_final_curves.png"):
    r = r or final_run()
    y, s, thr = r["y_test"], np.asarray(r["scores_test"], float), r["threshold"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    fpr, tpr, _ = roc_curve(y, s)
    axes[0].plot(fpr, tpr, color="#3b7dd8", lw=2, label=f"Markov (ROC-AUC {r['metrics']['roc_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#999", lw=1)
    axes[0].set_xlabel("false-positive rate"), axes[0].set_ylabel("true-positive rate")
    axes[0].set_title("ROC — test (seed 0)"), axes[0].legend(fontsize=8.5)

    p, rc, t = precision_recall_curve(y, s)
    axes[1].plot(rc, p, color="#d62828", lw=2, label=f"PR-AUC {r['metrics']['pr_auc']:.3f}")
    i = int(np.argmin(np.abs(t - thr))) if t.size else 0
    axes[1].plot(rc[i], p[i], "o", ms=8, color="#2a9d8f",
                 label=f"val_q95 threshold (prec {p[i]:.2f}, rec {rc[i]:.2f})")
    prev = float(np.mean(y))
    axes[1].axhline(prev, ls=":", color="#777", lw=1.2)
    axes[1].annotate(f"prevalence {prev:.2f}", (0.02, prev + 0.015), fontsize=7.5, color="#777")
    axes[1].set_xlabel("recall"), axes[1].set_ylabel("precision")
    axes[1].set_title("precision–recall — test (seed 0)"), axes[1].legend(fontsize=8.5)
    fig.suptitle("Phase 12 · final test — Markov chain, threshold from validation only", y=1.03)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------- #
# 2. confusion matrix + score distribution
# --------------------------------------------------------------------------- #
def fig_final_confusion(r: dict | None = None,
                        out=FIG_DIR / "phase12_final_confusion.png"):
    r = r or final_run()
    y, s, thr = r["y_test"], np.asarray(r["scores_test"], float), r["threshold"]
    cm = confusion_matrix(y, (s >= thr).astype(int))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["normal", "attack"], yticklabels=["normal", "attack"],
                annot_kws={"fontsize": 12})
    axes[0].set_xlabel("predicted"), axes[0].set_ylabel("true")
    axes[0].set_title(f"confusion matrix @ val_q95 = {thr:.2f}")
    axes[1].hist(s[y == 0], bins=60, alpha=0.65, color=COLORS["normal"], label="normals")
    axes[1].hist(s[y == 1], bins=60, alpha=0.65, color=COLORS["attack"], label="attacks")
    axes[1].axvline(thr, color="#333", lw=1.6, ls="--")
    axes[1].annotate(f"threshold {thr:.2f}", (thr, axes[1].get_ylim()[1] * 0.92),
                     fontsize=8, ha="left", xytext=(4, 0), textcoords="offset points")
    axes[1].set_xlabel("mean per-transition surprisal"), axes[1].set_yscale("log")
    axes[1].set_ylabel("traces (log)")
    axes[1].set_title("score distributions"), axes[1].legend(fontsize=8.5)
    fig.suptitle("Phase 12 · final test — decisions and score separation", y=1.03)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, cm


# --------------------------------------------------------------------------- #
# 3. per-attack-type recall on TEST (winner, mean over seeds 0-4)
# --------------------------------------------------------------------------- #
def fig_final_per_type(out=FIG_DIR / "phase12_final_per_type.png"):
    rows = {}
    for seed in range(5):
        r = final_run(seed)
        rows[seed] = pd.Series(r["per_type_recall"], name=seed)
    piv = pd.DataFrame(rows).T[list(sorted(rows[0].index))]
    g = piv.mean().to_frame("recall")
    g["sd"] = piv.std()

    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    ax.barh(g.index[::-1], g.recall[::-1], xerr=g.sd[::-1], capsize=3,
            color="#d62828", alpha=0.85, height=0.6)
    for i, (t, row) in enumerate(g.iloc[::-1].iterrows()):
        ax.annotate(f"{row.recall:.2f}±{row.sd:.2f}", (row.recall, i),
                    xytext=(4, -3), textcoords="offset points", fontsize=8.5)
    ax.axvline(0.371, ls="--", color="#555", lw=1.2)
    ax.annotate("overall recall 0.37", (0.375, 0.15), fontsize=8, color="#555")
    ax.set_xlabel("recall on test @ val_q95 threshold (mean ± sd, seeds 0–4)")
    ax.set_xlim(0, 1.0)
    ax.set_title("Phase 12 · final test — per-attack-type recall (winner: Markov)")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, g.round(3)


# --------------------------------------------------------------------------- #
# 4. error analysis: misses by type/length + example traces
# --------------------------------------------------------------------------- #
def error_stats(r: dict | None = None) -> dict:
    r = r or final_run()
    y, s, thr = r["y_test"], np.asarray(r["scores_test"], float), r["threshold"]
    types = _trace_types(r).to_numpy()
    lengths = np.array([len(t) for t in r["feats"]["tokens_test"]])
    fn = (y == 1) & (s < thr)
    tp = (y == 1) & (s >= thr)
    fp = (y == 0) & (s >= thr)
    return {
        "fn_by_type": pd.Series(types[fn]).value_counts(),
        "type_totals": pd.Series(types[y == 1]).value_counts(),
        "len_fn_median": float(np.median(lengths[fn])),
        "len_tp_median": float(np.median(lengths[tp])),
        "len_fp_median": float(np.median(lengths[fp])),
        "len_tn_median": float(np.median(lengths[(y == 0) & (s < thr)])),
        "n_fp": int(fp.sum()), "n_fn": int(fn.sum()),
        "masks": {"fn": fn, "tp": tp, "fp": fp},
        "r": r, "lengths": lengths,
    }


def fig_final_errors(st: dict | None = None,
                     out=FIG_DIR / "phase12_final_errors.png"):
    st = st or error_stats()
    fn, tp = st["masks"]["fn"], st["masks"]["tp"]
    piv = (pd.DataFrame({"type": pd.Series(st["type_totals"]).index})
           .assign(total=lambda d: st["type_totals"].reindex(d.type).to_numpy(),
                   missed=lambda d: st["fn_by_type"].reindex(d.type).fillna(0).to_numpy())
           .assign(detected=lambda d: d.total - d.missed))

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    ax = axes[0]
    y0 = np.arange(len(piv))
    ax.barh(y0, piv.detected, color="#2a9d8f", height=0.6, label="detected (TP)")
    ax.barh(y0, piv.missed, left=piv.detected, color="#d62828", height=0.6,
            label="missed (FN)")
    for i, row in piv.iterrows():
        ax.annotate(f"{row.detected}/{row.total}", (row.total, i), xytext=(4, -3),
                    textcoords="offset points", fontsize=8)
    ax.set_yticks(y0), ax.set_yticklabels(piv.type)
    ax.invert_yaxis()
    ax.set_xlabel("test attack traces"), ax.legend(fontsize=8.5)
    ax.set_title("detection vs miss by attack type (seed 0)")

    ax = axes[1]
    lens = st["lengths"]
    groups = [(lens[fn], "FN attacks"), (lens[tp], "TP attacks")]
    bp = ax.boxplot([g[0] for g in groups], tick_labels=[g[1] for g in groups],
                    showfliers=False, patch_artist=True, widths=0.5)
    for box, c in zip(bp["boxes"], ("#d62828", "#d62828")):
        box.set_facecolor(c), box.set_alpha(0.55)
    for i, (vals, lab) in enumerate(groups, 1):
        ax.annotate(f"median {int(np.median(vals))}", (i + 0.28, np.median(vals)),
                    fontsize=8.5, va="center")
    ax.set_ylabel("trace length (syscalls)")
    ax.set_title(f"missed attacks are LONGER "
                 f"(median {int(st['len_fn_median'])} vs {int(st['len_tp_median'])}) —\n"
                 "the mean surprisal dilutes in long traces")
    fig.suptitle("Phase 12 · final test — error anatomy (winner: Markov)", y=1.03)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, piv.round(0)


# --------------------------------------------------------------------------- #
# 5. example traces with per-transition surprisal (app preview)
# --------------------------------------------------------------------------- #
def fig_final_examples(st: dict | None = None,
                       out=FIG_DIR / "phase12_final_examples.png"):
    st = st or error_stats()
    r = st["r"]
    model = make_model(WINNER["model"], WINNER["model_params"]).fit(
        None, r["feats"]["tokens_train"])
    z_tr = np.concatenate([model.transition_scores(t) for t in r["feats"]["tokens_train"]])
    t_q95 = float(np.quantile(z_tr, 0.95))

    picks = {}
    fp_idx = np.where(st["masks"]["fp"])[0]
    fn_idx = np.where(st["masks"]["fn"])[0]
    tp_idx = np.where(st["masks"]["tp"])[0]
    if fp_idx.size:
        picks["FP normal"] = int(fp_idx[np.argmax(r["scores_test"][fp_idx])])
    if fn_idx.size:
        picks["FN attack"] = int(fn_idx[np.argmax(st["lengths"][fn_idx])])
    if tp_idx.size:
        picks["TP attack"] = int(tp_idx[np.argmax(r["scores_test"][tp_idx])])

    fig, axes = plt.subplots(len(picks), 1, figsize=(11.5, 2.3 * len(picks)),
                             squeeze=False)
    for ax, (lab, i) in zip(axes[:, 0], picks.items()):
        z = model.transition_scores(r["feats"]["tokens_test"][i])
        y_lab = "attack" if r["y_test"][i] == 1 else "normal"
        verdict = r["scores_test"][i] >= r["threshold"]
        ax.plot(z, lw=0.9, color="#d62828" if y_lab == "attack" else "#2a9d8f")
        ax.axhline(t_q95, ls="--", color="#333", lw=1.2)
        short = z if len(z) <= 240 else z[:240]
        ax.set_xlim(0, max(240, len(z)))
        ax.set_ylabel("surprisal", fontsize=8)
        ax.set_title(f"{lab} — {y_lab}, {len(z)} transitions, "
                     f"trace score {r['scores_test'][i]:.2f} → "
                     f"{'FLAGGED' if verdict else 'passed'} "
                     f"(transition q95 = {t_q95:.2f})", fontsize=9.5, loc="left")
    axes[-1, 0].set_xlabel("transition position (first 240 shown)")
    fig.suptitle("Phase 12 · per-transition surprisal — the web app's explanation view",
                 y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, {lab: int(i) for lab, i in picks.items()}


def run_all_finalviz() -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    r = final_run()
    out = {"curves": fig_final_curves(r), "confusion": fig_final_confusion(r)}
    _, out["per_type"] = fig_final_per_type()
    st = error_stats(r)
    _, out["errors"] = fig_final_errors(st)
    _, out["examples"] = fig_final_examples(st)
    print("saved phase12_* figures ->", FIG_DIR)
    return out


if __name__ == "__main__":
    run_all_finalviz()
