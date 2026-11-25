"""Render Phase 9 figures from logged validation results only."""

import csv
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np

from src.config import FIGURES, RESULTS_CSV, ROOT, SEEDS, THRESHOLD_STRATEGIES
from src.report_e1 import seed_rows
from src.run_e1 import run_key
from src.run_e7 import e7_config
from src.size_ablation import TRAIN_FRACTIONS


def _save(fig, name):
    path = FIGURES / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path.relative_to(ROOT)} (200 dpi)")
    return path


def plot_thresholds(rows, configs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, layout="constrained")
    for ax, view in zip(axes, ("novel", "full")):
        for config in configs:
            label = f"{config['model']} / {config['representation']}"
            for i, strategy in enumerate(THRESHOLD_STRATEGIES):
                sample = [rows[run_key(dict(config, exp_id="E6", seed=seed)), view, strategy]
                          for seed in SEEDS]
                fpr, recall = ([float(row[key]) for row in sample] for key in ("fpr", "recall"))
                ax.errorbar(mean(fpr), mean(recall), xerr=stdev(fpr), yerr=stdev(recall),
                            fmt=("o", "s", "^")[i], color=f"C{configs.index(config)}", capsize=3,
                            label=label if i == 0 else None)
        ax.set(xlabel="Realized false-positive rate", title=f"{view.title()} validation")
    axes[0].set_ylabel("Recall")
    axes[0].legend(loc="best", fontsize="small")
    fig.suptitle("E6 · Recall vs. false alarms (mean ± sample SD)\n"
                 "Circle: pct95 · Square: pct99 · Triangle: F1-optimal")
    return _save(fig, "threshold_tradeoffs")


def plot_training_size(rows, configs):
    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    for config in configs:
        samples = [seed_rows(rows, e7_config(config, fraction), "novel") for fraction in TRAIN_FRACTIONS]
        ap = [[row["pr_auc"] for row in group] for group in samples]
        ax.errorbar(TRAIN_FRACTIONS, [mean(group) for group in ap], yerr=[stdev(group) for group in ap],
                    fmt="o-", capsize=4, label=f"{config['model']} / {config['representation']}")
    ax.set(xticks=TRAIN_FRACTIONS, xticklabels=[f"{f:.0%}" for f in TRAIN_FRACTIONS],
           xlabel="Fraction of training rows supplied to the scorer", ylabel="PR-AUC",
           title="E7 · Novel validation · mean ± sample SD over seeds")
    ax.legend()
    return _save(fig, "size_learning_curve")


def calibration_fpr(models):
    """Average the realized novel-calibration FPR across seeds and attack folds."""
    scores = {model: [] for model in models}
    with RESULTS_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row["exp_id"], row["eval_set"], row["view"], row["threshold_strategy"]) == (
                    "E8", "val", "novel", "f1best") and row["model"] in scores:
                scores[row["model"]].append(float(row["fpr"]))
    return {model: mean(values) for model, values in scores.items()}


def plot_unseen_attack(attacks, cells, fpr):
    models = list(fpr)
    values = np.array([[mean(cells[model, attack].values()) for attack in attacks] for model in models])
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    image = ax.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(attacks)), attacks, rotation=25, ha="right")
    ax.set_yticks(range(len(models)), [f"{model} (FPR {fpr[model]:.1%})" for model in models])
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if value > 0.65 else "black")
    fig.colorbar(image, ax=ax, label="Mean held-out recall")
    ax.set(title="E8 · Held-out attack type within novel validation\n"
                 "Row labels show mean calibration FPR; operating points differ")
    return _save(fig, "unseen_attack_recall")
