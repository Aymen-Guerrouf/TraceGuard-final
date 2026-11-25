"""Plot and summarize Phase 7 validation results for the one-class notebook."""

import csv
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
from threadpoolctl import threadpool_limits

from src.config import FIGURES, SEEDS
from src.experiment import run_experiment
from src.report_e1 import seed_rows
from src.run_ablations import E2_MODELS, E3_MODELS, E3_REPS
from src.run_e1 import ValidationFeatures, per_type_path


def save_figure(fig, name):
    path = FIGURES / f"oneclass_{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path.relative_to(FIGURES.parents[1])} (200 dpi)")
    return path


def plot_ablations(rows, e2_sources, e3):
    def draw(ax, groups, labels, *, highlight_unscaled=False):
        samples = [seed_rows(rows, cfg, "novel") for cfg in groups]
        ap = [[row["pr_auc"] for row in sample] for sample in samples]
        colors = ["#a7662c" if highlight_unscaled and cfg["rep_opts"]["scaler"] == "none"
                  else "#26738b" for cfg in groups]
        ax.bar(range(len(groups)), [mean(a) for a in ap], yerr=[stdev(a) for a in ap],
               color=colors, capsize=3)
        prevalence = mean(row["prevalence"] for row in samples[0])
        ax.axhline(prevalence, linestyle="--", color="0.3", label=f"Prevalence ({prevalence:.3f})")
        ax.set_xticks(range(len(groups)), labels)
        ax.set_ylim(0, 1)

    def panels(experiment, models, reps, groups):
        e2 = experiment == "E2"
        fig, axes = plt.subplots(len(reps), len(models), sharey=True, squeeze=False,
                                 figsize=(14, 3.6 * len(reps)), layout="constrained")
        for rep, row in zip(reps, axes):
            for model, ax in zip(models, row):
                configs = [cfg for cfg in groups if cfg["model"] == model
                           and (e2 or cfg["representation"] == rep)]
                labels = [cfg["representation"] if e2 else
                          f"{cfg['rep_opts']['scaler']}\n{cfg['rep_opts']['reduction']}" for cfg in configs]
                draw(ax, configs, labels, highlight_unscaled=not e2 and rep == "A")
                ax.set_title(model if e2 else f"{model} · {rep}")
            row[0].set_ylabel("PR-AUC (average precision)")
        axes[0, 0].legend(loc="upper left", fontsize="small")
        title = "Representations (reused E1 runs)" if e2 else "Scaling and reduction (brown: expected-degenerate)"
        fig.suptitle(f"{experiment}: {title}\nNovel validation · mean ± sample SD over {len(SEEDS)} seeds")
        return save_figure(fig, f"{experiment.lower()}_pr_auc")

    return (panels("E2", E2_MODELS, [None], e2_sources),
            panels("E3", E3_MODELS, E3_REPS, e3))


def top_models(selected, n=3):
    distinct = {}
    for config in selected:
        distinct.setdefault(config["model"], config)
    return list(distinct.values())[:n]


def plot_curves(rows, selected):
    """Refit each selected model per seed; show observed seed curves, not pooled traces."""
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    features = ValidationFeatures()
    metrics = ("roc_auc", "pr_auc", "recall_at_1fpr", "recall_at_5fpr", "prevalence")
    with TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        temp = Path(tmp)
        for i, config in enumerate(top_models(selected)):
            sample = seed_rows(rows, config, "novel")
            color = f"C{i}"
            model_label = f"{config['model']}/{config['representation']}"
            print(f"Novel validation refit: {model_label}", flush=True)
            for seed, expected in zip(SEEDS, sample):
                def capture(y, scores, views):
                    mask = views["novel"]
                    y, scores = y[mask], scores[mask]
                    fpr, tpr, _ = roc_curve(y, scores)
                    precision, recall, _ = precision_recall_curve(y, scores)
                    roc.plot(fpr, tpr, color=color, alpha=0.35)
                    pr.plot(recall, precision, color=color, alpha=0.35)

                refit = dict(config, exp_id="E1_CURVES", seed=seed)
                result = run_experiment(refit, final=False, feature_builder=features,
                                        results_path=temp / "results.csv",
                                        per_type_path=per_type_path(refit, temp / "results.csv"),
                                        on_validation=capture)
                actual = next(row for row in result if row["view"] == "novel"
                              and row["eval_set"] == "val" and row["threshold_strategy"] == "pct99")
                if not all(np.isclose(actual[m], expected[m], rtol=0, atol=1e-9) for m in metrics):
                    raise ValueError(f"refit validation metrics do not match E1: {model_label}, seed {seed}")
            for ax, metric in ((roc, "roc_auc"), (pr, "pr_auc")):
                values = [row[metric] for row in sample]
                ax.plot([], [], color=color, label=f"{model_label}: {mean(values):.3f} ± {stdev(values):.3f}")
            print("  " + "; ".join(f"{m}={mean(v):.4f} ± {stdev(v):.4f}" for m in metrics
                                    for v in [[row[m] for row in sample]]), flush=True)
    prevalence = mean(row["prevalence"] for row in sample)
    roc.plot([0, 1], [0, 1], "--", color="0.5")
    pr.axhline(prevalence, linestyle="--", color="0.5", label=f"Mean prevalence: {prevalence:.3f}")
    roc.set(xlabel="False positive rate", ylabel="Recall", title="ROC · ROC-AUC in legend")
    pr.set(xlabel="Recall", ylabel="Precision", title="Precision–recall · average precision in legend")
    for ax in (roc, pr):
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="best", fontsize="small")
    fig.suptitle("Novel validation · one curve per seed · selected-best E1 models")
    return save_figure(fig, "roc_pr")


def pct99_attack_recall(config):
    records = []
    for seed in SEEDS:
        path = per_type_path(dict(config, seed=seed))
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if (row["exp_id"] == "E1" and row["eval_set"] == "val"
                        and row["view"] == "novel" and row["threshold_strategy"] == "pct99"
                        and row["seed"] == str(seed) and row["dataset"] == config["dataset"]
                        and row["model"] == config["model"]
                        and row["representation"] == config["representation"]):
                    records.append((seed, row["attack_type"], int(row["n"]), float(row["recall"])))
    frame = pd.DataFrame(records, columns=["seed", "attack_type", "support", "recall"])
    if frame.empty or frame.duplicated(["seed", "attack_type"]).any():
        raise ValueError("missing or duplicate pct99 per-type rows for the E1 winner")
    groups = frame.groupby("attack_type", sort=True)
    if not groups.seed.agg(set).map(lambda seeds: seeds == set(SEEDS)).all():
        raise ValueError("each attack type must have a pct99 row for every seed")
    summary = groups.agg(mean_recall=("recall", "mean"), std_recall=("recall", "std"),
                         min_support=("support", "min"), max_support=("support", "max"))
    print(f"Novel validation pct99, {config['model']}/{config['representation']} (E1 per-type CSVs)")
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"))
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.bar(summary.index, summary.mean_recall, yerr=summary.std_recall, capsize=3, color="#26738b")
    ax.tick_params(axis="x", labelrotation=25)
    ax.set(ylabel="Recall (mean ± sample SD)", ylim=(0, 1),
           title=f"Novel validation pct99 · {config['model']}/{config['representation']}")
    return save_figure(fig, "pct99_attack_recall")
