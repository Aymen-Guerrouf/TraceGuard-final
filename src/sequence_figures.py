"""Phase 8 figures from logged validation runs and two illustrative traces."""

from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from src.config import FIGURES, ROOT, SEEDS
from src.experiment import run_experiment
from src.run_e4 import ALPHAS, BACKOFF, ORDERS, metric_sample, sequence_config
from src.run_e5 import e5_configs
from src.scoring import MODEL_REGISTRY
from src.seq_features import build_sequence_features


def _save(fig, name):
    path = FIGURES / f"sequence_{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path.relative_to(ROOT)} (200 dpi)")
    return path


def plot_e4(rows):
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for i, alpha in enumerate(ALPHAS):
        for j, backoff in enumerate(BACKOFF):
            samples = [metric_sample(rows, sequence_config(
                "E4", SEEDS[0], order=order, alpha=alpha, backoff=backoff == "on", aggregation="mean"
            ), "novel", "pr_auc") for order in ORDERS]
            x = np.asarray(ORDERS) + (i * len(BACKOFF) + j - 2.5) * 0.055
            ax.errorbar(x, [mean(v) for v in samples], yerr=[stdev(v) for v in samples],
                        color=f"C{i}", fmt="o-" if j == 0 else "s--", capsize=3,
                        label=f"α={alpha:g}; backoff {backoff}")
    ax.set(xticks=ORDERS, xlabel="Markov order (points offset for readability)", ylabel="PR-AUC",
           title=f"E4 · Novel validation · mean ± sample SD over {len(SEEDS)} seeds")
    ax.legend(ncols=2, fontsize="small")
    return _save(fig, "e4_order")


def plot_e5(rows, winner):
    entries = list(e5_configs(winner, SEEDS[:1]))
    samples = [metric_sample(rows, config, "novel", "pr_auc") for _, config in entries]
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    ax.bar([label for label, _ in entries], [mean(v) for v in samples],
           yerr=[stdev(v) for v in samples], capsize=4, color="C0")
    ax.set(ylabel="PR-AUC", ylim=(0, 1),
           title=f"E5 · Novel validation · mean ± sample SD over {len(SEEDS)} seeds")
    return _save(fig, "e5_aggregation")


def plot_trace_examples(config):
    seed = SEEDS[0]
    features = build_sequence_features("C", seed)
    factory = MODEL_REGISTRY["markov"]
    fitted = []

    def capture(*args, **kwargs):
        scorer = factory(*args, **kwargs)
        fitted.append(scorer)
        return scorer

    def builder(rep, build_seed):
        if (rep, build_seed) != ("C", seed):
            raise ValueError("unexpected representation or seed for the trace examples")
        return features

    with TemporaryDirectory() as tmp, patch.dict(MODEL_REGISTRY, {"markov": capture}):
        path = Path(tmp)
        rows = run_experiment(dict(config, exp_id="E5_TRACE_FIGURE", seed=seed),
                              final=False, feature_builder=builder, results_path=path / "results.csv",
                              per_type_path=path / "results_per_type.csv")
    if len(fitted) != 1 or len(rows) != 6 or any(row["eval_set"] != "val" for row in rows):
        raise RuntimeError("expected a single validation-only refit")

    scorer = fitted[0]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), sharey=True, layout="constrained")
    print(f"Seed {seed} examples: first scoreable, unambiguous novel validation trace per class (not ranked by score).")
    for label, ax in enumerate(axes):
        index = next(i for i, trace in enumerate(features["X_val"])
                     if features["y_val"][i] == label and not features["seen_in_train_val"][i]
                     and not features["ambiguous_val"][i] and len(trace) > scorer.order)
        trace = features["X_val"][index]
        scores = scorer.transition_scores(trace)
        peak = int(scores.argmax())
        positions = np.arange(scorer.order, len(trace))
        kind = "Normal" if label == 0 else "Attack"
        ax.plot(positions, scores, color=f"C{label}", linewidth=0.9)
        ax.scatter(positions[peak], scores[peak], color=f"C{label}", marker="x", zorder=3,
                   label="Highest surprisal in this trace")
        ax.set(title=f"{kind} · validation row {index}", ylabel="−log P(next | context)",
               xlabel="Target token index (zero-based)")
        ax.legend(loc="upper right", fontsize="small")
        print(f"{kind}: validation row={index}; tokens={len(trace)}; transitions={len(scores)}; "
              f"mean surprisal={scores.mean():.4f}; maximum={scores[peak]:.4f} at token {positions[peak]}")
    fig.suptitle("Winning Markov configuration · higher peaks mean less probable transitions")
    return _save(fig, "transition_examples")
