"""Run the E5 aggregation sweep for the best five-seed E4 configuration."""

import argparse
from itertools import product
from math import isclose
from statistics import mean

from src.config import RESULTS_CSV, SEEDS
from src.models import benchmark_lines
from src.report_e1 import checked_rows
from src.run_e1 import pending_configs
from src.run_e4 import e4_configs, execute_sweep, mean_sd, metric_sample, sequence_config


PROBABILITY_THRESHOLD = 0.01
AGGREGATIONS = (
    ("mean", {"aggregation": "mean"}),
    ("max", {"aggregation": "max"}),
    ("top-5 mean", {"aggregation": "top_k_mean", "top_k": 5}),
    ("top-10 mean", {"aggregation": "top_k_mean", "top_k": 10}),
    ("fraction below 0.01", {"aggregation": "fraction_below", "probability_threshold": PROBABILITY_THRESHOLD}),
)
METRICS = (("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"),
           ("recall_at_1fpr", "Recall@1% FPR"), ("recall_at_5fpr", "Recall@5% FPR"))


def selection_key(rows, config):
    return tuple(mean(metric_sample(rows, config, "novel", metric))
                 for metric in ("pr_auc", "recall_at_5fpr"))


def select_e4(rows):
    return max(e4_configs(seeds=SEEDS[:1]), key=lambda cfg: selection_key(rows, cfg))


def e5_configs(e4_winner, seeds=SEEDS):
    for seed, (label, options) in product(seeds, AGGREGATIONS):
        params = {**e4_winner["model_params"], **options}
        yield label, sequence_config("E5", seed, **params)


def select_e5(rows, e4_winner):
    return max(e5_configs(e4_winner, SEEDS[:1]), key=lambda item: selection_key(rows, item[1]))


def render_e5(rows, e4_winner):
    entries = list(e5_configs(e4_winner, SEEDS[:1]))
    columns = " | ".join(label for _, label in METRICS)
    ap, recall = selection_key(rows, e4_winner)
    lines = [
        "# Phase 8 — E5 aggregation sweep",
        "",
        f"E4 winner: {e4_winner['model_params']}. Highest mean novel-validation PR-AUC "
        f"({ap:.4f}); mean recall@5% FPR ({recall:.4f}) was the tiebreaker criterion, both over seeds {SEEDS}. "
        "Exact ties on both metrics retain grid order.",
        f"Fraction rule: P(next | context) < {PROBABILITY_THRESHOLD:g}. A fixed 1% per-transition "
        "cutoff counts low-probability transitions without tuning another hyperparameter on validation. "
        "It is not a trace-level FPR target. Top-k uses all available transitions if fewer than k.",
        "Validation only; mean ± sample SD over seeds; pct99 rows used once per view. "
        "E4/E5 selection uses these same validation splits, so selected-best results are optimistic.",
        "", "Published novel-validation benchmarks (mean ± sample SD):", *benchmark_lines(),
    ]
    baselines = (
        ("E0 unseen_ngram_ratio/B2", dict(exp_id="E0", dataset="adfa", model="unseen_ngram_ratio",
                                         representation="B2", rep_opts={"top_k": 1000, "add_unseen_ratio": True},
                                         model_params={})),
        ("E1 pca_recon/B2", dict(exp_id="E1", dataset="adfa", model="pca_recon", representation="B2",
                                 rep_opts={"top_k": 1000, "scaler": "maxabs", "reduction": "none"},
                                 model_params={"variance": 0.99})),
    )
    for view in ("novel", "full"):
        lines.extend(["", f"## {view.title()} validation", "",
                      f"| Aggregation or benchmark | {columns} |", "|:---|---:|---:|---:|---:|"])
        for label, config in (*entries, *baselines):
            scores = [mean_sd(metric_sample(rows, config, view, metric)) for metric, _ in METRICS]
            lines.append(f"| {label} | " + " | ".join(scores) + " |")
    label, winner = select_e5(rows, e4_winner)
    ap, recall = selection_key(rows, winner)
    auc = mean(metric_sample(rows, winner, "novel", "roc_auc"))
    lines.extend(["", f"E5 winner: {label} (mean novel PR-AUC {ap:.4f}; mean recall@5% FPR {recall:.4f}).",
                  "Novel-validation comparisons of means (not significance tests):"])
    for name, config in baselines:
        base_ap = mean(metric_sample(rows, config, "novel", "pr_auc"))
        base_auc = mean(metric_sample(rows, config, "novel", "roc_auc"))
        def relation(a, b):
            return "beats" if a > b else "ties" if a == b else "trails"

        lines.append(f"- {name}: {relation(ap, base_ap)} on PR-AUC ({ap:.4f} vs {base_ap:.4f}); "
                     f"{relation(auc, base_auc)} on ROC-AUC ({auc:.4f} vs {base_auc:.4f}).")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true", help="render the completed sweep without fitting")
    args = parser.parse_args()
    winner = select_e4(checked_rows(exp_ids=("E4",)))
    planned = [config for _, config in e5_configs(winner)]
    if not args.report_only:
        ap, recall = selection_key(checked_rows(exp_ids=("E4",)), winner)
        print(f"E4 winner selected by mean novel PR-AUC, ties by recall@5% FPR: "
              f"{winner['model_params']} (PR-AUC={ap:.4f}; recall@5% FPR={recall:.4f})", flush=True)
        print(f"E5 fraction rule: fixed P < {PROBABILITY_THRESHOLD:g} (no validation tuning)", flush=True)
        execute_sweep(planned, "E5")
    if pending_configs(planned, RESULTS_CSV, exp_id="E5"):
        raise ValueError("E5 report requires all validation rows")
    rows = checked_rows(exp_ids=("E0", "E1", "E4", "E5"))
    mean_config = planned[0]
    for view in ("novel", "full"):
        for metric, _ in METRICS:
            expected = metric_sample(rows, winner, view, metric)
            actual = metric_sample(rows, mean_config, view, metric)
            if not all(isclose(a, b, rel_tol=0, abs_tol=1e-12) for a, b in zip(actual, expected)):
                raise ValueError(f"E5 mean aggregation did not reproduce E4: {view} {metric}")
    print(render_e5(rows, winner))


if __name__ == "__main__":
    main()
