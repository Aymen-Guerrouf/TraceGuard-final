"""Select E1 configurations on validation and render the Phase 7 leaderboard."""

import csv
import json
from math import isfinite
from statistics import mean, stdev

from src.config import RESULTS_CSV, SEEDS
from src.run_baselines import BASELINES
from src.run_e1 import GRIDS, REP_OPTIONS, configs, run_key


VIEWS = ("novel", "full")
METRICS = ("roc_auc", "pr_auc", "prevalence", "recall_at_1fpr", "recall_at_5fpr",
           "train_time_s", "infer_ms_per_trace")


def validation_rows(path=RESULTS_CSV, exp_ids=("E0", "E1")):
    """Use pct99 rows once per view; ranking metrics are threshold-independent."""
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row["eval_set"] == "val" and row["exp_id"] in exp_ids
                    and row["dataset"] == "adfa" and row["threshold_strategy"] == "pct99"
                    and row["view"] in VIEWS):
                key = (row["exp_id"], row["dataset"], row["seed"], row["model"],
                       row["representation"], row["preprocessing"], row["hyperparams_json"])
                yield (key, row["view"]), {metric: float(row[metric]) for metric in METRICS}


def checked_rows(path=RESULTS_CSV, *, exp_ids=("E0", "E1")):
    rows = {}
    for key, values in validation_rows(path, exp_ids):
        if key in rows or not all(isfinite(value) for value in values.values()):
            raise ValueError(f"duplicate or non-finite validation row: {key}")
        rows[key] = values
    return rows


def seed_rows(rows, config, view):
    sample = []
    for seed in SEEDS:
        key = run_key(dict(config, seed=seed)), view
        if key not in rows:
            raise ValueError(f"missing validation row: {key}")
        sample.append(rows[key])
    return sample


def metric_mean(rows, config, view, metric):
    return mean(row[metric] for row in seed_rows(rows, config, view))


def rank_key(rows, config):
    return (-metric_mean(rows, config, "novel", "pr_auc"),
            -metric_mean(rows, config, "novel", "recall_at_5fpr"),
            json.dumps(config["model_params"], sort_keys=True),
            config["model"], config["representation"])


def select_e1(rows):
    selected = {}
    for config in configs(GRIDS, REP_OPTIONS, [SEEDS[0]]):
        for view in VIEWS:
            seed_rows(rows, config, view)
        pair = config["model"], config["representation"]
        if pair not in selected or rank_key(rows, config) < rank_key(rows, selected[pair]):
            selected[pair] = config
    return sorted(selected.values(), key=lambda config: rank_key(rows, config))


def table_row(rows, config, view):
    sample = seed_rows(rows, config, view)
    cells = [config["exp_id"], f"`{config['model']}`", config["representation"],
             f"`{json.dumps(config['model_params'], sort_keys=True)}`"]
    for metric in METRICS:
        values = [row[metric] for row in sample]
        cells.append(f"{mean(values):.4f} ± {stdev(values):.4f}")
    return "| " + " | ".join(cells) + " |"


def render_leaderboard(rows, selected):
    baselines = [dict(exp_id="E0", dataset="adfa", model=model, representation=rep,
                      rep_opts=opts, model_params={}) for model, rep, opts, _ in BASELINES]
    lines = [
        "# Phase 7 — E1 leaderboard",
        "",
        "**Team-approved selection:** for each `(model, representation)`, maximize mean novel-validation "
        "PR-AUC across seeds 0–4. Break ties by higher mean novel-validation recall at 5% FPR. "
        "If both are exactly equal, sort by canonical hyperparameter JSON for a deterministic choice.",
        "",
        "**Caveat:** E1 numbers are selected-best on validation and therefore optimistic. "
        "The full view reports the same configurations; it was not used for selection. "
        "No test data was used for this report.",
        "",
        "[verified] Source: `reports/results.csv`, ADFA-LD, validation only, `pct99` rows "
        "(one copy of the threshold-independent metrics). Values are mean ± sample standard deviation "
        "across seeds. Inference timing excludes feature extraction.",
        "",
        "Novel-view E0 targets (rounded): `neg_n_distinct` ROC-AUC 0.74 / PR-AUC 0.47; "
        "`unseen_ngram_ratio` recall at 1% / 5% FPR 0.12 / 0.23. "
        "Integer-valued baselines are shown for context only at fixed FPR; compare that metric "
        "only between continuous scorers because of ties.",
    ]
    for view in VIEWS:
        lines.extend(["", f"## {view.title()} validation view", "",
                      "| Experiment | Model | Representation | Hyperparameters | "
                      + " | ".join(METRICS) + " |",
                      "|---|---|---|---|" + "---:|" * len(METRICS)])
        lines.extend(table_row(rows, config, view) for config in [*selected, *baselines])
    return "\n".join(lines)


def main():
    rows = checked_rows()
    print(render_leaderboard(rows, select_e1(rows)))


if __name__ == "__main__":
    main()
