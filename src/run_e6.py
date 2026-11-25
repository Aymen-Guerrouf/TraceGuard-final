"""Compare validation thresholds for the four best distinct E1 models."""

import csv
from statistics import mean, stdev

from threadpoolctl import threadpool_limits

from src.config import RESULTS_CSV, SEEDS, THRESHOLD_STRATEGIES
from src.report_e1 import checked_rows, select_e1
from src.run_e1 import RUN_FIELDS, ValidationFeatures, pending_configs, per_type_path, run_key, timed_run


METRICS = ("precision", "recall", "f1", "fpr")
VIEWS = ("novel", "full")


def top_e1_configs(n=4):
    best = {}
    for config in select_e1(checked_rows(exp_ids=("E1",))):
        best.setdefault(config["model"], config)
    return list(best.values())[:n]


def threshold_rows(path=RESULTS_CSV):
    rows = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["exp_id"] != "E6" or row["eval_set"] != "val":
                continue
            key = tuple(row[field] for field in RUN_FIELDS), row["view"], row["threshold_strategy"]
            if key in rows:
                raise ValueError(f"duplicate E6 row: {key}")
            rows[key] = row
    return rows


def render_e6(rows, configs):
    lines = ["# E6 — Validation threshold trade-offs", "",
             "Refit once per model and seed with the E1-selected representation, preprocessing and "
             "hyperparameters. Each run scores validation once and applies all three strategies.", "",
             f"Mean ± sample SD over seeds {SEEDS}. Thresholds are chosen and evaluated within "
             "the same validation view. In particular, `f1best` uses the same labels for tuning "
             "and evaluation, so its F1 is optimistic. FPR is realized, not nominal."]
    for view in VIEWS:
        lines.extend(["", f"## {view.title()} validation", "",
                      "| Model / rep | Strategy | Precision | Recall | F1 | FPR |",
                      "|:---|:---|---:|---:|---:|---:|"])
        for cfg in configs:
            for strategy in THRESHOLD_STRATEGIES:
                sample = [rows[run_key(dict(cfg, exp_id="E6", seed=seed)), view, strategy] for seed in SEEDS]
                stats = []
                for metric in METRICS:
                    values = [float(row[metric]) for row in sample]
                    stats.append(f"{mean(values):.4f} ± {stdev(values):.4f}")
                lines.append(f"| {cfg['model']} / {cfg['representation']} | {strategy} | "
                             + " | ".join(stats) + " |")
    return "\n".join(lines)


def main():
    configs = top_e1_configs()
    planned = [dict(cfg, exp_id="E6", seed=seed, notes="E1-selected configuration; validation threshold study")
               for seed in SEEDS for cfg in configs]
    pending = pending_configs(planned, RESULTS_CSV, exp_id="E6")
    print(f"E6 planned={len(planned)} complete={len(planned) - len(pending)} pending={len(pending)}", flush=True)
    features = ValidationFeatures()
    with threadpool_limits(limits=1):
        for cfg in pending:
            elapsed = timed_run(cfg, features, RESULTS_CSV, per_type_path(cfg))
            print(f"E6 {cfg['model']}/{cfg['representation']} seed={cfg['seed']} runtime_s={elapsed:.3f}", flush=True)
    print(render_e6(threshold_rows(), configs))


if __name__ == "__main__":
    main()
