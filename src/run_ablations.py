"""Phase 7 E2 (reuse E1) and E3 (run a fixed-hyperparameter preprocessing grid)."""

import argparse
import json
from itertools import product
from statistics import mean, stdev

from threadpoolctl import threadpool_limits

from src.config import RESULTS_CSV, SEEDS
from src.report_e1 import METRICS, VIEWS, checked_rows, seed_rows, select_e1
from src.run_e1 import REP_OPTIONS, ValidationFeatures, pending_configs, per_type_path, timed_run


E2_MODELS = ("iforest", "ocsvm", "gmm", "pca_recon")
E3_MODELS = ("iforest", "ocsvm", "lof", "knn_dist")
E3_REPS = ("A", "B2")
SCALERS = ("none", "standard", "maxabs")
REDUCTIONS = ("none", "svd")


def ablation_configs(selected):
    by_pair = {(cfg["model"], cfg["representation"]): cfg for cfg in selected}
    e2_sources = [by_pair[pair] for pair in product(E2_MODELS, REP_OPTIONS)]
    e3 = []
    for rep, scaler, reduction in product(E3_REPS, SCALERS, REDUCTIONS):
        rep_opts = dict(REP_OPTIONS[rep], scaler=scaler, reduction=reduction)
        if reduction == "svd":
            rep_opts["variance"] = 0.95
        for model in E3_MODELS:
            notes = "E1-selected hyperparameters held fixed; favors default scaler"
            if rep == "A" and scaler == "none":
                notes += "; expected-degenerate (n_distinct dominates unscaled A)"
            e3.append(dict(by_pair[model, rep], exp_id="E3", rep_opts=rep_opts, notes=notes))
    return e2_sources, e3


def expand_seeds(groups):
    return [dict(cfg, seed=seed) for cfg, seed in product(groups, SEEDS)]


def ablation_table(rows, groups, view, *, source):
    cols = ("Model", "Representation", "Scaler", "Reduction", "E1 hyperparameters", "Notes", *METRICS)
    lines = ["| " + " | ".join(cols) + " |", "|---|---|---|---|---|---|" + "---:|" * len(METRICS)]
    for config in groups:
        opts = config["rep_opts"]
        sample = seed_rows(rows, config, view)
        note = "E1 reuse" if source == "E1" else "—"
        if source == "E3" and config["representation"] == "A" and opts["scaler"] == "none":
            note = "expected-degenerate"
        cells = [f"`{config['model']}`", config["representation"], opts["scaler"],
                 "svd (0.95)" if opts["reduction"] == "svd" else "none",
                 f"`{json.dumps(config['model_params'], sort_keys=True)}`", note]
        for metric in METRICS:
            values = [row[metric] for row in sample]
            cells.append(f"{mean(values):.4f} ± {stdev(values):.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_ablations(rows, e2_sources, e3):
    lines = [
        "# Phase 7 — E2 and E3 ablations",
        "",
        "[verified] Source: `reports/results.csv`, ADFA-LD validation only, `pct99` rows, "
        "mean ± sample standard deviation over seeds 0–4. Prevalence is the fraction of attacks "
        "in the corresponding validation view. Inference timing excludes feature extraction.",
        "",
        "## E2 — Representation ablation",
        "",
        f"All {len(e2_sources) * len(SEEDS)} seed-level E2 runs match logged E1 configurations exactly. "
        "The tables below reuse those E1 rows; no E2 duplicates were written. Each representation "
        "uses its own E1-selected hyperparameters and default preprocessing. This compares tuned "
        "representation configurations, not representations with all other factors controlled. "
        "The estimates are optimistic because they were selected on the same validation data.",
    ]
    for view in VIEWS:
        lines.extend(["", f"### {view.title()} validation view", ""])
        lines.extend(ablation_table(rows, e2_sources, view, source="E1"))
    lines.extend([
        "", "## E3 — Scaling and reduction ablation", "",
        "E1-selected model hyperparameters are held fixed for each model–representation pair. "
        "Because they were tuned with the default preprocessing, this favors the default scaler "
        "and reduction. E3 does not retune or select a winner.", "",
        "Unscaled A rows are labeled **expected-degenerate** because `n_distinct` dominates unscaled A "
        "(see `docs/FEATURES.md`). The label describes an expectation, not a measured failure.", "",
        "All requested `none`/`svd` combinations are valid. PCA is not in the requested E3 grid; "
        "it would be invalid for sparse B2 and is out of scope for dense A.",
    ])
    for view in VIEWS:
        lines.extend(["", f"### {view.title()} validation view", ""])
        lines.extend(ablation_table(rows, e3, view, source="E3"))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true", help="print Markdown from existing runs")
    args = parser.parse_args()
    e2_sources, e3 = ablation_configs(select_e1(checked_rows()))
    if pending_configs(expand_seeds(e2_sources), RESULTS_CSV):
        raise ValueError("E2 reuse requires complete matching E1 rows; no ablations were started")
    planned = expand_seeds(e3)
    if not args.report_only:
        pending = pending_configs(planned, RESULTS_CSV, exp_id="E3")
        print(f"E2: reused {len(e2_sources) * len(SEEDS)} E1 runs; no rows written", flush=True)
        print(f"E3: planned={len(planned)} complete={len(planned) - len(pending)} "
              f"pending={len(pending)}; no invalid combinations in the requested grid", flush=True)
        features = ValidationFeatures()
        with threadpool_limits(limits=1):
            for i, config in enumerate(pending, 1):
                elapsed = timed_run(config, features, RESULTS_CSV, per_type_path(config))
                print(f"[{i}/{len(pending)}] model={config['model']} rep={config['representation']} "
                      f"seed={config['seed']} prep={json.dumps(config['rep_opts'], sort_keys=True)} "
                      f"runtime_s={elapsed:.3f}", flush=True)
        print(f"E3 finished: ran={len(pending)} skipped={len(planned) - len(pending)}")
    else:
        if pending_configs(planned, RESULTS_CSV, exp_id="E3"):
            raise ValueError("E3 report requires complete results")
        print(render_ablations(checked_rows(exp_ids=("E1", "E3")), e2_sources, e3))


if __name__ == "__main__":
    main()
