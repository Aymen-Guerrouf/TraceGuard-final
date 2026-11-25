"""Time one E4 configuration by default. Pass --run to execute the sweep."""

import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from src.config import RESULTS_CSV, SEEDS
from src.report_e1 import checked_rows
from src.run_e1 import pending_configs, per_type_path, run_key, timed_run
from src.seq_features import build_sequence_features


ORDERS = (1, 2, 3, 5)
ALPHAS = (0.01, 0.1, 1.0)
BACKOFF = ("on", "off")


def sequence_config(exp_id, seed, **params):
    return dict(exp_id=exp_id, dataset="adfa", seed=seed, model="markov",
                representation="C", rep_opts={}, model_params=params)


def e4_configs(orders=ORDERS, alphas=ALPHAS, backoffs=BACKOFF, seeds=SEEDS):
    for seed, order, alpha, backoff in product(seeds, orders, alphas, backoffs):
        yield sequence_config("E4", seed, order=order, alpha=alpha,
                              backoff=backoff == "on", aggregation="mean")


def metric_sample(rows, config, view, metric, seeds=SEEDS):
    return [rows[run_key(dict(config, seed=seed)), view][metric] for seed in seeds]


def mean_sd(values):
    spread = f"{stdev(values):.4f}" if len(values) > 1 else "n/a"
    return f"{mean(values):.4f} ± {spread}"


def render_e4(rows, configs, seeds=SEEDS):
    lines = [f"E4 · novel validation · {len(seeds)} seed(s) {list(seeds)} · mean ± sample SD",
             "| Order | Alpha | Backoff | ROC-AUC | PR-AUC | Recall@1% FPR | Recall@5% FPR |",
             "|---:|---:|:---|---:|---:|---:|---:|"]
    for config in configs:
        params = config["model_params"]
        scores = [mean_sd(metric_sample(rows, config, "novel", metric, seeds))
                  for metric in ("roc_auc", "pr_auc", "recall_at_1fpr", "recall_at_5fpr")]
        backoff = "on" if params["backoff"] else "off"
        lines.append(f"| {params['order']} | {params['alpha']:g} | {backoff} | "
                     + " | ".join(scores) + " |")
    return "\n".join(lines)


def execute_sweep(planned, exp_id, *, results_path=RESULTS_CSV):
    pending = pending_configs(planned, results_path, exp_id=exp_id)
    print(f"{exp_id} planned={len(planned)} complete={len(planned) - len(pending)} "
          f"pending={len(pending)}", flush=True)
    features = lru_cache(maxsize=1)(build_sequence_features)
    for i, config in enumerate(pending, 1):
        elapsed = timed_run(config, features, results_path, per_type_path(config, results_path))
        print(f"[{i}/{len(pending)}] seed={config['seed']} params={config['model_params']} "
              f"runtime_s={elapsed:.3f}", flush=True)
    print(f"{exp_id} finished: ran={len(pending)} skipped={len(planned) - len(pending)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=int, nargs="+", choices=ORDERS, default=ORDERS)
    parser.add_argument("--alphas", type=float, nargs="+", choices=ALPHAS, default=ALPHAS)
    parser.add_argument("--backoff", nargs="+", choices=BACKOFF, default=BACKOFF)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--run", action="store_true", help="run the sweep and print its table")
    args = parser.parse_args()
    orders, alphas, backoffs, seeds = (tuple(dict.fromkeys(values)) for values in
                                       (args.orders, args.alphas, args.backoff, args.seeds))
    planned = list(e4_configs(orders, alphas, backoffs, seeds))
    if not args.run:
        pending = pending_configs(planned, RESULTS_CSV, exp_id="E4")
        print(f"E4 planned={len(planned)} complete={len(planned) - len(pending)} "
              f"pending={len(pending)}", flush=True)
        config = dict(planned[0], exp_id="E4_PREFLIGHT")
        with TemporaryDirectory() as tmp:
            results_path = Path(tmp) / "results.csv"
            elapsed = timed_run(config, build_sequence_features, results_path,
                                per_type_path(config, results_path))
        print(f"Preflight (temporary CSVs): seed={config['seed']} params={config['model_params']} "
              f"runtime_s={elapsed:.3f}")
        return
    execute_sweep(planned, "E4")
    rows = checked_rows(exp_ids=("E4",))
    print(render_e4(rows, e4_configs(orders, alphas, backoffs, seeds[:1]), seeds))


if __name__ == "__main__":
    main()
