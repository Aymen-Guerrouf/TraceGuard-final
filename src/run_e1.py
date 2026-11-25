"""Preflight E1 by default; pass --run after approving the sweep."""

import argparse
import csv
import hashlib
import json
import time
import warnings
from itertools import product
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import PROCESSED, RESULTS_CSV, SEEDS, THRESHOLD_STRATEGIES
from src.experiment import run_experiment
from src.features import make_pipeline
from src.splits import load_split, seen_in_train


GRIDS = {
    "iforest": {"n_estimators": (100, 300), "max_samples": (256, "auto")},
    "ocsvm": {"nu": (0.01, 0.05, 0.1), "gamma": ("scale", 1e-3, 1e-2)},
    "lof": {"n_neighbors": (10, 20, 50), "metric": ("euclidean", "cosine")},
    "knn_dist": {"k": (1, 5, 10), "metric": ("euclidean", "cosine")},
    "pca_recon": {"variance": (0.90, 0.95, 0.99)},
    "gmm": {"n_components": (2, 4, 8, 16), "covariance_type": ("diag", "full")},
}
REP_OPTIONS = {
    "A": {"scaler": "standard"},
    "B2": {"scaler": "maxabs", "top_k": 1000},
    "B3": {"scaler": "maxabs", "top_k": 2000},
    "AB2": {"scaler": "maxabs", "top_k": 1000},
}
NO_SVD = ("iforest", "pca_recon")
RUN_FIELDS = ("exp_id", "dataset", "seed", "model", "representation",
              "preprocessing", "hyperparams_json")
EXPECTED_ROWS = set(product(("full", "novel"), THRESHOLD_STRATEGIES))


def configs(models, reps, seeds):
    # Keep shared preprocessing contiguous so the sweep can fit it just once per group.
    ordered_models = sorted(models, key=lambda model: model not in NO_SVD)
    for rep, seed, model in product(reps, seeds, ordered_models):
        opts = dict(REP_OPTIONS[rep])
        if model in NO_SVD:
            opts["reduction"] = "none"
        else:
            opts.update(reduction="svd", variance=0.95)
        grid = GRIDS[model]
        for values in product(*grid.values()):
            yield {
                "exp_id": "E1", "dataset": "adfa", "seed": seed, "model": model,
                "representation": rep, "rep_opts": opts,
                "model_params": dict(zip(grid, values)),
            }


class ValidationFeatures:
    """Build only train and validation features using the existing pipeline."""

    def __init__(self, *, reuse=True):
        self.reuse = reuse
        self.df = None
        self.key = None
        self.features = None

    def __call__(self, rep, seed, **opts):
        key = (rep, seed, json.dumps(opts, sort_keys=True))
        if self.reuse and key == self.key:
            return self.features
        if self.df is None:
            self.df = pd.read_pickle(PROCESSED / "adfa_traces.pkl")
        split = load_split(self.df, seed)
        train = self.df.iloc[split["train"]]
        val = self.df.iloc[split["val"]]
        if not train["label"].eq(0).all():
            raise ValueError(f"seed {seed}: training contains non-normal traces")
        train_tokens = train["tokens"].tolist()
        pipe = make_pipeline(rep=rep, seed=seed, **opts)
        with warnings.catch_warnings():
            warnings.simplefilter("always", UserWarning)
            pipe.fit(train_tokens)
        X_train = pipe.transform(train_tokens)
        X_val = pipe.transform(val["tokens"].tolist())
        reduction = opts.get("reduction", "none")
        if reduction != "none":
            reducer = pipe.named_steps["reduction"]
            print(f"features rep={rep} seed={seed} scaler={opts.get('scaler', 'none')} "
                  f"{reduction} n_components={X_train.shape[1]} "
                  f"variance={reducer.explained_variance_reached_:.6f} "
                  f"(target={reducer.variance:g})", flush=True)
        self.features = {
            "X_train": X_train, "X_val": X_val,
            "y_val": val["label"].to_numpy(),
            "attack_type_val": val["attack_type"].to_numpy(),
            "ambiguous_val": val["ambiguous"].to_numpy(),
            "seen_in_train_val": seen_in_train(self.df, split, "val"),
            "feature_names": feature_names(pipe, X_train.shape[1], reduction),
            "transformer": pipe,
        }
        self.key = key
        return self.features


def feature_names(pipe, width, reduction):
    if reduction != "none":
        return [f"{reduction}_{i}" for i in range(width)]
    # AB2 combines string syscall names with tuple n-grams; preserve them as a list.
    names = pipe.named_steps["vectorizer"].feature_names_
    return [names[i] for i in pipe.named_steps["variance"].get_support(indices=True)]


def run_key(config):
    return (config["exp_id"], config["dataset"], str(config["seed"]), config["model"],
            config["representation"], json.dumps(config["rep_opts"], sort_keys=True),
            json.dumps(config["model_params"], sort_keys=True))


def per_type_path(config, results_path=RESULTS_CSV):
    """Keep per-type keys unambiguous without changing the shared CSV schema."""
    digest = hashlib.sha256(json.dumps(run_key(config)).encode()).hexdigest()
    return results_path.parent / "per_config" / config["exp_id"] / digest / "results_per_type.csv"


def pending_configs(planned, results_path, *, exp_id="E1"):
    existing = {}
    if results_path.exists():
        with results_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["exp_id"] != exp_id or row["eval_set"] != "val":
                    continue
                key = tuple(row[field] for field in RUN_FIELDS)
                existing.setdefault(key, []).append((row["view"], row["threshold_strategy"]))
    pending = []
    for config in planned:
        rows = existing.get(run_key(config), [])
        if not rows:
            pending.append(config)
        elif len(rows) != len(EXPECTED_ROWS) or set(rows) != EXPECTED_ROWS:
            raise ValueError(f"incomplete or duplicate {exp_id} rows for {run_key(config)}; not overwriting")
    return pending


def timed_run(config, features, results_path, type_path):
    started = time.perf_counter()
    run_experiment(config, final=False, results_path=results_path,
                   per_type_path=type_path, feature_builder=features)
    return time.perf_counter() - started


def preflight(planned, models):
    print("Preflight: one run per model (first selected rep, seed, and grid entry; temporary CSVs).",
          flush=True)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "results.csv"
        for model in models:
            config = dict(next(cfg for cfg in planned if cfg["model"] == model),
                          exp_id="E1_PREFLIGHT")
            elapsed = timed_run(config, ValidationFeatures(reuse=False), path,
                                per_type_path(config, path))
            print(f"preflight model={model} rep={config['representation']} seed={config['seed']} "
                  f"params={json.dumps(config['model_params'], sort_keys=True)} "
                  f"runtime_s={elapsed:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=tuple(GRIDS), default=list(GRIDS))
    parser.add_argument("--reps", nargs="+", choices=tuple(REP_OPTIONS), default=list(REP_OPTIONS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--run", action="store_true", help="run the sweep instead of timing a preflight")
    args = parser.parse_args()
    models = list(dict.fromkeys(args.models))
    planned = list(configs(models, list(dict.fromkeys(args.reps)), list(dict.fromkeys(args.seeds))))
    pending = pending_configs(planned, RESULTS_CSV)
    print(f"E1 planned={len(planned)} complete={len(planned) - len(pending)} "
          f"pending={len(pending)}", flush=True)
    with threadpool_limits(limits=1):
        if not args.run:
            preflight(planned, models)
            return
        features = ValidationFeatures()
        for i, config in enumerate(pending, 1):
            elapsed = timed_run(config, features, RESULTS_CSV, per_type_path(config))
            print(f"[{i}/{len(pending)}] model={config['model']} rep={config['representation']} "
                  f"seed={config['seed']} params={json.dumps(config['model_params'], sort_keys=True)} "
                  f"runtime_s={elapsed:.3f}", flush=True)
    print(f"E1 finished: ran={len(pending)} skipped={len(planned) - len(pending)}")


if __name__ == "__main__":
    main()
