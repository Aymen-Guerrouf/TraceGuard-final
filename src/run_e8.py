"""Validation-only leave-one-attack-type-out model and threshold tuning."""

import csv
import json
import warnings
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from src.config import RESULTS_CSV, SEEDS
from src.experiment import run_experiment
from src.metrics import basic_metrics, per_type_recall, threshold_best_f1
from src.results import log_per_type
from src.run_e1 import GRIDS, REP_OPTIONS, ValidationFeatures, configs, per_type_path, run_key
from src.run_e4 import mean_sd
from src.scoring import MODEL_REGISTRY


RECALL_CSV = RESULTS_CSV.parent / "e8_heldout_recall.csv"
VAL_KEYS = ("X_val", "y_val", "attack_type_val", "ambiguous_val", "seen_in_train_val")


def validation_subset(features, mask):
    return dict(features, **{key: features[key][mask] for key in VAL_KEYS})


def fold_masks(features, held_out):
    held = (features["y_val"] == 1) & (features["attack_type_val"] == held_out)
    novel = ~features["seen_in_train_val"]
    return ~held, novel & ~held, novel & held


def candidate_id(config):
    return run_key(config)[3:]


def score_candidate(config, features, scratch):
    """Fit once via the runner; its temporary threshold pass sees only normals."""
    normal = features["y_val"] == 0
    scores = np.empty(len(normal), dtype=float)
    factory = MODEL_REGISTRY[config["model"]]
    fitted = []

    def capture(*args, **kwargs):
        fitted.append(factory(*args, **kwargs))
        return fitted[-1]

    def collect(_y, normal_scores, _views):
        scores[normal] = normal_scores
        scores[~normal] = fitted[0].score(features["X_val"][~normal])

    with TemporaryDirectory(dir=scratch) as tmp, patch.dict(MODEL_REGISTRY, {config["model"]: capture}):
        path = Path(tmp)
        with warnings.catch_warnings():
            # This runner pass intentionally uses only normal validation labels.
            warnings.filterwarnings("ignore", message="ROC-AUC, PR-AUC and recall at FPR are undefined.*",
                                    category=RuntimeWarning)
            run_experiment(dict(config, exp_id="E8_SEARCH"), final=False,
                           feature_builder=lambda *_args, **_opts: validation_subset(features, normal),
                           results_path=path / "results.csv", per_type_path=path / "per_type.csv",
                           on_validation=collect)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite E8 candidate scores")
    return scores


def select_configs(builder, scratch):
    samples = defaultdict(dict)
    attacks = None
    for i, config in enumerate(configs(GRIDS, REP_OPTIONS, SEEDS), 1):
        features = builder(config["representation"], config["seed"], **config["rep_opts"])
        y = features["y_val"]
        types = sorted(set(features["attack_type_val"][y == 1]))
        if len(types) != 6 or attacks is not None and types != attacks:
            raise ValueError(f"unexpected validation attack types: {types}")
        attacks = types
        scores = score_candidate(config, features, scratch)
        for held in attacks:
            _, calibration, holdout = fold_masks(features, held)
            if not holdout.any() or len(set(y[calibration])) != 2:
                raise ValueError(f"invalid E8 calibration or holdout for {held}")
            metrics = basic_metrics(y[calibration], scores[calibration])
            samples[held, candidate_id(config)][config["seed"]] = (
                metrics["pr_auc"], metrics["recall_at_5fpr"],
            )
        if i % 36 == 0:
            print(f"E8 search: scored {i} candidates (rep={config['representation']} seed={config['seed']})",
                  flush=True)
    candidates = list(configs(GRIDS, REP_OPTIONS, SEEDS[:1]))

    def rank(held, config):
        values = samples[held, candidate_id(config)]
        return tuple(-mean(values[seed][i] for seed in SEEDS) for i in range(2)) + (candidate_id(config),)

    winners = {}
    for held in attacks:
        for model in GRIDS:
            winner = min((cfg for cfg in candidates if cfg["model"] == model), key=lambda cfg: rank(held, cfg))
            winners[held, model] = winner
            ap, recall, _ = rank(held, winner)
            print(f"E8 selected held={held} model={model} rep={winner['representation']} "
                  f"params={winner['model_params']} calibration_pr_auc={-ap:.4f} "
                  f"calibration_recall_at_5fpr={-recall:.4f}", flush=True)
    return attacks, winners


def evaluate(config, held, builder):
    config = dict(config, exp_id="E8", rep_opts=dict(config["rep_opts"], held_out_type=held),
                  notes=f"Validation calibration only; {held} excluded; held-out recall in e8_heldout_recall.csv")
    factory = MODEL_REGISTRY[config["model"]]
    fitted = []
    context = {}

    def capture(*args, **kwargs):
        fitted.append(factory(*args, **kwargs))
        return fitted[-1]

    def build(rep, seed, *, held_out_type, **opts):
        features = builder(rep, seed, **opts)
        keep, _, holdout = fold_masks(features, held_out_type)
        context.update(features=features, holdout=holdout)
        return validation_subset(features, keep)

    def evaluate_holdout(y, scores, views):
        novel = views["novel"]
        threshold, _ = threshold_best_f1(y[novel], scores[novel])
        features, holdout = context["features"], context["holdout"]
        held_scores = fitted[0].score(features["X_val"][holdout])
        n, recall = per_type_recall(features["attack_type_val"][holdout],
                                    features["y_val"][holdout], held_scores, threshold)[held]
        row = {key: config[key] for key in ("exp_id", "dataset", "seed", "model", "representation")}
        log_per_type([dict(row, eval_set="val", view="novel", threshold_strategy="f1best",
                           attack_type=held, n=n, recall=recall)], path=RECALL_CSV)
        print(f"E8 holdout={held} model={config['model']} seed={config['seed']} "
              f"n={n} threshold={threshold:.8g} recall={recall:.4f}", flush=True)

    with patch.dict(MODEL_REGISTRY, {config["model"]: capture}):
        run_experiment(config, final=False, feature_builder=build, per_type_path=per_type_path(config),
                       on_validation=evaluate_holdout)


def recall_matrix(path=RECALL_CSV):
    cells = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row["exp_id"], row["eval_set"], row["view"], row["threshold_strategy"]) != (
                    "E8", "val", "novel", "f1best"):
                continue
            key = row["model"], row["attack_type"]
            seed = int(row["seed"])
            if seed in cells[key]:
                raise ValueError(f"duplicate E8 recall: {key} seed {seed}")
            cells[key][seed] = float(row["recall"])
    attacks = sorted({attack for _, attack in cells})
    if len(attacks) != 6 or set(cells) != {(model, attack) for model in GRIDS for attack in attacks}:
        raise ValueError("incomplete E8 recall matrix")
    if any(set(values) != set(SEEDS) for values in cells.values()):
        raise ValueError("incomplete E8 recall seeds")
    return attacks, cells


def render_e8():
    attacks, cells = recall_matrix()
    lines = ["# E8 — Held-out attack types within validation", "",
             "Fits use normal training traces only. Each model family is retuned over its full E1 grid "
             "using mean novel-validation PR-AUC without the held-out type; mean recall at 5% FPR breaks ties. "
             "For each seed, the F1-optimal threshold is chosen on the same restricted novel validation pool. "
             "Recall below is on the omitted type's novel validation traces only. Normal traces are shared "
             "across folds; this is not a held-out test estimate.", "",
             f"Held-out recall, mean ± sample SD over seeds {SEEDS}. Calibration metrics are in "
             "`reports/results.csv` (E8); recall is in `reports/e8_heldout_recall.csv`.", "",
             "| Model | " + " | ".join(attacks) + " |", "|:---|" + "---:|" * len(attacks)]
    for model in GRIDS:
        values = [mean_sd(list(cells[model, held].values())) for held in attacks]
        lines.append(f"| {model} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def _self_test():
    features = {"y_val": np.array([0, 0, 1, 1, 1]),
                "attack_type_val": np.array(["normal", "normal", "a", "b", "a"]),
                "seen_in_train_val": np.array([False, False, False, False, True])}
    keep, calibration, held = fold_masks(features, "a")
    scores = np.array([0.2, 0.3, 1.0, 0.8, 0.9])
    assert keep.tolist() == calibration.tolist() == [True, True, False, True, False]
    assert held.tolist() == [False, False, True, False, False]
    y = features["y_val"]
    threshold = threshold_best_f1(y[calibration], scores[calibration])
    metrics = basic_metrics(y[calibration], scores[calibration])
    scores[~keep] = -100
    assert threshold == threshold_best_f1(y[calibration], scores[calibration])
    assert metrics == basic_metrics(y[calibration], scores[calibration])
    print("PASS: held-out rows cannot affect selection metrics or thresholds; seen copies excluded from held-out novel view", flush=True)


def main():
    _self_test()
    if RECALL_CSV.exists():
        print(render_e8())
        return
    with TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        print(f"E8 search: {len(list(configs(GRIDS, REP_OPTIONS, SEEDS)))} train-only fits, "
              "shared raw scores across six validation folds; no test evaluation.", flush=True)
        attacks, winners = select_configs(ValidationFeatures(), tmp)
        for seed in SEEDS:
            builder = ValidationFeatures()
            entries = sorted(winners.items(), key=lambda item: (
                item[1]["representation"], json.dumps(item[1]["rep_opts"], sort_keys=True)))
            for (held, _model), winner in entries:
                evaluate(dict(winner, seed=seed), held, builder)
    print(render_e8())


if __name__ == "__main__":
    main()
