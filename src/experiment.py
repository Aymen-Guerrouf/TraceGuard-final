import json
import time

import numpy as np

from src.config import RESULTS_COLUMNS, RESULTS_CSV, RESULTS_PER_TYPE_CSV, SEEDS, THRESHOLD_STRATEGIES
from src.features import build_features
from src.metrics import (
    basic_metrics,
    make_views,
    per_type_recall,
    threshold_best_f1,
    threshold_percentile,
    thresholded_metrics,
)
from src.results import log_per_type, log_rows
from src.scoring import MODEL_REGISTRY


def _n_rows(X):
    return int(X.shape[0]) if hasattr(X, "shape") else len(X)


def _notes(config_notes, eval_set, strategy):
    parts = []
    if config_notes:
        parts.append(config_notes)
    parts.append("infer_ms_per_trace is model scoring only (features excluded)")
    if eval_set == "val" and strategy == "f1best":
        parts.append("in-sample threshold")
    return "; ".join(parts)


def run_experiment(config, final=False, results_path=None, per_type_path=None, *,
                   feature_builder=None, on_validation=None):
    """Log and return metric rows; optionally pass validation labels, scores and views to a callback."""
    rep_opts = dict(config.get("rep_opts", {}))
    model_params = dict(config.get("model_params", {}))
    builder = build_features if feature_builder is None else feature_builder
    feats = builder(config["representation"], config["seed"], **rep_opts)
    scorer = MODEL_REGISTRY[config["model"]](
        config["seed"], feats["feature_names"], **model_params
    )

    fit_start = time.perf_counter()
    scorer.fit(feats["X_train"])
    train_time_s = time.perf_counter() - fit_start

    val_start = time.perf_counter()
    scores_val = np.asarray(scorer.score(feats["X_val"]), dtype=float).ravel()
    val_score_s = time.perf_counter() - val_start
    if scores_val.size != len(feats["y_val"]):
        raise ValueError("scorer returned the wrong number of validation scores")
    infer_ms_val = 1000.0 * val_score_s / _n_rows(feats["X_val"])

    val_views = make_views(feats["seen_in_train_val"], feats["ambiguous_val"])
    view_names = ["full", "novel"]
    if final:
        view_names.extend(["noamb", "novel_noamb"])

    val_thresholds = {}
    for view in view_names:
        mask = val_views[view]
        y_view = feats["y_val"][mask]
        scores_view = scores_val[mask]
        normal_scores = scores_view[y_view == 0]
        val_thresholds[view] = {
            "pct95": threshold_percentile(normal_scores, 95),
            "pct99": threshold_percentile(normal_scores, 99),
            "f1best": threshold_best_f1(y_view, scores_view)[0],
        }

    eval_sets = [
        ("val", scores_val, feats["y_val"], feats["attack_type_val"], val_views, infer_ms_val)
    ]
    if final:
        test_start = time.perf_counter()
        scores_test = np.asarray(scorer.score(feats["X_test"]), dtype=float).ravel()
        test_score_s = time.perf_counter() - test_start
        if scores_test.size != len(feats["y_test"]):
            raise ValueError("scorer returned the wrong number of test scores")
        test_views = make_views(feats["seen_in_train_test"], feats["ambiguous_test"])
        infer_ms_test = 1000.0 * test_score_s / _n_rows(feats["X_test"])
        eval_sets.append(
            (
                "test",
                scores_test,
                feats["y_test"],
                feats["attack_type_test"],
                test_views,
                infer_ms_test,
            )
        )

    rows = []
    per_type_rows = []
    for eval_set, scores, labels, attack_type, views, infer_ms in eval_sets:
        for view in view_names:
            mask = views[view]
            y_view = labels[mask]
            scores_view = scores[mask]
            attack_type_view = attack_type[mask]
            baseline = basic_metrics(y_view, scores_view)
            for strategy in THRESHOLD_STRATEGIES:
                threshold = val_thresholds[view][strategy]
                at_threshold = thresholded_metrics(y_view, scores_view, threshold)
                rows.append({
                    "exp_id": config["exp_id"],
                    "dataset": config.get("dataset", "adfa"),
                    "seed": config["seed"],
                    "model": config["model"],
                    "representation": config["representation"],
                    "preprocessing": json.dumps(rep_opts, sort_keys=True),
                    "hyperparams_json": json.dumps(model_params, sort_keys=True),
                    "threshold_strategy": strategy,
                    "roc_auc": baseline["roc_auc"],
                    "pr_auc": baseline["pr_auc"],
                    "precision": at_threshold["precision"],
                    "recall": at_threshold["recall"],
                    "f1": at_threshold["f1"],
                    "fpr": at_threshold["fpr"],
                    "recall_at_1fpr": baseline["recall_at_1fpr"],
                    "recall_at_5fpr": baseline["recall_at_5fpr"],
                    "train_time_s": train_time_s,
                    "infer_ms_per_trace": infer_ms,
                    "notes": _notes(config.get("notes", ""), eval_set, strategy),
                    "eval_set": eval_set,
                    "view": view,
                    "prevalence": baseline["prevalence"],
                    "n_pos": baseline["n_pos"],
                    "n_neg": baseline["n_neg"],
                })
                recalls = per_type_recall(attack_type_view, y_view, scores_view, threshold)
                for attack_label, (n, recall) in recalls.items():
                    per_type_rows.append({
                        "exp_id": config["exp_id"],
                        "dataset": config.get("dataset", "adfa"),
                        "seed": config["seed"],
                        "model": config["model"],
                        "representation": config["representation"],
                        "eval_set": eval_set,
                        "view": view,
                        "threshold_strategy": strategy,
                        "attack_type": attack_label,
                        "n": n,
                        "recall": recall,
                    })

    log_rows(rows, path=RESULTS_CSV if results_path is None else results_path)
    log_per_type(per_type_rows, path=RESULTS_PER_TYPE_CSV if per_type_path is None else per_type_path)
    if on_validation is not None:
        on_validation(feats["y_val"], scores_val, val_views)
    return rows


def _self_test():
    import sys
    import tempfile
    from pathlib import Path

    import pandas as pd

    experiment_module = sys.modules[__name__]

    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)

        def call(config, final, tag):
            rows = run_experiment(
                config,
                final=final,
                results_path=tmp / f"{tag}_results.csv",
                per_type_path=tmp / f"{tag}_per_type.csv",
            )
            print(f"{tag}: {len(rows)} rows")
            return rows

        random_rows = []
        for seed in SEEDS:
            rows = call({
                "exp_id": "self_test",
                "dataset": "adfa",
                "seed": seed,
                "representation": "A",
                "rep_opts": {},
                "model": "random",
                "model_params": {},
                "notes": "self-test",
            }, False, f"random_{seed}")
            assert len(rows) == 6
            selected = [
                row for row in rows
                if row["eval_set"] == "val"
                and row["view"] == "full"
                and row["threshold_strategy"] == "pct99"
            ]
            assert len(selected) == 1
            random_rows.append(selected[0])
        aucs = np.array([row["roc_auc"] for row in random_rows])
        pr_aucs = np.array([row["pr_auc"] for row in random_rows])
        prevalences = np.array([row["prevalence"] for row in random_rows])
        assert 0.47 <= aucs.mean() <= 0.53
        assert np.all((aucs >= 0.42) & (aucs <= 0.58))
        assert np.mean(np.abs(pr_aucs - prevalences)) < 0.05

        feats = build_features("A", SEEDS[0])
        n_train = _n_rows(feats["X_train"])
        n_val = _n_rows(feats["X_val"])
        n_test = _n_rows(feats["X_test"])

        class SpyScorer:
            def __init__(self):
                self.fit_rows = None
                self.score_rows = []

            def fit(self, X):
                self.fit_rows = _n_rows(X)
                return self

            def score(self, X):
                n = _n_rows(X)
                self.score_rows.append(n)
                return np.zeros(n)

        spy_val = SpyScorer()
        MODEL_REGISTRY["spy"] = lambda seed, feature_names, **params: spy_val
        spy_val_rows = call({
            "exp_id": "self_test",
            "dataset": "adfa",
            "seed": SEEDS[0],
            "representation": "A",
            "rep_opts": {},
            "model": "spy",
            "model_params": {},
            "notes": "self-test",
        }, False, "spy_val")
        assert len(spy_val_rows) == 6
        assert spy_val.fit_rows == n_train
        assert spy_val.score_rows == [n_val]
        assert all(row["eval_set"] == "val" for row in spy_val_rows)

        spy_test = SpyScorer()
        MODEL_REGISTRY["spy"] = lambda seed, feature_names, **params: spy_test
        spy_test_rows = call({
            "exp_id": "self_test",
            "dataset": "adfa",
            "seed": SEEDS[0],
            "representation": "A",
            "rep_opts": {},
            "model": "spy",
            "model_params": {},
            "notes": "self-test",
        }, True, "spy_test")
        assert len(spy_test_rows) == 24
        assert spy_test.fit_rows == n_train
        assert spy_test.score_rows == [n_val, n_test]
        assert any(row["eval_set"] == "test" for row in spy_test_rows)

        orig_build = experiment_module.build_features
        orig_pct = experiment_module.threshold_percentile
        orig_f1 = experiment_module.threshold_best_f1
        recorded = []

        def record_pct(scores, q):
            value = orig_pct(scores, q)
            recorded.append(float(value))
            return value

        def record_f1(y, scores):
            threshold, f1 = orig_f1(y, scores)
            recorded.append(float(threshold))
            return threshold, f1

        def build_with_random_test(rep, seed, **opts):
            feats_random = orig_build(rep, seed, **opts)
            n = len(feats_random["y_test"])
            feats_random["y_test"] = np.random.RandomState(123).randint(0, 2, size=n)
            return feats_random

        threshold_config = {
            "exp_id": "self_test",
            "dataset": "adfa",
            "seed": SEEDS[0],
            "representation": "A",
            "rep_opts": {},
            "model": "random",
            "model_params": {},
            "notes": "self-test",
        }
        try:
            experiment_module.threshold_percentile = record_pct
            experiment_module.threshold_best_f1 = record_f1
            experiment_module.build_features = orig_build
            recorded.clear()
            call(threshold_config, True, "threshold_orig")
            thresholds_orig = list(recorded)
            experiment_module.build_features = build_with_random_test
            recorded.clear()
            call(threshold_config, True, "threshold_random")
            thresholds_random = list(recorded)
        finally:
            experiment_module.build_features = orig_build
            experiment_module.threshold_percentile = orig_pct
            experiment_module.threshold_best_f1 = orig_f1
        assert len(thresholds_orig) == len(thresholds_random)
        assert np.allclose(thresholds_orig, thresholds_random)

        deterministic_config = {
            "exp_id": "self_test",
            "dataset": "adfa",
            "seed": SEEDS[1],
            "representation": "A",
            "rep_opts": {},
            "model": "random",
            "model_params": {},
            "notes": "self-test",
        }
        deterministic_a = call(deterministic_config, False, "deterministic_a")
        deterministic_b = call(deterministic_config, False, "deterministic_b")

        def without_timings(rows):
            return [
                {key: value for key, value in row.items()
                 if key not in ("train_time_s", "infer_ms_per_trace")}
                for row in rows
            ]

        assert without_timings(deterministic_a) == without_timings(deterministic_b)

        iforest_rows = call({
            "exp_id": "self_test",
            "dataset": "adfa",
            "seed": SEEDS[0],
            "representation": "A",
            "rep_opts": {"scaler": "standard"},
            "model": "iforest",
            "model_params": {},
            "notes": "self-test",
        }, False, "iforest")
        assert len(iforest_rows) == 6

        logged = pd.read_csv(tmp / "threshold_orig_results.csv")
        assert list(logged.columns) == RESULTS_COLUMNS
        assert len(logged) == 24
        numeric_columns = [
            "seed", "roc_auc", "pr_auc", "precision", "recall", "f1", "fpr",
            "recall_at_1fpr", "recall_at_5fpr", "train_time_s",
            "infer_ms_per_trace", "prevalence", "n_pos", "n_neg",
        ]
        both_classes = (logged["n_pos"] > 0) & (logged["n_neg"] > 0)
        assert not logged.loc[both_classes, numeric_columns].isna().any().any()
        for row in deterministic_a:
            assert set(row) == set(RESULTS_COLUMNS)

    print("all experiment checks passed")


if __name__ == "__main__":
    _self_test()
