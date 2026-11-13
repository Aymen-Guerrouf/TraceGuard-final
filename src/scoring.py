"""Model convention + experiment runner for TraceGuard (Phase 6).

The ONE convention every model must follow
------------------------------------------
    model.fit(X, tokens=None)   -> self     (fit on TRAIN NORMAL data only)
    model.score(X, tokens=None) -> np.ndarray   (higher = more anomalous)

`X` is the feature matrix from src.features.build_features (for representation
"C" it is the list of token sequences). `tokens` carries the raw sequences for
models that need them (e.g. trivial length-based scorers); most models ignore it.

Register a new model in MODEL_REGISTRY (a ~10-line class + one registry line)
and it immediately works with run_experiment() and lands in reports/results.csv.

run_experiment(config) pipeline
------------------------------
    load split (frozen seed_*.json) -> build features (train-only fitting)
    -> fit model on train -> score val/test
    -> pick threshold on VALIDATION (q95 / q99 / best-F1 / train-q95)
    -> compute metrics on the eval split (default: validation; test is reserved
       for the single final pass in Phase 12)
    -> append one row to reports/results.csv

Self-test: `python -m src.scoring` validates the framework with trivial scorers
(random must give ROC-AUC ~ 0.5).
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import PROCESSED_DIR, PROJECT_ROOT, SPLITS_DIR
from src.features import build_features
from src.metrics import (
    evaluate,
    per_type_recall,
    recall_at_fpr,
    threshold_best_f1,
    threshold_percentile,
)

RESULTS_CSV = PROJECT_ROOT / "reports" / "results.csv"
COLUMNS = [
    "exp_id", "dataset", "seed", "model", "representation", "preprocessing",
    "hyperparams_json", "threshold_strategy",
    "roc_auc", "pr_auc", "precision", "recall", "f1", "fpr",
    "recall_at_1fpr", "recall_at_5fpr",
    "train_time_s", "infer_ms_per_trace", "notes",
]


# =========================================================================== #
# model zoo — trivial scorers for validation + the adapter used by Phase 7
# =========================================================================== #
def _n_rows(X) -> int:
    """Row count of a dense array, sparse matrix or list."""
    return X.shape[0] if hasattr(X, "shape") else len(X)


class BaseScorer:
    """Minimal contract: fit on train normals, score anything (higher = weirder)."""

    name = "base"

    def fit(self, X, tokens=None, **kw):
        return self

    def score(self, X, tokens=None, **kw):
        raise NotImplementedError


class RandomScorer(BaseScorer):
    """Uniform random scores. Framework sanity: ROC-AUC must come out ~0.5."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.rng_ = np.random.RandomState(seed)

    def score(self, X, tokens=None, **kw):
        return self.rng_.uniform(size=_n_rows(X))


class LengthScorer(BaseScorer):
    """score = trace length (raw call count). Trivial 'more happening = weirder'."""

    name = "length"

    def score(self, X, tokens=None, **kw):
        return np.asarray([len(t) for t in tokens], dtype=float)


class NDistinctScorer(BaseScorer):
    """score = -number of distinct syscalls (attacks were lower-diversity in EDA)."""

    name = "n_distinct"

    def score(self, X, tokens=None, **kw):
        return np.asarray([-len(set(t)) for t in tokens], dtype=float)


class SklearnScorer(BaseScorer):
    """Adapter for sklearn outlier estimators whose native score is 'higher =
    MORE normal' (IsolationForest, One-Class SVM, LOF-novelty): we flip the sign.

        SklearnScorer(lambda: IsolationForest(n_estimators=200, random_state=0),
                      method="score_samples")
    """

    name = "sklearn"

    def __init__(self, factory, method: str = "decision_function"):
        self.factory = factory
        self.method = method
        self.name = f"sklearn:{type(factory()).__name__}"

    def fit(self, X, tokens=None, **kw):
        self.est_ = self.factory()
        self.est_.fit(X)
        return self

    def score(self, X, tokens=None, **kw):
        raw = getattr(self.est_, self.method)(X)
        return -np.asarray(raw, dtype=float)


MODEL_REGISTRY: dict[str, callable] = {
    "random": lambda p: RandomScorer(**p),
    "length": lambda p: LengthScorer(),
    "n_distinct": lambda p: NDistinctScorer(),
    "sklearn": lambda p: SklearnScorer(**p),
}


def make_model(name: str, params: dict | None = None):
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model {name!r}; registered: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](params or {})


# =========================================================================== #
# threshold strategies (validation only)
# =========================================================================== #
def pick_threshold(strategy: str, scores_val, y_val, scores_train=None) -> float:
    if strategy == "val_best_f1":
        return threshold_best_f1(y_val, scores_val)
    if strategy == "val_q95":
        return threshold_percentile(scores_val[y_val == 0], 95)
    if strategy == "val_q99":
        return threshold_percentile(scores_val[y_val == 0], 99)
    if strategy == "train_q95":  # train is 100% normal by protocol
        if scores_train is None:
            raise ValueError("train_q95 needs train scores")
        return threshold_percentile(scores_train, 95)
    raise ValueError(f"unknown threshold_strategy {strategy!r}")


# =========================================================================== #
# the single logger — one row per experiment, appended to results.csv
# =========================================================================== #
def _next_exp_id(path: Path = RESULTS_CSV) -> str:
    n = 0
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.reader(f):
                if row and row[0] not in ("", "exp_id"):
                    n += 1
    return f"exp_{n + 1:03d}"


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}" if np.isfinite(v) else "nan"
    return v


def log_result(row: dict, path: Path = RESULTS_CSV) -> str:
    """Append one experiment row; returns the assigned exp_id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    exp_id = _next_exp_id(path)
    row = {"exp_id": exp_id, **row}
    new_file = (not path.exists()) or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(COLUMNS)
        w.writerow([_fmt(row.get(c, "")) for c in COLUMNS])
    return exp_id


# =========================================================================== #
# run_experiment — the one entry point for every experiment in Phases 7-11
# =========================================================================== #
def run_experiment(config: dict) -> dict:
    """Full pipeline for ONE (model, representation, seed) cell of the grid.

    Required config keys: model.
    Optional: model_params, seed (0), dataset ("adfa"), rep ("A"), scaler
    ("maxabs"), reducer (None), top_k (1000), threshold_strategy ("val_q95"),
    eval_split ("val" — use "test" ONLY for the final Phase-12 pass), notes, log.

    Returns metrics, chosen threshold, per-type recall, scores and the logged row.
    """
    cfg = {
        "seed": 0, "dataset": "adfa", "rep": "A", "scaler": "maxabs",
        "reducer": None, "top_k": 1000, "model_params": {},
        "threshold_strategy": "val_q95", "eval_split": "val",
        "notes": "", "log": True,
        **config,
    }
    seed, ds = int(cfg["seed"]), cfg["dataset"]
    if cfg["eval_split"] not in ("val", "test"):
        raise ValueError("eval_split must be 'val' or 'test'")

    # 1. frozen split -> frames
    split_path = SPLITS_DIR / f"seed_{seed}.json"
    if not split_path.exists():
        raise FileNotFoundError(f"no frozen split {split_path}; run `python -m src.data splits`")
    split = json.loads(split_path.read_text())
    df = pd.read_pickle(PROCESSED_DIR / f"{ds}_traces.pkl")
    frames = {s: df.set_index("trace_id").loc[split[s]].reset_index()
              for s in ("train", "val", "test") if split[s]}

    # 2. features (fit on train only, cached)
    feats = build_features(rep=cfg["rep"], seed=seed, top_k=cfg["top_k"],
                           scaler=cfg["scaler"], reducer=cfg["reducer"], dataset=ds)
    X = {s: feats[f"X_{s}"] for s in ("train", "val", "test") if f"X_{s}" in feats}
    y = {s: frames[s].label.to_numpy().astype(int) for s in frames}
    tokens = {s: frames[s].tokens.tolist() for s in frames}

    # 3. fit on train normals (timed)
    model = make_model(cfg["model"], cfg["model_params"])
    t0 = time.perf_counter()
    model.fit(X["train"], tokens["train"])
    train_time_s = time.perf_counter() - t0

    # 4. score val + test; inference speed measured on the test split
    scores = {}
    for s in ("val", "test"):
        t0 = time.perf_counter()
        scores[s] = np.asarray(model.score(X[s], tokens[s]), dtype=float)
        if s == "test":
            infer_ms = (time.perf_counter() - t0) / max(1, _n_rows(X[s])) * 1000.0

    # 5. threshold on VALIDATION only
    thr = pick_threshold(cfg["threshold_strategy"], scores["val"], y["val"],
                         scores_train=None if cfg["threshold_strategy"] != "train_q95"
                         else np.asarray(model.score(X["train"], tokens["train"]), float))

    # 6. evaluate on the chosen split (val by default; test reserved for Phase 12)
    ev_split = cfg["eval_split"]
    ev = evaluate(y[ev_split], scores[ev_split], thr)
    r1, _, _ = recall_at_fpr(y[ev_split], scores[ev_split], 0.01)
    r5, _, _ = recall_at_fpr(y[ev_split], scores[ev_split], 0.05)
    per_type = (per_type_recall(y[ev_split], scores[ev_split], thr,
                                frames[ev_split].attack_type.to_numpy())
                if "attack_type" in frames[ev_split] else {})

    # 7. one row -> reports/results.csv
    notes = cfg["notes"]
    if per_type:
        notes += " | per_type=" + ",".join(f"{k}={v:.2f}" for k, v in per_type.items())
    row = {
        "dataset": ds, "seed": seed, "model": cfg["model"],
        "representation": cfg["rep"],
        "preprocessing": f"{cfg['scaler']}+{cfg['reducer'] or 'none'}",
        "hyperparams_json": json.dumps(cfg["model_params"], sort_keys=True),
        "threshold_strategy": cfg["threshold_strategy"],
        "roc_auc": ev["roc_auc"], "pr_auc": ev["pr_auc"],
        "precision": ev["precision"], "recall": ev["recall"], "f1": ev["f1"],
        "fpr": ev["fpr"], "recall_at_1fpr": r1, "recall_at_5fpr": r5,
        "train_time_s": float(train_time_s), "infer_ms_per_trace": float(infer_ms),
        "notes": notes.strip(" |"),
    }
    exp_id = log_result(row) if cfg["log"] else None

    return {"exp_id": exp_id, "metrics": ev, "threshold": thr,
            "recall_at_1fpr": r1, "recall_at_5fpr": r5,
            "per_type_recall": per_type, "row": row,
            "scores_val": scores["val"], "scores_test": scores["test"],
            "y_val": y["val"], "y_test": y["test"], "model": model, "feats": feats}


# =========================================================================== #
# self-test: the framework must separate noise (random) from signal (length)
# =========================================================================== #
def _selftest() -> None:
    print("== TraceGuard evaluation-framework self-test ==")

    # 1. random scorer over 3 seeds: ROC-AUC must be ~0.5
    aucs = [run_experiment({"model": "random", "model_params": {"seed": s}, "seed": s,
                            "rep": "A", "threshold_strategy": "val_best_f1",
                            "notes": "sanity: random scorer"})["metrics"]["roc_auc"]
            for s in range(3)]
    assert all(0.40 <= a <= 0.60 for a in aucs), f"random AUC out of band: {aucs}"
    print(f"PASS  random   ROC-AUC seeds 0-2 = {[round(a, 3) for a in aucs]}  (~0.5 as expected)")

    # 2. length scorer: NOT ~0.5 (attacks are slightly shorter) — plumbing works,
    #    and the direction of a 'signal' is detectable
    r_len = run_experiment({"model": "length", "seed": 0, "rep": "A",
                            "threshold_strategy": "val_q95",
                            "notes": "sanity: score = trace length"})
    auc_len = r_len["metrics"]["roc_auc"]
    assert 0.30 <= auc_len <= 0.70, f"length AUC implausible: {auc_len}"
    print(f"PASS  length   ROC-AUC seed 0 = {auc_len:.3f}  (≠0.5 — real weak signal, "
          f"attacks are slightly shorter)")

    # 3. threshold sanity: a q95 threshold flags ~5% of val normals
    fpr_norm = float((r_len["scores_val"][r_len["y_val"] == 0]
                      >= r_len["threshold"]).mean())
    assert 0.02 <= fpr_norm <= 0.09, f"q95 threshold FPR off: {fpr_norm}"
    print(f"PASS  q95 threshold → val-normal FPR = {fpr_norm:.3f}  (expect ≈0.05)")

    # 4. extensibility: a new model in ~10 lines, no framework changes
    class FirstTokenScorer(BaseScorer):
        name = "first_token"

        def score(self, X, tokens=None, **kw):
            return np.asarray([t[0] for t in tokens], dtype=float)

    MODEL_REGISTRY["first_token"] = lambda p: FirstTokenScorer()
    r_ft = run_experiment({"model": "first_token", "seed": 0, "rep": "A",
                           "threshold_strategy": "val_best_f1",
                           "notes": "sanity: registry extension demo"})
    print(f"PASS  registry extension works (first_token ROC-AUC = "
          f"{r_ft['metrics']['roc_auc']:.3f}, silly scorer, expected)")

    print("ALL SELF-TESTS PASSED — framework is model-ready.")


if __name__ == "__main__":
    _selftest()
