# Framework

This page documents the experiment/logging API implemented in `src/scoring.py`, `src/experiment.py` and `src/results.py`. All API details below are **[verified]** by reading those files.

## Sign convention and prediction rule

- Every scorer implements `fit(X_train) -> self` and `score(X) -> 1-D numpy array`; higher means more anomalous **[verified]**.
- Scorers that wrap sklearn methods expose a `sign` argument; the default is `-1` for `score_samples` / `decision_function`, which makes larger values more anomalous **[verified]**.
- A trace is predicted anomalous iff `score > threshold` (strict, not `>=`) **[verified]**.
- Thresholds are selected from validation scores only, using validation traces from the same view **[verified]**.

Executed strict-`>` example **[verified]**:

```python
from src.metrics import thresholded_metrics

result = thresholded_metrics(
    y_true=[0, 1, 1],
    scores=[0.2, 0.5, 0.8],
    threshold=0.5,
)
print(result)
```

```text
{'precision': 1.0, 'recall': 0.5, 'f1': 0.6666666666666666, 'fpr': 0.0}
```

## Adding a model to `MODEL_REGISTRY`

`MODEL_REGISTRY` maps a model name to `factory(seed, feature_names, **params)`; the factory must return an object with `fit` and `score` **[verified]**. Add one class and one registry entry:

```python
import numpy as np
from src.scoring import MODEL_REGISTRY

class MedianDistanceScorer:
    def fit(self, X):
        self.center_ = np.median(np.asarray(X), axis=0)
        return self

    def score(self, X):
        return np.linalg.norm(np.asarray(X) - self.center_, axis=1)

MODEL_REGISTRY["median_distance"] = (
    lambda seed, feature_names, **params: MedianDistanceScorer()
)
```

Executed example: representation A, `scaler="standard"`, seed 0, `final=False`, temporary results paths **[verified]**:

```text
rows: 6
novel val ROC-AUC: 0.6126
novel val PR-AUC: 0.4053
```

## Calling `run_experiment`

```python
run_experiment(config, final=False, results_path=None, per_type_path=None)
```

Required config keys **[verified]**: `exp_id`, `seed`, `representation`, `model`; `dataset` defaults to `adfa`, and `rep_opts`, `model_params` and `notes` default to empty.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from src.experiment import run_experiment

config = {
    "exp_id": "DOC_CONFIG",
    "dataset": "adfa",
    "seed": 0,
    "representation": "A",
    "rep_opts": {"scaler": "standard"},
    "model": "iforest",
    "model_params": {"n_estimators": 100, "max_samples": "auto"},
    "notes": "documentation example; final=False",
}
with TemporaryDirectory() as tmp:
    rows = run_experiment(config, final=False,
                          results_path=Path(tmp) / "results.csv",
                          per_type_path=Path(tmp) / "per_type.csv")
```

Executed output for the selected `novel` / `val` / `pct99` row **[verified]**:

```text
rows: 6
eval_set: val
view: novel
threshold_strategy: pct99
roc_auc: 0.518599
pr_auc: 0.275063
recall_at_1fpr: 0.000000
recall_at_5fpr: 0.026786
n_pos: 224 n_neg: 578
```

The runner fits on `X_train` only, scores validation, and returns one row per `(eval_set, view, threshold_strategy)` **[verified]**. With `final=False` it never calls `score(X_test)` and never uses test labels **[verified]**.

## Reading results

`reports/results.csv` has 24 columns **[verified]**:

```text
exp_id, dataset, seed, model, representation, preprocessing, hyperparams_json,
threshold_strategy, roc_auc, pr_auc, precision, recall, f1, fpr,
recall_at_1fpr, recall_at_5fpr, train_time_s, infer_ms_per_trace, notes,
eval_set, view, prevalence, n_pos, n_neg
```

`reports/results_per_type.csv` has 11 columns **[verified]**:

```text
exp_id, dataset, seed, model, representation, eval_set, view,
threshold_strategy, attack_type, n, recall
```

`load_results()` returns the 24-column DataFrame; the real file currently has 120 data rows **[verified]**.

Field meanings **[verified]**:

- `eval_set`: `val` for all Phase 7 runs; `test` exists only when `final=True`.
- `view`: `full` = all traces; `novel` = `~seen_in_train`; `noamb` = `~ambiguous`; `novel_noamb` = both.
- `threshold_strategy`: `pct95`/`pct99` from validation-normal percentiles; `f1best` maximizes validation F1.
- `preprocessing` and `hyperparams_json` are JSON of `rep_opts` and `model_params`.
- `infer_ms_per_trace` times model scoring only; feature extraction is excluded.

## Duplicate protection and `overwrite`

`log_rows` and `log_per_type` reject a batch if a key already exists or repeats inside the batch; they write nothing in that case **[verified]**. `log_rows` keys are `exp_id, dataset, seed, model, representation, preprocessing, hyperparams_json, eval_set, view, threshold_strategy`; per-type keys drop `preprocessing` and `hyperparams_json` and add `attack_type` **[verified]**.

With `overwrite=True`, old rows sharing a new key are removed before the new rows are written **[verified]**.

Executed temp-file example **[verified]**:

```text
duplicate raised: DuplicateResultError
rows before/after reject/after overwrite: 1 1 1
notes after overwrite: replacement
```

## `final=True` rule

- `final=True` additionally scores the test set, adds `noamb` and `novel_noamb`, and logs `test` rows **[verified]**.
- Phase 7 must never use `final=True`; it is reserved for the Phase 12 owner **[assumption: project policy supplied by the owner]**.
