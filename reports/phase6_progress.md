# Phase 6 Progress: Evaluation Framework and Baselines

## Status

Phase 6 steps 1 and 2 are complete. No final model leaderboard or final test evaluation has been run yet.

## Working conventions

- Anomaly score: higher means more anomalous.
- Prediction rule: anomalous iff `score > threshold` (strict).
- Models and feature transformations are fitted on `train` only.
- Thresholds are selected on validation only, using validation traces from the same evaluation view.
- With `final=False`, `X_test` is never scored and test labels are never used.
- No hyperparameter tuning was performed.
- Results are written through `src.results`, never edited by hand.

## Step 1: Metrics, thresholds and result logging

### Config changes

`src/config.py` now defines:

- `RESULTS_PER_TYPE_CSV = ROOT / "reports" / "results_per_type.csv"`
- `THRESHOLD_STRATEGIES = ["pct95", "pct99", "f1best"]`
- The following columns appended to the end of `RESULTS_COLUMNS`:
  `eval_set`, `view`, `prevalence`, `n_pos`, `n_neg`

`reports/results.csv` was rewritten programmatically from `RESULTS_COLUMNS` and now has 24 columns.

`.gitattributes` contains:

```text
reports/results.csv merge=union
reports/results_per_type.csv merge=union
```

### Metrics API

`src/metrics.py` provides:

- `make_views(seen_in_train, ambiguous)`
  - `full`
  - `novel` = `~seen_in_train`
  - `noamb` = `~ambiguous`
  - `novel_noamb` = both
- `recall_at_fpr(y_true, scores, target_fpr)`
- `basic_metrics(y_true, scores)`
  - ROC-AUC
  - PR-AUC
  - prevalence
  - positive and negative counts
  - recall at 1% FPR
  - recall at 5% FPR
- `threshold_percentile(normal_scores, q)`
- `threshold_best_f1(y_true, scores)`
- `thresholded_metrics(y_true, scores, threshold)`
  - precision
  - recall
  - F1
  - FPR
- `per_type_recall(attack_type, y_true, scores, threshold)`

Single-class inputs return `NaN` for undefined ranking metrics and emit a warning instead of crashing.

### Result logging API

`src/results.py` provides:

- `log_rows(rows, path=RESULTS_CSV)`
- `log_per_type(rows, path=RESULTS_PER_TYPE_CSV)`
- `load_results(path=RESULTS_CSV)`

`log_rows` writes columns in `RESULTS_COLUMNS` order, fills missing keys with empty strings and rejects unknown keys. `log_per_type` uses:

```text
exp_id, dataset, seed, model, representation, eval_set, view,
threshold_strategy, attack_type, n, recall
```

### Verification

```text
$ python -m src.metrics
all metrics checks passed
```

## Step 2: Scorers, experiment runner and baselines

### Scoring interface

`src/scoring.py` defines the common interface:

- `fit(X_train) -> self`
- `score(X) -> 1-D numpy array`, higher means more anomalous

Implemented scorers:

- `RandomScorer(seed)`
- `ColumnScorer(feature_name, sign, feature_names)`
- `SklearnScorer(estimator, method, sign=-1)`

Registered models:

- `random`
- `length` (`log_length`, sign `+1`)
- `neg_n_distinct` (`n_distinct`, sign `-1`)
- `unseen_ngram_ratio` (`unseen_ngram_ratio`, sign `+1`)
- `iforest` (`IsolationForest.score_samples`, sign `-1`)

Adding another model requires one new registry entry.

### Experiment runner

`src/experiment.py` provides:

```python
run_experiment(config, final=False, results_path=None, per_type_path=None)
```

The runner:

1. Builds features with `build_features(representation, seed, **rep_opts)`.
2. Creates the scorer from `MODEL_REGISTRY`.
3. Times fitting on `X_train` only.
4. Scores validation.
5. Scores test only when `final=True`.
6. Selects thresholds on validation only for each view:
   - `pct95`
   - `pct99`
   - `f1best`
7. Logs one row per `(eval_set, view, threshold_strategy)`.
8. Logs per-attack-type recall rows separately.
9. Returns the logged row dictionaries.

Views:

- `final=False`: `full`, `novel`
- `final=True`: `full`, `novel`, `noamb`, `novel_noamb`

Row count per run:

- `final=False`: 6 rows
- `final=True`: 24 rows

Timing notes:

- `train_time_s` covers model fitting only.
- `infer_ms_per_trace` covers model scoring only; feature extraction is excluded.
- Validation rows using `f1best` are marked with `in-sample threshold`.

### Leakage and determinism checks

`python -m src.experiment` verifies:

- Random scorer over seeds 0 to 4:
  - mean validation ROC-AUC in `[0.47, 0.53]`
  - each ROC-AUC in `[0.42, 0.58]`
  - mean absolute difference between PR-AUC and prevalence `< 0.05`
- Spy scorer:
  - fit receives exactly the training row count
  - with `final=False`, the only score call receives validation rows
  - no test rows are logged with `final=False`
  - with `final=True`, test rows are scored and logged
- Replacing `y_test` with random labels does not change validation-selected thresholds
- Repeating the same configuration produces identical rows except timings
- `iforest` runs on representation A with standard scaling
- Logged rows have exactly `RESULTS_COLUMNS`
- Numeric columns contain no NaN where both classes are present

Self-test output:

```text
random_0: 6 rows
random_1: 6 rows
random_2: 6 rows
random_3: 6 rows
random_4: 6 rows
spy_val: 6 rows
spy_test: 24 rows
threshold_orig: 24 rows
threshold_random: 24 rows
deterministic_a: 6 rows
deterministic_b: 6 rows
iforest: 6 rows
all experiment checks passed
```

### Baselines

`python -m src.run_baselines` runs experiment `E0` for seeds 0 to 4 with `final=False` and writes to the real `reports/results.csv`.

Configuration:

| Model | Representation | Notes |
|---|---|---|
| `random` | A | baseline; direction fixed in advance |
| `length` | A | baseline; direction fixed in advance |
| `neg_n_distinct` | A | baseline; direction chosen after EDA |
| `unseen_ngram_ratio` | B2, `top_k=1000`, `add_unseen_ratio=True` | baseline; direction fixed in advance |

Validation summary, `threshold_strategy=pct99`, mean ± std over 5 seeds:

| Model | View | ROC-AUC | PR-AUC | Recall@1%FPR | Recall@5%FPR | Prevalence | n_pos | n_neg |
|---|---|---|---|---|---|---|---|---|
| random | full | 0.5102 ± 0.0085 | 0.1923 ± 0.0071 | 0.0125 ± 0.0049 | 0.0705 ± 0.0143 | 0.1771 ± 0.0000 | 224.0 ± 0.0 | 1041.0 ± 0.0 |
| random | novel | 0.5097 ± 0.0105 | 0.2983 ± 0.0082 | 0.0135 ± 0.0064 | 0.0727 ± 0.0147 | 0.2752 ± 0.0052 | 222.8 ± 0.8 | 587.0 ± 15.0 |
| length | full | 0.4798 ± 0.0211 | 0.1733 ± 0.0083 | 0.0027 ± 0.0040 | 0.0250 ± 0.0040 | 0.1771 ± 0.0000 | 224.0 ± 0.0 | 1041.0 ± 0.0 |
| length | novel | 0.4385 ± 0.0256 | 0.2370 ± 0.0087 | 0.0000 ± 0.0000 | 0.0135 ± 0.0055 | 0.2752 ± 0.0052 | 222.8 ± 0.8 | 587.0 ± 15.0 |
| neg_n_distinct | full | 0.8074 ± 0.0094 | 0.4236 ± 0.0158 | 0.0018 ± 0.0024 | 0.1955 ± 0.0287 | 0.1771 ± 0.0000 | 224.0 ± 0.0 | 1041.0 ± 0.0 |
| neg_n_distinct | novel | 0.7386 ± 0.0207 | 0.4745 ± 0.0242 | 0.0036 ± 0.0037 | 0.0745 ± 0.0593 | 0.2752 ± 0.0052 | 222.8 ± 0.8 | 587.0 ± 15.0 |
| unseen_ngram_ratio | full | 0.6135 ± 0.0149 | 0.3541 ± 0.0299 | 0.1509 ± 0.0399 | 0.2759 ± 0.0324 | 0.1771 ± 0.0000 | 224.0 ± 0.0 | 1041.0 ± 0.0 |
| unseen_ngram_ratio | novel | 0.5859 ± 0.0160 | 0.4235 ± 0.0293 | 0.1194 ± 0.0311 | 0.2334 ± 0.0273 | 0.2752 ± 0.0052 | 222.8 ± 0.8 | 587.0 ± 15.0 |

Observed from this table:

- The random baseline is close to chance on both views.
- `neg_n_distinct` has the highest ROC-AUC and PR-AUC among these baselines.
- `unseen_ngram_ratio` has the highest recall at 1% FPR and 5% FPR among these baselines.
- These are baseline reference numbers only; no tuning was performed.

### Output files after the baseline run

- `reports/results.csv`: header plus 120 `E0` rows (121 lines total)
- `reports/results_per_type.csv`: header plus 720 rows (721 lines total)

## Files created or changed in Phase 6

### Created

- `src/metrics.py`
- `src/results.py`
- `src/scoring.py`
- `src/experiment.py`
- `src/run_baselines.py`
- `.gitattributes`
- `reports/results_per_type.csv`
- `reports/phase6_step2_output.md`
- `reports/phase6_progress.md` (this document)

### Changed

- `src/config.py`
- `reports/results.csv`

No changes were made to `src/data.py`, `src/splits.py` or `src/features.py`. No commit was made.

## Repro commands

```bash
python -m src.metrics
python -m src.experiment
python -m src.run_baselines
```

## Not yet done

- Full Phase 6 model leaderboard beyond the four baselines
- Final test evaluation with `final=True`
- Remaining Phase 6 experiments and report integration
