# Phase 6 Step 2 Output

## Self-test output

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

## run_baselines output

```text
E0 baseline summary (validation, pct99)
mean ± std over seeds
model              view              roc_auc             pr_auc       recall@1%FPR       recall@5%FPR         prevalence         n_pos         n_neg
random             full      0.5102 ± 0.0085    0.1923 ± 0.0071    0.0125 ± 0.0049    0.0705 ± 0.0143    0.1771 ± 0.0000   224.0 ± 0.0  1041.0 ± 0.0
random             novel     0.5097 ± 0.0105    0.2983 ± 0.0082    0.0135 ± 0.0064    0.0727 ± 0.0147    0.2752 ± 0.0052   222.8 ± 0.8  587.0 ± 15.0
length             full      0.4798 ± 0.0211    0.1733 ± 0.0083    0.0027 ± 0.0040    0.0250 ± 0.0040    0.1771 ± 0.0000   224.0 ± 0.0  1041.0 ± 0.0
length             novel     0.4385 ± 0.0256    0.2370 ± 0.0087    0.0000 ± 0.0000    0.0135 ± 0.0055    0.2752 ± 0.0052   222.8 ± 0.8  587.0 ± 15.0
neg_n_distinct     full      0.8074 ± 0.0094    0.4236 ± 0.0158    0.0018 ± 0.0024    0.1955 ± 0.0287    0.1771 ± 0.0000   224.0 ± 0.0  1041.0 ± 0.0
neg_n_distinct     novel     0.7386 ± 0.0207    0.4745 ± 0.0242    0.0036 ± 0.0037    0.0745 ± 0.0593    0.2752 ± 0.0052   222.8 ± 0.8  587.0 ± 15.0
unseen_ngram_ratio full      0.6135 ± 0.0149    0.3541 ± 0.0299    0.1509 ± 0.0399    0.2759 ± 0.0324    0.1771 ± 0.0000   224.0 ± 0.0  1041.0 ± 0.0
unseen_ngram_ratio novel     0.5859 ± 0.0160    0.4235 ± 0.0293    0.1194 ± 0.0311    0.2334 ± 0.0273    0.2752 ± 0.0052   222.8 ± 0.8  587.0 ± 15.0
```

## Created

- `src/scoring.py`
- `src/experiment.py`
- `src/run_baselines.py`
- `reports/results_per_type.csv`

## Changed

- `reports/results.csv` (120 E0 rows appended)

Previously uncommitted step 1 files remain: `.gitattributes`, `src/config.py`, `src/metrics.py`, `src/results.py`. No commit made.
