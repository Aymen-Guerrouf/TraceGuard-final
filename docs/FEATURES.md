# Features

All API details on this page are **[verified]** from `src/features.py`; numeric results are **[verified]** from the Phase 4/5 outputs.

## Entry point

```python
build_features(rep, seed, df=None, **opts)
```

`rep` must be one of `A`, `B2`, `B3`, `AB2`, `AB3`, `C` **[verified]**. If `df` is `None`, it reads `data/processed/adfa_traces.pkl` **[verified]**.

Returned dict keys **[verified]**:

```text
X_train, X_val, X_test,
y_val, y_test,
attack_type_val, attack_type_test,
ambiguous_val, ambiguous_test,
seen_in_train_val, seen_in_train_test,
feature_names, transformer
```

## Representations

| Rep | Construction | Data type |
|---|---|---|
| `A` | Relative syscall frequencies + `log_length`, `n_distinct`, `unk_ratio` | dense |
| `B2` | Top-K contiguous 2-gram counts, length-normalized, optional `unseen_ngram_ratio` | CSR sparse |
| `B3` | Top-K contiguous 3-gram counts, length-normalized, optional `unseen_ngram_ratio` | CSR sparse |
| `AB2` | `A` columns followed by `B2` columns | CSR sparse |
| `AB3` | `A` columns followed by `B3` columns | CSR sparse |
| `C` | Raw integer syscall sequences with `UNK=0`; not cached | list of arrays |

All representations above are **[verified]**. `A` frequency columns plus `unk_ratio` sum to 1 per non-empty trace **[verified]**.

## Options and defaults

| Option | Default | Applies to | Meaning |
|---|---:|---|---|
| `scaler` | `"none"` | A/B2/B3/AB2/AB3 | `none`, `standard`, `maxabs` |
| `reduction` | `"none"` | A/B2/B3/AB2/AB3 | `none`, `svd`, `pca` |
| `variance` | `0.95` | reduction | Target explained variance |
| `top_k` | `1000` | B2/B3/AB2/AB3 | Number of retained n-grams |
| `add_unseen_ratio` | `False` | B2/B3/AB2/AB3 | Append `unseen_ngram_ratio` |
| `max_components` | `500` | reduction | Component cap |
| `idf` | `False` | A / AB vectorizer | Optional IDF weighting |

Defaults and scope are **[verified]**.

## Scaling and reduction

- `standard` uses `StandardScaler(with_mean=False)` for sparse input, so sparse matrices stay sparse **[verified]**.
- `maxabs` uses `MaxAbsScaler` **[verified]**.
- `svd` uses `TruncatedSVD(random_state=seed)` and works for dense or sparse input **[verified]**.
- `pca` uses `PCA(random_state=seed)` and raises `ValueError` for sparse input; PCA is dense-only **[verified]**.
- The pipeline always includes `VarianceThreshold(0.0)` **[verified]**.
- The reducer picks the smallest `k` reaching the variance target, capped at `max(1, min(n_features - 1, max_components))` **[verified]**.

The cap is 500 for B/AB matrices with more than 501 features; for `A` it is `n_features - 1` **[verified]**. If the target is not reached, `VarianceTargetReducer` emits a warning:

```text
<name>: variance target <variance> not reached (cap <max_k> components, reached <value>)
```

Example: `B3 top_k=2000` with standard scaling reaches cumulative variance `0.9380` at the 500-component cap, so the 95% and 99% targets are not reached **[verified]**. `B2 top_k=1000` with standard scaling reaches `0.9803` at the cap; 99% is not reached **[verified]**.

## Caching

For non-`C` representations, `build_features` writes:

- `data/processed/features_{tag}_{seed}.npz`
- `data/processed/features_{tag}_{seed}.json`

Tag forms **[verified]**:

```text
pipeline: features_<rep>[_k<top_k>][_u1]_s<scaler>_r<reduction>[_v<pct>]_<seed>
examples: features_A_sstandard_rnone_0
          features_B2_k1000_snone_rsvd_v95_0
A only:   features_A_<seed>
B/AB:     features_<rep>_k<top_k>[_u1]_<seed>
C:        no cache
```

The `.json` stores `n_train`, `n_val`, `n_test` and `options` **[verified]**. Sparse caches store one vertically stacked CSR matrix; dense caches store `X_train`, `X_val`, `X_test`, `y_val`, `y_test` **[verified]**.

## Known traps

- Unscaled `A` is dominated by `n_distinct`: variance `139` versus `0.89` for `log_length` and about `0.02` for frequency columns **[verified]**.
- Scale before distance/kernel models on `A` **[verified]**.
- PCA reduction is dense-only; use SVD for B/AB **[verified]**.
- `B3 top_k=2000` with standard scaling does not reach 95% at the 500-component cap (`0.9380`) **[verified]**.
- `B2 top_k=1000` with standard scaling does not reach 99% at the cap (`0.9803`) **[verified]**.
- The 500-component cap is hit by `B3 k=2000` with standard scaling at the 99% target **[verified]**.
- `C` is not cached and is intended for sequence models, not the dense/sparse pipelines **[verified]**.
