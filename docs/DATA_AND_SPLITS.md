# Data and Splits

Factual values on this page are **[verified]** from `data/processed/adfa_traces.pkl`, the committed `data/processed/splits/seed_*.json` files, or `src/splits.py`; inferences are labeled.

## Split protocol

- `make_split(df, seed)` uses `numpy.random.RandomState(seed)` **[verified]**.
- Normals are split 60% / 20% / 20% into `train_raw`, `val`, `test` **[verified]**.
- Each attack type is split 30% / 70% into `val` / `test`, stratified by type **[verified]**.
- `train_raw` is before deduplication; `train` is deduplicated; `val` and `test` keep duplicates **[verified]**.
- Splits store positional row indices plus `seed` and a `df_hash` of the row order **[verified]**.
- `load_split` refuses to load if `df_hash` differs from the current DataFrame **[verified]**.

## Sizes per seed

| seed | train_raw | train (dedup) | removed | val | test | train vocab |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3123 | 2003 | 1120 | 1265 | 1563 | 169 |
| 1 | 3123 | 2034 | 1089 | 1265 | 1563 | 168 |
| 2 | 3123 | 1994 | 1129 | 1265 | 1563 | 170 |
| 3 | 3123 | 1987 | 1136 | 1265 | 1563 | 167 |
| 4 | 3123 | 2009 | 1114 | 1265 | 1563 | 172 |

`val` contains 1041 normals + 224 attacks; `test` contains 1041 normals + 522 attacks for every seed **[verified]**.

## Prevalence

| split | normal | attack | prevalence |
|---|---:|---:|---:|
| `val` | 1041 | 224 | 0.177075 |
| `test` | 1041 | 522 | 0.333973 |

Prevalence is identical across seeds 0–4 **[verified]**.

## `seen_in_train` and the `novel` view

`seen_in_train(df, sp, part)` returns `True` where a val/test trace has an exact token-sequence copy in deduplicated `train` **[verified]**. The `novel` view is `~seen_in_train` **[verified]**.

| seed | val seen normal | val seen attack | val seen total | test seen normal | test seen attack | test seen total |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 463/1041 | 0/224 | 463/1265 | 449/1041 | 5/522 | 454/1563 |
| 1 | 454/1041 | 1/224 | 455/1265 | 476/1041 | 5/522 | 481/1563 |
| 2 | 439/1041 | 2/224 | 441/1265 | 476/1041 | 3/522 | 479/1563 |
| 3 | 440/1041 | 1/224 | 441/1265 | 454/1041 | 5/522 | 459/1563 |
| 4 | 474/1041 | 2/224 | 476/1265 | 462/1041 | 3/522 | 465/1563 |

The `full` view includes exact copies of training traces; `novel` removes them **[verified]**.

## Ambiguous traces

`ambiguous` marks traces whose full sequence occurs in both classes **[verified]**. Ambiguous traces remain in val/test and are never revealed in E10 labeled sets **[verified]**.

| seed | train_raw | train | val | test |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 1 | 6 |
| 1 | 2 | 2 | 1 | 5 |
| 2 | 1 | 1 | 2 | 5 |
| 3 | 2 | 2 | 1 | 5 |
| 4 | 1 | 1 | 3 | 4 |

## Per-seed vocabulary

The vocabulary is fitted on deduplicated `train` tokens for each seed; id `0` is reserved for `UNK` **[verified]**. Vocabulary sizes are `169, 168, 170, 167, 172` for seeds 0–4 **[verified]**.

Vocabulary, n-gram set, scaler, reducer and model are fitted per seed **[verified]**; matrices from different seeds are therefore not interchangeable **[inferred]**.

## Split helpers

| Helper | Behavior |
|---|---|
| `make_split(df, seed)` | Builds positional indices for `train_raw`, `train`, `val`, `test` |
| `save_splits(df, seeds=SEEDS)` | Writes `data/processed/splits/seed_{k}.json` |
| `load_split(df, seed)` | Loads one seed and verifies `df_hash` |
| `check_split(df, sp)` | Asserts no overlap, no attacks in train, no train duplicates, all attack types in val/test |
| `split_summary(df, sp)` | Table of attack types per part plus ambiguous counts |
| `seen_in_train(df, sp, part)` | Boolean exact-copy mask for a val/test part |
| `official_split(df)` | Dataset's own train/test folders; sanity check only, no validation |
| `loo_split(df, sp, held_out)` | E8: moves one attack type from val to test |
| `few_label_split(df, sp, frac, seed)` | E10: reveals nested fractions of val normals and attacks; never ambiguous traces |

All helper behaviors are **[verified]** from `src/splits.py`.
