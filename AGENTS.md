# TraceGuard: context for the coding agent

> Read this file first. It summarizes decisions and findings made so far, and the work plan for Phases 3 to 6.
> Also read `docs/SentiCode_project_phases.md` and `docs/SentiCode_mini_project_plan.md` (the original plan; the project was renamed TraceGuard, ignore the name difference).

## 1. Rules for the agent
1. **Never state a data fact without evidence.** Label claims as **verified** (computed from the data), **inferred**, or **assumption**. If unsure, write code that checks it.
2. **No leakage.** Fit vocabularies, scalers, IDF, SVD/PCA and models on the train split only. Choose hyperparameters and thresholds on validation only. Test is touched once per final model.
3. Do not change conventions below (seeds, split proportions, column names, results columns) without asking the user.
4. Put working code in `src/`; notebooks import from it. Run everything from the repo root (`python -m src.module`).
5. All experiments log to `reports/results.csv` through one function. Never edit results by hand.
6. Use seeds from `src.config.SEEDS` = [0, 1, 2, 3, 4]. Report mean ± std.
7. Always report PR-AUC and recall at fixed FPR, never accuracy alone.
8. Keep answers and code concise. Ask one question at a time when something is ambiguous.

## 2. Project in brief
- **Task:** detect anomalous Linux system-call traces (intrusion detection) with **classical ML only** (no deep learning).
- **Course:** ESI-SBA ML Mini Project (Dr. N. Dif). Team of 5. Brief requires an unsupervised / semi-supervised / weakly / self-supervised application, preprocessing with before/after visualizations, multiple training sessions, deployment, report, PPTX and notebooks.
- **Paradigms:** one-class/unsupervised models trained on normal data only (Isolation Forest, OCSVM, LOF, kNN, PCA reconstruction, GMM); sequence models by next-syscall prediction (Markov/n-gram, optional HMM; framed as self-supervised, count-based ones are strictly density estimation); semi-supervised experiment E10 (few labels: self-training, label spreading, supervised RF only as an upper-bound reference).
- **Datasets:** ADFA-LD (primary), HDFS from Loghub (secondary).
- **Experiments:** E1 leaderboard, E2 representation ablation, E3 scaling/reduction, E4 sequence order, E5 score aggregation, E6 thresholds, E7 training size, E8 unseen attack type, E9 cross-dataset HDFS, E10 few-label semi-supervised.
- **Representations:** A = relative syscall frequency vectors (+ log length, distinct count, UNK ratio); B = n-gram count vectors (n=2,3, top-K, length-normalized); C = raw integer sequences for Markov/HMM.
- **Deployment:** Streamlit app (later phase).

## 3. Repo layout
```
TraceGuard/
├── README.md, requirements.txt, AGENTS.md
├── data/        raw/ (never committed), processed/ (pickles, features; splits/*.json ARE committed), demo_samples/
├── notebooks/   NN_name.ipynb, one owner each, run top to bottom from repo root
├── src/         config.py, data.py, splits.py, features.py, models.py, scoring.py, metrics.py
├── models/      saved pipelines + config.json
├── app/         app.py (Streamlit)
├── reports/     figures/ (before_*.png, after_*.png at 200 dpi), results.csv, report.pdf, slides.pptx
└── docs/        drafts, plan documents
```
`src/config.py` holds: `ROOT, RAW_ADFA, PROCESSED, SPLITS_DIR, FIGURES, RESULTS_CSV, SEEDS, RESULTS_COLUMNS`.

`RESULTS_COLUMNS`: exp_id, dataset, seed, model, representation, preprocessing, hyperparams_json, threshold_strategy, roc_auc, pr_auc, precision, recall, f1, fpr, recall_at_1fpr, recall_at_5fpr, train_time_s, infer_ms_per_trace, notes.

## 4. Current code state
- `src/data.py`: `load_trace(path)`, `load_adfa(root=RAW_ADFA)` returns a DataFrame with columns `trace_id, tokens (list[int]), length, label (0 normal / 1 attack), attack_type, source_folder, key (= tuple(tokens)), ambiguous (bool)`. `python -m src.data` writes `data/processed/adfa_traces.pkl`. Rows are in sorted path order (required for reproducible splits).
- `src/splits.py` (Phase 3, written, awaiting the user's run output): `make_split(df, seed)`, `save_splits`, `load_split`, `check_split`, `split_summary`, `seen_in_train`, `official_split`, `loo_split` (E8), `few_label_split` (E10). Splits are positional indices into the DataFrame, stored in `data/processed/splits/seed_{k}.json` with a hash of row order. Parts: `train_raw` (before dedup), `train` (deduplicated), `val`, `test`.
- `notebooks/01_eda_before.ipynb`: done. Figures in `reports/figures/before_*.png`.
- HDFS loader: not written yet (another member's job).

## 5. Verified facts about ADFA-LD (from the user's outputs)
- 833 (Training_Data_Master) + 4372 (Validation_Data_Master) = 5205 normal; 746 attacks; no empty files.
- Attack types: Hydra_SSH 176, Hydra_FTP 162, Java_Meterpreter 124, Web_Shell 118, Adduser 91, Meterpreter 75. Attacks are 12.5% of the pool (about 1:7).
- Vocabulary: 175 distinct syscalls; 85 appear only in normal traces; only ID 173 appears only in attacks, and it occurs in exactly 1 trace (Java_Meterpreter). So `UNK` is insurance, not a strong signal. The real risk is rare normal syscalls absent from train.
- Duplicates: 2083 of 5205 normal traces (40%) are exact duplicates vs. 14 of 746 attacks. One normal trace of length 343 appears **968 times** (18.6% of normal); next most repeated: 40, 38, 36, 28. This causes the length-histogram spike and the normal median length of 343 (misleading).
- Label conflicts: two sequences occur in both classes (length 180: 1 normal and 5 attack copies across 4 attack types; length 77: 1 normal and 1 Web_Shell). So **6 attack traces (0.8%) are identical to normal traces**. They are flagged by `ambiguous`; no detector can catch them.
- Length is a weak signal: overlapping distributions; only Hydra_FTP and Hydra_SSH are visibly shorter (medians about 196 and 160).
- Frequency profiles: ID 168 is about 0.25 of calls in Adduser, Web_Shell and Meterpreter vs. about 0.04 in normal; 265 elevated in Adduser, Meterpreter, Java_Meterpreter; 78 marks Java_Meterpreter. **Hydra_FTP and Hydra_SSH are closest to normal**, so expect them to be hard for frequency features (n-grams and Markov should matter more). My earlier claim that Hydra is "easy because repetitive" was wrong.
- Syscall numbering is **x86 32-bit (i386)**: verified for IDs 3 read, 5 open, 6 close, 168 poll, 173 rt_sigreturn, 192 mmap2, 195 stat64, 265 clock_gettime (from `syscall_32.tbl`). It is NOT x86_64 (filippo.io table) and NOT asm-generic `unistd.h`. The other IDs are assumed to follow the same table (unchecked). Do not show syscall names until the mapping is loaded from `data/syscall_32.tbl`.

## 5b. Phase 4 findings
- Unscaled representation A is dominated by n_distinct (variance 139 vs. 0.89 for log_length and about 0.02 for frequency columns), not by log_length. Scale before any distance/kernel model.
- The 500-component cap is hit by B3 k=2000 with standard scaling at the 99% target.

## 5c. Phase 5 findings (seed 0, verified from `notebooks/02b_eda_after.ipynb`)
- Transition probabilities are normalized over all next syscalls (max 0.746, P(192|197)).
- B2 SVD-50 nearest-train distance medians: novel normals 0.0031, attacks 0.0142; Hydra_FTP/SSH are far (0.091/0.065), Adduser/Meterpreter/Web_Shell are at normal level (Web_Shell has a heavy tail: median 0.00250, p95 0.25404).
- 2 of 224 val attacks coincide with train normals in this space (distance <= 1e-9).
- n_distinct <= 10 holds for 64.7% of val attacks (145/224) and 26.3% of novel val normals (152/578), so -n_distinct is a mandatory baseline with a high false-alarm floor.
- n_distinct shows local spikes at 10, 16 and 26 in train (counts 97, 108, 104; next-integer counts 60, 66, 47).
- Near-duplicates are not an issue (one group of 60 in train).

## 6. Assumptions ledger (status as of now)
| Item | Status |
|---|---|
| Attack-type descriptions (Hydra, Adduser, Web_Shell, Meterpreter) | from memory, unverified; check Creech & Hu papers |
| OS/architecture of data collection | unknown; i386 numbering is verified only through the 8 IDs above |
| Split proportions 60/20/20 normal, 30/70 attacks | design choice from the plan |
| Dedupe train only, after splitting | design choice from the plan |
| Test normals contain exact copies of train traces | inferred from the 968x trace; `seen_in_train` measures it |
| Ambiguous traces stay in val/test, never in E10 labeled sets | design decision |
| E10 "matching normal labels" = same fraction of val normals | my interpretation; plan is silent |
| 1% of val attacks is about 2 traces | arithmetic; expect extremely noisy results |
| E10 labeled attacks come from validation attacks (phase doc), not from train | follows phase doc; plan sec. 3.3 is looser |
| Expected sizes: normal 3123/1041/1041; attacks about 224 val / 522 test | arithmetic, verify against `python -m src.splits` output |

## 7. Work plan for the user's part (Phases 3 to 6)
The user owns the foundation (everyone else depends on it). Do the phases in order; each ends with a "done when" test.

### Phase 3: splitting protocol (code written)
- Run `python -m src.splits`, confirm all checks pass and sizes match section 6; commit `data/processed/splits/seed_*.json`.
- Review the printed `seen_in_train` numbers and the train dedup count; record them for the report.
- **Done when:** `make_split(df, 0)` returns identical indices on every machine and `check_split` passes for seeds 0 to 4.

### Phase 4: preprocessing and features (`src/features.py`, notebook `02_preprocessing.ipynb`)
1. **Vocabulary** from `train` (deduplicated) tokens only. Reserve `UNK` (id 0); map unseen tokens to it; compute the per-trace UNK ratio.
2. **Representation A:** relative frequency vector of size |V|; optional IDF (fit on train); extras `log(length)`, number of distinct syscalls, UNK ratio.
3. **Representation B:** n-gram counts for n = 2 and 3 (CountVectorizer on space-joined tokens, or manual), top-K by train frequency, K in {500, 1000, 2000} (or HashingVectorizer); normalize by trace length. Keep sparse matrices.
4. **Representation C:** integer sequences with UNK mapping; helper inputs for Markov orders k in {1, 2, 3, 5}.
5. **Scaling/reduction wrappers:** StandardScaler / MaxAbsScaler (MaxAbs for sparse), TruncatedSVD / PCA with variance targets 90/95/99%, VarianceThreshold. All fitted on train only.
6. Wrap in sklearn `Pipeline` / `ColumnTransformer` objects so the same code is reused by the Streamlit app (no duplicated logic).
7. API: `build_features(rep, seed, **opts)` returns train/val/test matrices and labels; cache to `data/processed/features_{rep}_{seed}.npz` (not committed).
8. Tests: fit on train, transform val/test, check shapes, no NaNs, no val/test statistics used in any `fit`.
- **Done when:** `build_features(rep="B2", seed=0)` runs without leakage and the tests pass.

### Phase 5: EDA after preprocessing (notebook, figures `reports/figures/after_*.png`)
- Before vs. after scaling histograms of a few features; sparsity (% zeros) per representation; PCA explained-variance curve (A and B).
- 2D PCA, t-SNE, UMAP of train normal + test normal + test attacks, colored by class and by attack type.
- Nearest-neighbor distance distributions (normal vs. attack); transition-probability heatmap (top syscalls).
- 3 to 5 observations with real numbers: is there visible separation, which attack types overlap normal (expect Hydra).
- **Done when:** every preprocessing step in the report has a matching before and after figure.

### Phase 6: evaluation framework (`src/metrics.py`, `src/scoring.py`)
- Convention: every model exposes `fit(X_train)` and `score(X)` where **higher = more anomalous** (flip signs for sklearn: `-score_samples`, `-decision_function`).
- `metrics`: ROC-AUC, PR-AUC (average precision), precision, recall, F1, FPR at a threshold, recall at 1% and 5% FPR, per-attack-type recall, training time, inference ms per trace.
- Report every metric on (a) the full test set, (b) the test set without exact copies of train traces (`seen_in_train`), (c) excluding `ambiguous` traces. Report the counts.
- Thresholds: `threshold_percentile(normal_val_scores, q)` for q in {95, 99}; `threshold_best_f1(val_scores, val_labels)`.
- `log_result(...)` appends one row to `reports/results.csv` using `RESULTS_COLUMNS`.
- `run_experiment(config)`: load split, build features, fit on train, score val/test, pick threshold on val, compute metrics, log. Config holds representation, model, hyperparameters and threshold strategy (not hardcoded in code).
- Tests: a trivial scorer (score = length) and a random scorer; random must give ROC-AUC near 0.5 (check over seeds); a new model must be addable in about 10 lines.
- **Done when:** a new model appears in `results.csv` with no extra code.

## 8. Open questions to settle with the user
- Policy for ambiguous traces in headline metrics (current decision: keep in val/test, report with and without).
- Whether to add a 20% few-label level for E10 (1% gives about 2 attacks).
- Who writes the HDFS loader and when.
- Verify the attack-type descriptions and collection platform in the Creech & Hu papers before citing.

Score ties distort recall_at_fpr and percentile thresholds for integer-valued scorers (neg_n_distinct: realized FPR 0.043 / 0.007 at pct95 / pct99). Thresholds are evaluated on the same val normals they were set on (in-sample).

## 9. Docs
- `docs/FRAMEWORK.md`: scorer contract, `MODEL_REGISTRY`, `run_experiment`, result columns, duplicate protection, `final=True` rule. Examples were executed; their outputs are pasted.
- `docs/DATA_AND_SPLITS.md`: split protocol, per-seed sizes/dedup/vocabulary, prevalence, `seen_in_train`, `novel`, ambiguous counts, split helpers.
- `docs/FEATURES.md`: `build_features` API, representations, options, scaling/reduction, cache names, 500-component cap and traps.
- `docs/FINDINGS.md`: verified EDA, Phase 5 findings, E0 baseline table, caveats.
- Docs are hand-off documentation, not code. Keep labels `[verified]`, `[inferred]`, `[assumption]`; do not alter code or results to make an example pass.
