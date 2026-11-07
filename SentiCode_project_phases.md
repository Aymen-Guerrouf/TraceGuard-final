# SentiCode — Project Phases (Step by Step)
### Classical ML anomaly detection on system-call traces — ESI-SBA ML Mini Project (Dr. N. Dif)

How to use this document: work through the phases in order. Each phase has **goal → steps → outputs → done when**. Tick the boxes. Owners (A/B/C/D) follow the team split in `SentiCode_mini_project_plan.md`:

- **A** = data and EDA, **B** = features and one-class models, **C** = sequence and semi-supervised models, **D** = evaluation, report, slides.

Timeline assumes about 7 weeks; shift it to your semester end date.

| Phase | Name | Week |
|---|---|---|
| 0 | Setup and confirmation | 1 |
| 1 | Data acquisition | 1 |
| 2 | EDA before preprocessing | 1 |
| 3 | Splitting protocol | 1–2 |
| 4 | Preprocessing and feature engineering | 2 |
| 5 | EDA after preprocessing | 2 |
| 6 | Evaluation framework | 2–3 |
| 7 | One-class and unsupervised models | 3 |
| 8 | Sequence models (n-gram / Markov / HMM) | 4 |
| 9 | Ablations and threshold study | 4–5 |
| 10 | Semi-supervised experiments | 5 |
| 11 | Second dataset (HDFS) | 5 |
| 12 | Model selection and final test | 5–6 |
| 13 | Explainability | 6 |
| 14 | Deployment | 6 |
| 15 | Report | 6–7 |
| 16 | Presentation and demo preparation | 7 |
| 17 | Submission and final checks | 7 |

---

## Phase 0 — Setup and confirmation (Week 1, all)

**Goal:** agree on scope, remove the biggest risk (professor's acceptance), set up the workspace.

- [ ] Email Dr. Dif (n.dif@esi-sba.dz) with 3 lines: topic (anomaly detection in system-call traces), paradigm (semi-supervised: one-class on normal data + few-label self-training), datasets (ADFA-LD + HDFS). Ask if this fits "unsupervised / semi-supervised / weakly / self-supervised".
- [ ] Decide the Moodle uploader and the final project name (SentiCode or another).
- [ ] Create a shared Git repository with the structure from the plan (`data/`, `notebooks/`, `src/`, `models/`, `app/`, `reports/`).
- [ ] Add a `.gitignore` (raw data, large models, `__pycache__`, `.ipynb_checkpoints`).
- [ ] Create a shared environment: Python 3.10+, `requirements.txt` with: `numpy pandas scikit-learn scipy matplotlib seaborn umap-learn joblib streamlit hmmlearn jupyter` (pin versions after the first working run).
- [ ] Agree on conventions: random seeds `[0, 1, 2, 3, 4]`, one results file (`reports/results.csv`), branch/merge rules, notebook naming.
- [ ] Split the work (A/B/C/D) and set a weekly sync (15–20 min).

**Outputs:** repo, environment, email sent, roles assigned.
**Done when:** every member can clone the repo and run `import sklearn` in the shared environment.

---

## Phase 1 — Data acquisition (Week 1, A)

**Goal:** have both datasets on disk, understood, and loadable with one function each.

ADFA-LD:
- [ ] Download ADFA-LD (GitHub or Kaggle mirror) and record the source URL and license in `data/README.md`.
- [ ] Verify the folder structure (`Training_Data_Master`, `Validation_Data_Master`, `Attack_Data_Master` with attack-type subfolders). Count files per folder and compare with the expected numbers; note any difference.
- [ ] Write `src/data.py` with:
  ```python
  def load_trace(path):
      with open(path) as f:
          return [int(x) for x in f.read().split()]
  ```
  and a loader that returns a DataFrame: `trace_id, tokens (list[int]), length, label (0 normal / 1 attack), attack_type, source_folder`.
- [ ] Save the parsed dataset once as `data/processed/adfa_traces.pkl` so notebooks start fast.

HDFS (Loghub):
- [ ] Download HDFS_v1 and locate the preprocessed event-trace file and the anomaly label file. Check the format before writing code.
- [ ] Build the same DataFrame shape: `trace_id (block id), tokens (event ids), length, label`.
- [ ] Take a subsample (e.g., 50k normal blocks + all anomalies you plan to use) and save it.

Sanity checks (both datasets):
- [ ] No empty traces, all tokens are integers, labels are 0/1.
- [ ] Count exact duplicate traces per class.

**Outputs:** `src/data.py`, processed pickles, `data/README.md`.
**Done when:** `load_adfa()` and `load_hdfs()` each return a DataFrame in one call.

---

## Phase 2 — EDA before preprocessing (Week 1, A)  → Notebook `01_eda_before.ipynb`

**Goal:** understand the data and produce the "before" visualizations required by the brief.

- [ ] Class balance: normal vs. attack, and per attack type (bar chart).
- [ ] Trace length: histogram (log scale) and box plot, normal vs. attack.
- [ ] Syscall frequency: top-20 bar chart; rank-frequency log-log plot.
- [ ] Normal vs. each attack type: heatmap of mean relative syscall frequency (top ~30 syscalls).
- [ ] Vocabulary: total distinct syscalls; syscalls that appear only in attacks.
- [ ] Duplicates: count identical traces per class.
- [ ] Two example traces (one normal, one attack) plotted as syscall ID over position.
- [ ] Write 5–8 bullet "observations" (these become report text and motivate preprocessing choices).
- [ ] Save all figures to `reports/figures/before_*.png` at 200 dpi with readable labels.

**Outputs:** notebook + figures + written observations.
**Done when:** you can explain, with a figure, how normal and attack traces differ in length and syscall usage.

---

## Phase 3 — Splitting protocol (Week 1–2, A + D)

**Goal:** a single, leak-free split function everyone uses.

- [ ] Implement `make_split(df, seed)` in `src/data.py`:
  - Pool all normal traces; split 60% train / 20% val / 20% test.
  - Split attacks 30% val / 70% test, **stratified by attack type**.
  - Train contains no attacks.
- [ ] Deduplicate **train only** (log how many removed).
- [ ] Generate and store splits for seeds 0–4 as index files (`data/processed/splits/seed_{k}.json`) so results are reproducible.
- [ ] Implement the **official split** helper (train on `Training_Data_Master`; test on `Validation_Data_Master` + attacks) for comparison with published results.
- [ ] Implement the **leave-one-attack-type-out** helper for E8: attacks of type X are removed from validation and appear only in test.
- [ ] Implement the **few-label** helper for E10: reveal 1% / 5% / 10% of validation attacks as labeled data.
- [ ] Unit-check: no trace ID appears in two splits; every attack type appears in val and test; class counts printed.

**Outputs:** split functions, stored split files, a short table of split sizes (for the report).
**Done when:** `make_split(df, 0)` returns the same indices on every machine.

---

## Phase 4 — Preprocessing and feature engineering (Week 2, B + C)  → Notebook `02_preprocessing.ipynb`

**Goal:** turn raw traces into the three representations, fitted on train only.

Vocabulary and cleaning (shared):
- [ ] Build the vocabulary from train tokens; reserve `UNK`; map unseen tokens to `UNK`.
- [ ] Compute the `UNK` ratio per trace and keep it as a feature.

Representation A — frequency vectors (B):
- [ ] Relative frequency vector of size |V| (counts / length).
- [ ] Optional IDF weighting (fit on train).
- [ ] Extra features: `log(length)`, number of distinct syscalls, `UNK` ratio.

Representation B — n-grams (B):
- [ ] Count n-grams for n = 2 and 3 (use `CountVectorizer` on space-joined tokens with `analyzer` configured for n-grams, or build counts manually).
- [ ] Keep top-K n-grams by train frequency (K ∈ {500, 1000, 2000}) or use `HashingVectorizer`.
- [ ] Normalize by trace length.

Representation C — raw symbol sequences (C):
- [ ] Keep integer sequences with `UNK` mapping.
- [ ] Prepare transition counting inputs for orders k ∈ {1, 2, 3, 5}.

Scaling and reduction (B):
- [ ] `StandardScaler` / `MaxAbsScaler` wrappers, fitted on train only.
- [ ] `TruncatedSVD` / PCA wrappers with variance targets 90/95/99%.
- [ ] `VarianceThreshold` to drop constant features.

Engineering:
- [ ] Wrap everything in scikit-learn `Pipeline` / `ColumnTransformer` objects in `src/features.py` so the same code runs in notebooks and in the app.
- [ ] Cache transformed matrices to disk (`data/processed/features_{rep}_{seed}.npz`).
- [ ] Test: fit on train, transform val/test; confirm shapes and no NaNs.

**Outputs:** `src/features.py`, cached features, preprocessing notebook.
**Done when:** `build_features(rep="B2", seed=0)` returns train/val/test matrices without leakage.

---

## Phase 5 — EDA after preprocessing (Week 2, A + B)

**Goal:** produce the "after" visualizations required by the brief.

- [ ] Before vs. after scaling: distributions of a few features (histograms side by side).
- [ ] Sparsity of the feature matrices (percentage of zeros) per representation.
- [ ] PCA explained-variance curve (representations A and B).
- [ ] 2D PCA, t-SNE and UMAP of train normal + test normal + test attacks, colored by class; second version colored by attack type.
- [ ] Nearest-neighbor distance distributions (normal vs. attack) in the reduced space.
- [ ] Transition-probability heatmap (top syscalls) from the Markov counts.
- [ ] 3–5 bullet observations: Is there visible separation? Which attack types overlap normal behavior?
- [ ] Save as `reports/figures/after_*.png`.

**Outputs:** after-figures and observations.
**Done when:** you have a matching "before" and "after" figure for each preprocessing step you will describe in the report.

---

## Phase 6 — Evaluation framework (Week 2–3, D)  → `src/metrics.py`, `src/scoring.py`

**Goal:** build the evaluation code **before** running models so every experiment is measured identically.

- [ ] Convention: every model exposes `fit(X_train)` and `score(X) -> anomaly score` (higher = more anomalous). Flip signs for sklearn models where needed (`-score_samples`, `-decision_function`).
- [ ] Metrics function returning: ROC-AUC, PR-AUC (average precision), precision, recall, F1, FPR at a threshold; recall at 1% and 5% FPR.
- [ ] Threshold functions:
  - `threshold_percentile(normal_val_scores, q)` for q = 95, 99
  - `threshold_best_f1(val_scores, val_labels)`
- [ ] Per-attack-type recall function.
- [ ] Timing: training time and inference ms per trace.
- [ ] A single logging function that appends one row to `reports/results.csv`:

  `exp_id, dataset, seed, model, representation, preprocessing, hyperparams_json, threshold_strategy, roc_auc, pr_auc, precision, recall, f1, fpr, recall_at_1fpr, recall_at_5fpr, train_time_s, infer_ms_per_trace, notes`
- [ ] A `run_experiment(config)` helper that: loads split → builds features → fits on train → scores val/test → picks threshold on val → computes metrics → logs.
- [ ] Test the framework with a trivial model (e.g., score = trace length) and a random scorer; confirm the random scorer gives ROC-AUC near 0.5.

**Outputs:** metrics, thresholds, logging, `run_experiment`.
**Done when:** a new model can be added with ~10 lines and automatically appears in `results.csv`.

---

## Phase 7 — One-class and unsupervised models (Week 3, B)  → Notebook `03_oneclass_models.ipynb`

**Goal:** first leaderboard with the classical detectors (experiments E1–E3).

For each model below, train on **train normal only**, tune on validation, repeat for seeds 0–4:
- [ ] Isolation Forest (A, B)
- [ ] One-Class SVM, RBF (A, B with SVD)
- [ ] Local Outlier Factor with `novelty=True` (A, B with SVD)
- [ ] kNN distance score (A, B with SVD)
- [ ] PCA reconstruction error (A, B)
- [ ] Gaussian Mixture Model on SVD-reduced features (negative log-likelihood)
- [ ] Hyperparameter grids from the plan (small grid or random search of 10–20 configs each).
- [ ] E1: leaderboard (all models, best representation each).
- [ ] E2: representation ablation (A vs. B2 vs. B3 vs. A+B) for IF / OCSVM / GMM / PCA.
- [ ] E3: scaling/reduction ablation (none vs. Standard vs. MaxAbs; with/without SVD/PCA).
- [ ] Record everything through `run_experiment`.

Pitfalls to watch:
- OCSVM and LOF become slow and unstable on thousands of dimensions: reduce with SVD first.
- `LocalOutlierFactor` must use `novelty=True` to score unseen data.
- Never fit scalers or SVD on validation/test.

**Outputs:** populated `results.csv`, leaderboard table, first ROC/PR curves.
**Done when:** you have mean ± std over 5 seeds for each model/representation pair.

---

## Phase 8 — Sequence models: n-gram / Markov / HMM (Week 4, C)  → Notebook `04_sequence_models.ipynb`

**Goal:** add models that use the order of syscalls directly (experiments E4–E5).

- [ ] Implement a smoothed order-k Markov model in `src/models.py`:
  - Training: count `context (k previous tokens) → next token` on train traces.
  - Probability: `P(next | context) = (count(context, next) + α) / (count(context) + α·|V|)`.
  - Backoff (optional): if the context was never seen, use order k-1, down to order 1.
  - Score per transition: `-log P`.
- [ ] Trace-level aggregation: mean, max, top-k mean (k = 5, 10), fraction of transitions below a probability threshold.
- [ ] Hyperparameters: order k ∈ {1, 2, 3, 5}; α ∈ {0.01, 0.1, 1}; backoff on/off.
- [ ] E4: effect of order k (and n for n-gram features).
- [ ] E5: effect of the aggregation rule.
- [ ] (Optional) HMM with `hmmlearn` (`CategoricalHMM`), hidden states ∈ {5, 10, 20}; score = negative log-likelihood per symbol.
- [ ] Keep the per-transition scores for the app (they power the "suspicious segments" plot).

Pitfalls:
- Long traces have lower total likelihood; always normalize (mean) or use max/top-k.
- Unseen contexts must not yield `-log 0`; smoothing is mandatory.

**Outputs:** Markov (and optionally HMM) results in `results.csv`, E4/E5 plots.
**Done when:** you know the best order and aggregation rule, and can show an example trace with its per-transition scores.

---

## Phase 9 — Ablations and threshold study (Week 4–5, B + C + D)

**Goal:** answer "why does it work" (experiments E6–E8).

- [ ] E6 — thresholds: for the top 3–4 models compare percentile-95, percentile-99, and F1-optimal thresholds. Show the precision / recall / FPR trade-off table.
- [ ] E7 — training size: train on 10%, 25%, 50%, 100% of normal train; plot PR-AUC vs. size (learning curve).
- [ ] E8 — unseen attack type: for each of the six attack types, remove it from validation, tune/threshold without it, then report recall on that type in test. Report a model × attack-type matrix.
- [ ] Collect all conclusions as short statements ("Order information improves PR-AUC by X points", etc.).

**Outputs:** E6–E8 tables and plots.
**Done when:** each ablation has one figure and one sentence-level conclusion.

---

## Phase 10 — Semi-supervised experiments (Week 5, C)  → Notebook `05_semi_supervised.ipynb`

**Goal:** the genuinely semi-supervised part of the project (experiment E10).

- [ ] Setup: unlabeled pool = train normal + part of validation; labeled set = 1%, 5%, 10% of validation attacks plus matching normal labels.
- [ ] **Self-training:** start from the best one-class scorer to create pseudo-labels (lowest-score traces as "normal", highest as "attack"); train Random Forest / Logistic Regression; iterate with confidence thresholds {0.8, 0.9, 0.95}.
- [ ] **Label Spreading / Label Propagation:** on SVD-reduced features; kernels `rbf` and `knn`.
- [ ] **References:** best one-class model (no labels) and a fully supervised Random Forest with all labels (upper bound, clearly marked as a reference).
- [ ] Plot PR-AUC vs. labeled fraction (curves for each method).
- [ ] Write 3–4 sentences: how many labels are needed to beat the best one-class model?

**Outputs:** E10 table and curves.
**Done when:** you can state clearly what the few labels buy you.

---

## Phase 11 — Second dataset: HDFS (Week 5, A + C)  → Notebook `07_hdfs_generalization.ipynb`

**Goal:** show the pipeline generalizes (experiment E9).

- [ ] Apply the same splitting rules (train on normal blocks only; val/test with anomalies).
- [ ] Reuse the representations (A, B, C) with event IDs instead of syscalls.
- [ ] Run the 3 best models from ADFA-LD plus the Markov model (3 seeds are acceptable if time is tight).
- [ ] Compare ROC-AUC / PR-AUC / recall at fixed FPR with ADFA-LD results; discuss differences (much larger, more imbalanced dataset).
- [ ] If compute becomes a problem, reduce the subsample size and say so in the report.

**Outputs:** E9 table and short discussion.
**Done when:** you have an ADFA-LD vs. HDFS comparison for the same models.

---

## Phase 12 — Model selection and final test (Week 5–6, D + all)  → Notebook `06_evaluation_selection.ipynb`

**Goal:** choose the best model by predefined criteria and evaluate it once on the test set.

- [ ] Freeze the selection criteria (weights from the plan: PR-AUC 30%, recall at 1–5% FPR 25%, stability 15%, unseen-attack generalization 15%, latency/size 10%, simplicity 5%).
- [ ] Compute each criterion from **validation** results (and E8) and build the weighted table.
- [ ] Pick the winner; also pick a runner-up (for the app's comparison mode).
- [ ] Run the final test evaluation **once** per final model (5 seeds); produce:
  - ROC and PR curves
  - Confusion matrix
  - Score distribution histogram with threshold
  - Per-attack-type recall heatmap
- [ ] Error analysis: list false negatives (attack type, length) and false positives (what normal behavior looks unusual); show 2–3 example traces with per-transition scores.
- [ ] Final retraining: train the chosen model on all available train data and save the final pipeline (`models/final_pipeline.joblib` + `config.json` with threshold, versions, metrics).

**Outputs:** final leaderboard, selection table, final test results, saved pipeline.
**Done when:** the report's "best model and criteria" section can be written from the notebook alone.

---

## Phase 13 — Explainability (Week 6, C)

**Goal:** make the app's answers understandable.

- [ ] Per-transition surprisal series for any trace (Markov model) and a function returning the top-N most suspicious positions with their syscall names.
- [ ] For frequency/n-gram models: top syscalls/n-grams deviating from the normal mean (z-score) per trace.
- [ ] Syscall number → name mapping from the Linux x86 syscall table (verify it matches the dataset's collection platform).
- [ ] Return a structured result: `{score, threshold, verdict, top_segments, top_features}`.

**Outputs:** `src/explain.py` returning the structured result.
**Done when:** a single function call explains one trace in a way you can show on a slide.

---

## Phase 14 — Deployment (Week 6, B + C, test by D)  → `app/app.py`

**Goal:** a working app that scores new traces (requirement 5).

- [ ] Load the saved pipeline once (`st.cache_resource` in Streamlit).
- [ ] Inputs: file upload (`.txt`), paste box, and demo buttons (normal / each attack type; sample files in `data/demo_samples/`).
- [ ] Validation: reject empty or non-integer input; warn if the trace is very short; handle unseen syscalls via `UNK`.
- [ ] Outputs: anomaly score, verdict, threshold slider, per-transition score plot with highlighted segments, top contributing syscalls/n-grams.
- [ ] (Optional) comparison mode (winner vs. runner-up) and batch scoring with CSV download.
- [ ] Reuse `src/features.py` and `src/models.py` inside the app (no duplicated logic).
- [ ] Test: for 10 normal and 10 attack held-out traces (at least one per attack type), app scores equal notebook scores.
- [ ] Measure latency for a typical trace.
- [ ] Deploy to Hugging Face Spaces (or Streamlit Community Cloud); keep requirements minimal. Verify the live URL from a different device.
- [ ] Backup: local run instructions in `README.md`, plus a 1–2 minute screen recording of the demo.

**Outputs:** live URL, local fallback, demo samples, screen recording.
**Done when:** someone who has never seen the project can upload a sample trace and understand the result.

---

## Phase 15 — Report (Week 6–7, D leads, everyone writes their part)

**Goal:** the written report required by the brief (requirement 6), uploaded to Moodle by one member.

Write in this order (it matches the plan's outline):
- [ ] **Datasets and protocol** (A): sources, statistics, splits, leakage prevention.
- [ ] **Data analysis and preprocessing** (A + B): "before" figures, preprocessing steps and justification, "after" figures.
- [ ] **Theory** (all): one-class / semi-supervised detection; Isolation Forest, OCSVM, LOF, kNN, PCA, GMM; Markov chains with smoothing (HMM if used); self-training and label spreading; metrics for imbalanced data. For each technique: idea, key equation, strengths/weaknesses, why it fits the task.
- [ ] **Experimental setup** (D): models, grids, seeds, hardware, thresholds.
- [ ] **Results and comparative study** (B + C): leaderboard, ablations E2–E8, few-label study E10, cross-dataset E9.
- [ ] **Best model and criteria** (D): weighted table, final test results, error analysis.
- [ ] **Deployment** (B + C): architecture diagram, screenshots, limitations.
- [ ] **Introduction, related work, conclusion and future work** (D): mention deep sequence models and live tracing as future work.
- [ ] **References** (D): verify every citation.
- [ ] Quality pass: consistent figure numbering and captions; each figure/table referenced in the text; same metric names everywhere; spell-check; export to PDF.

**Outputs:** `reports/report.pdf`.
**Done when:** every item of the brief's requirement 6 can be pointed to by section number.

---

## Phase 16 — Presentation and demo preparation (Week 7, D leads, all present)

**Goal:** a clear PPTX and a smooth live session (requirement 8).

- [ ] Slide plan (about 12–15 slides): problem and motivation → scope and paradigm → datasets → EDA (before) → preprocessing (after) → models → experiment design → results → best model and criteria → semi-supervised findings → deployment demo → limitations and future work → Q&A.
- [ ] Reuse report figures; one message per slide.
- [ ] Assign speaking parts so every member presents.
- [ ] Prepare Jupyter notebooks to run top to bottom without errors (restart kernel, run all).
- [ ] Rehearse the live demo at least twice with the demo samples; keep the screen recording as a backup.
- [ ] Prepare answers to likely questions: Why anomaly detection? Why these thresholds? Why not deep learning? How do you avoid leakage? What happens with unseen attacks? How would it work in production?

**Outputs:** `slides.pptx`, clean notebooks, rehearsed demo.
**Done when:** a full run-through takes within the allotted time.

---

## Phase 17 — Submission and final checks (Week 7, D)

- [ ] Report uploaded to Moodle by the agreed member (confirm the upload receipt).
- [ ] Repository cleaned: README with setup/run instructions, requirements pinned, no secrets, no large raw data.
- [ ] Notebooks re-run from scratch; results match the report.
- [ ] Deployed app URL works; local fallback works.
- [ ] All members have the final PPTX, notebooks and demo samples on their own machines.
- [ ] Final checklist from the plan (section 15) fully ticked.

---

## Appendix A — Results logging

All experiments append to `reports/results.csv` through one function. Never edit results by hand. Plots and tables in the report are generated from this file, so rerunning an experiment updates everything consistently.

## Appendix B — Rules that prevent most mistakes

1. Fit vocabularies, scalers, SVD/PCA, and models **on train only**.
2. Choose hyperparameters and thresholds on **validation only**; touch the test set once per final model.
3. Always report PR-AUC and recall at fixed FPR, never accuracy alone.
4. Use 5 seeds; report mean ± std.
5. Keep representation, model, and threshold choices in the config, not in the code.
6. Keep the supervised Random Forest clearly labeled as a reference, not as the project's method.

## Appendix C — If time runs short (what to cut, in order)

1. HMM and the Gaussian Mixture Model.
2. HDFS: reduce to 3 models and 3 seeds.
3. t-SNE/UMAP variants (keep PCA).
4. Batch mode and model comparison in the app.
5. Never cut: the splitting protocol, the before/after visualizations, the model comparison, E10 (semi-supervised), the deployed app, the report.
