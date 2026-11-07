# SentiCode — Software Behavior Intelligence
### Anomaly detection in system-call traces with classical ML (ML Mini Project, ESI-SBA, Dr. N. Dif)

> Working title. "SentiCode" can suggest sentiment analysis, so you may prefer something like *TraceGuard* for the jury. Everything below is name-independent.
> **Scope decision:** classical machine learning only. No deep learning, no GPU needed.

---

## 0. One-paragraph summary

SentiCode learns what **normal software behavior** looks like from system-call traces, then flags traces that deviate from it (intrusions, malicious payloads, abnormal execution). Models are trained on **normal data only** (semi-supervised / one-class), compared with unsupervised density and distance methods, a sequence-aware **n-gram / Markov model**, and a **semi-supervised self-training** setup that uses a small fraction of labeled attacks. Labels are otherwise used only to evaluate and to choose thresholds. The best model is deployed in a web app where the user uploads or pastes a trace and gets an anomaly score, a verdict, and the most suspicious segments.

---

## 1. Scope

### 1.1 In scope
- **One task:** trace-level anomaly detection (normal vs. anomalous execution trace).
- **One primary data type:** Linux system-call sequences (integers). No natural-language processing: tokens are syscall IDs, not words.
- **Learning paradigms:** semi-supervised (one-class on normal data; self-training and label spreading with few labels), unsupervised (distance, density, isolation), plus a sequence-aware probabilistic model (n-gram / Markov chain).
- **Models:** classical ML only (scikit-learn, `hmmlearn` for the optional HMM).
- **Datasets:** ADFA-LD (primary), HDFS from Loghub (secondary, generalization check).
- **Deployment:** web app that scores user-provided traces.

### 1.2 Out of scope (state this clearly in the report)
- Deep learning (autoencoders, LSTMs, Transformers). Mention as future work.
- Source-code analysis or vulnerability detection on code text (supervised and text-based).
- Real-time monitoring agents, kernel instrumentation, or live tracing (`strace`, eBPF); at most future work.
- Root-cause localization beyond "most suspicious windows".

### 1.3 Mapping to the professor's requirements

| # | Requirement from the brief | How SentiCode satisfies it |
|---|---|---|
| 1 | Unsupervised (association) / semi-supervised / weakly / self-supervised application | One-class anomaly detection (train on normal only), self-training and label spreading with few labels (semi-supervised), unsupervised baselines |
| 2 | One or multiple datasets | ADFA-LD (primary) + HDFS (secondary) |
| 3 | Preprocessing suited to domain and methods | Trace cleaning, n-grams, frequency vectors, vocabulary/UNK handling, scaling, dimensionality reduction |
| 4 | Multiple training sessions varying algorithms/hyperparameters | Experiment matrix in section 7 (about 80–120 runs, all CPU) |
| 5 | Deploy best model, predict on new user samples | Web app (section 10) |
| 6 | Report: theory, visualizations before/after preprocessing, comparison, best model and criteria | Report outline in section 12 |
| 7 | One member uploads report to Moodle | Assign in section 13 |
| 8 | Presentation (PPTX) + Jupyter code + deployed app | Deliverables in section 11 |

> **Action item:** confirm with Dr. Dif that *anomaly detection trained on normal data* plus *self-training with few labels* counts as semi-supervised for this brief (the brief says "unsupervised (association)"). Send her a 3-line email with the topic before investing heavily. Since the deep self-supervised model is removed, the genuinely **semi-supervised** experiment (E10: labeled + unlabeled data) is the strongest answer to requirement 1, so treat E10 as core, not optional.

---

## 2. Problem formulation

- **Input:** a trace `T = (s_1, s_2, ..., s_n)` where each `s_i` is a system-call ID and `n` varies per trace.
- **Output:** an anomaly score `A(T) ∈ ℝ` (higher = more anomalous) and a binary verdict `A(T) > τ`.
- **Training data (main setting):** normal traces only (no labels needed).
- **Semi-supervised setting (E10):** many unlabeled traces plus a few labeled attacks.
- **Validation/test data:** normal + attack traces with labels, for model selection and evaluation.
- **Key difficulty:** attacks look mostly like normal behavior with small deviating segments, and attack traces are rare, so the detector must be sensitive without producing too many false alarms.

---

## 3. Datasets

### 3.1 Primary: ADFA-LD (Linux host-based intrusion detection)
- Source: ADFA Linux Dataset, Creech & Hu (UNSW Canberra / ADFA). Search "ADFA-LD dataset" (mirrored on GitHub and Kaggle; verify the license/terms of the version you download).
- Content: system-call traces collected on a Linux server; each file is one trace, a single line of space-separated integers.
- Structure (verify after download):
  - `Training_Data_Master/` — normal traces (about 833)
  - `Validation_Data_Master/` — normal traces (about 4,370)
  - `Attack_Data_Master/` — attack traces (about 746) grouped by attack vector:
    Adduser, Hydra-FTP, Hydra-SSH, Java-Meterpreter, Meterpreter, Webshell
- Trace length: tens to thousands of calls; vocabulary of a few hundred distinct syscalls.
- Why this dataset: small enough for any laptop, clean labels, six attack types (enables "unseen attack" experiments), and a well-known benchmark with published baselines.

### 3.2 Secondary: HDFS (Loghub)
- Source: Loghub collection, HDFS_v1. About 575k blocks (sessions), with about 2–3% labeled anomalous.
- Use the **preprocessed event traces** provided with the dataset (log templates already mapped to event IDs, grouped by block ID, plus an anomaly label file). This keeps us on **event-ID sequences**, not raw text.
- Role: show that the pipeline generalizes to a second kind of software-behavior sequence (log events instead of syscalls). Use a **subsample** (e.g., 50k normal blocks for training plus all anomalies available in test) to keep runs fast.
- If time is tight, HDFS can be reduced to "three models, one representation".

### 3.3 Data splitting protocol (critical, avoids leakage)

Pool all **normal** ADFA-LD traces and all **attack** traces, then split with a fixed seed:

| Split | Normal | Attack | Purpose |
|---|---|---|---|
| Train | 60% | 0% | Fit models (normal only) |
| Validation | 20% | 30% | Hyperparameter tuning, threshold selection |
| Test | 20% | 70% | Final reporting only, touched once per final model |

Rules:
- Stratify attacks **by attack type** so every type appears in validation and test.
- Fit all scalers, vocabularies, PCA/SVD, and selectors **on train only**.
- Remove exact duplicate traces inside train (keep duplicates in test unchanged and report how many existed).
- Repeat the whole protocol with **5 random seeds** and report mean ± std.
- Also keep the dataset's official split as a sanity check (train on `Training_Data_Master`, test on `Validation_Data_Master` + `Attack_Data_Master`) to compare with published numbers.
- For E10 (semi-supervised), a small fraction of the **train-side attack pool** is revealed as labeled data; these attacks are taken from the validation share so test stays untouched.

### 3.4 Threshold strategies (compare both)
1. **Normal-only:** choose `τ` as the 95th / 99th percentile of scores on normal validation traces (fixes the target false-positive rate; needs no attack labels).
2. **Label-assisted:** choose `τ` maximizing F1 on the validation set (uses the 30% validation attacks).

Report both; strategy 1 is the "purest" one-class protocol.

---

## 4. Pipeline overview

```
Raw traces (ADFA-LD / HDFS)
        │
        ▼
[1] Loading & cleaning ── parse files, label, deduplicate, sanity checks
        │
        ▼
[2] EDA (BEFORE preprocessing) ── lengths, frequencies, class balance, attack types
        │
        ▼
[3] Splitting ── train (normal) / val / test, 5 seeds
        │
        ▼
[4] Representation (fit on train only)
        ├─ A. Syscall frequency vectors (relative counts)
        ├─ B. n-gram count vectors (n = 2, 3), top-K selected
        └─ C. Raw symbol sequences (for the n-gram / Markov / HMM models)
        │
        ▼
[5] EDA (AFTER preprocessing) ── PCA/t-SNE/UMAP, feature distributions
        │
        ▼
[6] Model training
        ├─ One-class / unsupervised (normal only): Isolation Forest, One-Class SVM, LOF,
        │    kNN distance, PCA reconstruction, Gaussian Mixture
        ├─ Sequence-aware (normal only): n-gram / Markov chain, (optional) HMM
        └─ Semi-supervised (few labels): self-training, label spreading
           + supervised Random Forest as a reference upper bound only
        │
        ▼
[7] Scoring & thresholding ── trace-level anomaly score, two threshold strategies
        │
        ▼
[8] Evaluation ── ROC-AUC, PR-AUC, F1, recall, FPR, per-attack-type recall, latency
        │
        ▼
[9] Model selection ── weighted criteria, error analysis
        │
        ▼
[10] Deployment ── saved pipeline + web app + demo traces
```

---

## 5. Exploratory Data Analysis (before preprocessing)

Produce these figures for the report ("before"):
1. Class balance: counts of normal vs. attack, and per attack type (bar chart).
2. Trace length distribution (histogram, log scale), normal vs. attack (box plot).
3. Syscall frequency: top-20 syscalls bar chart and rank-frequency (Zipf-like) log-log plot.
4. Syscall frequency profile of normal vs. each attack type (heatmap of mean relative frequency).
5. Vocabulary size and number of syscalls appearing only in attacks (unseen in normal).
6. Duplicate analysis: how many identical traces exist.
7. Example traces: a short normal and an attack trace plotted as syscall-ID-over-position.

---

## 6. Preprocessing (detailed)

### 6.1 Cleaning
- Parse each file as a list of integers; drop empty or corrupted files.
- Deduplicate train traces; log the counts removed.
- Build the **vocabulary from train only**. Syscalls unseen in train map to a reserved `UNK` ID (in test, attacks may use syscalls never seen in normal behavior, which is a strong signal; keep an `UNK` ratio feature).

### 6.2 Representations

**A. Frequency vectors (bag of syscalls)**
- Vector of size |V|: relative frequency of each syscall in the trace (count / trace length).
- Optionally apply IDF weighting to down-weight ubiquitous syscalls.
- Add length features: `log(n)`, number of distinct syscalls, UNK ratio.

**B. n-gram features**
- Count contiguous n-grams (n = 2, 3) of syscalls; normalize by trace length.
- Keep the top-K n-grams by train frequency (K ∈ {500, 1000, 2000}) or use feature hashing.
- Captures local order, which is where most attacks differ from normal behavior.

**C. Raw symbol sequences (for probabilistic sequence models)**
- Keep each trace as an integer sequence with `UNK` handling.
- The n-gram / Markov model counts transitions `(s_{i-k}, ..., s_{i-1}) → s_i` on train traces and scores new traces by how unlikely their transitions are.
- Smoothing is part of preprocessing here: Laplace (add-α) and/or backoff to lower orders so unseen transitions get a small but non-zero probability.

### 6.3 Scaling and reduction (fit on train only)
- Frequency / n-gram vectors: `StandardScaler` or `MaxAbsScaler` (sparse-friendly), compared in an ablation.
- Dimensionality reduction for distance/density models (OCSVM, LOF, kNN, GMM): `TruncatedSVD` or PCA keeping 90–99% variance (ablation). This also fights the curse of dimensionality on large n-gram vectors.
- Variance threshold to remove constant features.

### 6.4 After-preprocessing visuals ("after")
1. Feature matrix sparsity and the distribution of scaled features (before/after scaling).
2. PCA explained-variance curve.
3. 2D PCA / t-SNE / UMAP of train normal + test normal + test attacks, colored by class and by attack type.
4. Nearest-neighbor distance distribution: normal vs. attack.
5. Transition-probability heatmap (top syscalls) for normal behavior, used to illustrate the Markov model.

---

## 7. Models and experiment matrix

### 7.1 Model families

| Family | Model | Paradigm | Input | Anomaly score |
|---|---|---|---|---|
| One-class / density | Isolation Forest | Unsupervised | A, B | Isolation path length (`score_samples`) |
| One-class | One-Class SVM (RBF) | Semi-supervised (one-class) | A, B (+SVD) | Distance to boundary |
| Density | Local Outlier Factor (`novelty=True`) | Semi-supervised (novelty) | A, B (+SVD) | LOF score |
| Distance | kNN distance | Semi-supervised (novelty) | A, B (+SVD) | Mean distance to k nearest train traces |
| Reconstruction | PCA reconstruction error | Semi-supervised | A, B | Reconstruction error |
| Density | Gaussian Mixture Model | Semi-supervised | A, B (+SVD) | Negative log-likelihood |
| Sequence | **n-gram / Markov chain** (order k, smoothed) | Normal-only, sequence-aware | C | Mean negative log-probability of transitions |
| Sequence (optional) | Hidden Markov Model (`hmmlearn`) | Normal-only, sequence-aware | C | Negative log-likelihood per symbol |
| Semi-supervised | **Self-training** (Random Forest or Logistic Regression on pseudo-labels from the best anomaly scorer) | Semi-supervised | A, B | Classifier probability of "attack" |
| Semi-supervised | **Label Spreading / Label Propagation** | Semi-supervised | A, B (+SVD) | Propagated label score |
| Reference only | Random Forest, fully supervised | Supervised (upper bound, not a project method) | A, B | Probability of "attack" |

The supervised Random Forest is included only to show how much is lost by not using many labels. State this clearly so it is not mistaken for the project's paradigm.

### 7.2 Trace-level aggregation of window/transition scores (sequence models)
Compare: **mean**, **max**, **top-k mean** (k = 5, 10), and **fraction of transitions below a probability threshold**.

### 7.3 Hyperparameter grids (starting points)

| Model | Hyperparameters |
|---|---|
| Isolation Forest | `n_estimators` ∈ {100, 300}; `max_samples` ∈ {256, 'auto'}; `contamination` = 'auto' (threshold chosen separately) |
| One-Class SVM | `kernel` = RBF; `nu` ∈ {0.01, 0.05, 0.1}; `gamma` ∈ {'scale', 1e-3, 1e-2} |
| LOF | `n_neighbors` ∈ {10, 20, 50}; metric ∈ {euclidean, cosine} |
| kNN distance | `k` ∈ {1, 5, 10}; metric ∈ {euclidean, cosine} |
| PCA recon. | components kept ∈ {90%, 95%, 99%} variance |
| GMM | components ∈ {2, 4, 8, 16}; covariance ∈ {diag, full}; on SVD-reduced features |
| n-gram / Markov | order k ∈ {1, 2, 3, 5}; smoothing α ∈ {0.01, 0.1, 1}; backoff on/off |
| HMM (optional) | hidden states ∈ {5, 10, 20} |
| Self-training | base classifier ∈ {RF, LogReg}; confidence threshold ∈ {0.8, 0.9, 0.95}; labeled fraction ∈ {1%, 5%, 10%} |
| Label Spreading | kernel ∈ {rbf, knn}; `alpha` ∈ {0.2, 0.5, 0.8}; `n_neighbors` ∈ {7, 15} |

Use a small grid or random search on the **validation** set. Fix random seeds.

### 7.4 Experiment matrix

Each row is a set of runs, repeated over 5 seeds.

| ID | Experiment | Variables | Goal |
|---|---|---|---|
| E1 | Baseline comparison | All models × best representation | Main leaderboard |
| E2 | Representation ablation | A vs. B(n=2) vs. B(n=3) vs. A+B, for IF / OCSVM / GMM / PCA | Does order information help? |
| E3 | Scaling / reduction ablation | None vs. Standard vs. MaxAbs; with/without SVD/PCA | Preprocessing impact |
| E4 | Sequence order | k ∈ {1, 2, 3, 5} for the Markov model; n ∈ {2, 3} for n-gram features | Context needed to see attacks |
| E5 | Score aggregation | mean / max / top-k for the Markov / HMM model | Best trace-level scoring |
| E6 | Threshold strategy | 95th pct / 99th pct / F1-optimal | Operating-point trade-off |
| E7 | Training-set size | 10%, 25%, 50%, 100% of normal train | Data efficiency |
| E8 | **Unseen attack type** (leave-one-attack-type-out) | Hold one attack type out of all labeled data | Generalization to novel attacks |
| E9 | Cross-dataset | Same pipeline on HDFS (3 best models) | Generality of approach |
| E10 | **Few-label semi-supervised** (core) | 1%, 5%, 10% labeled attacks; self-training vs. label spreading vs. best one-class vs. supervised RF reference | Value of a few labels |

Rough run budget: everything runs on CPU in seconds to minutes per run; plan for about 80–120 runs overall.

---

## 8. Evaluation

### 8.1 Metrics
Because attacks are the minority class, **do not report accuracy alone**.
- **ROC-AUC** (threshold-free ranking quality)
- **PR-AUC / Average Precision** (more informative under class imbalance)
- At the chosen threshold: **Precision, Recall (detection rate), F1, False Positive Rate (false alarm rate)**
- **Recall at fixed FPR** (e.g., detection rate at 1% and 5% false alarms), the standard intrusion-detection view
- **Per-attack-type recall** (which attacks are caught or missed)
- **Efficiency:** training time, inference latency per trace, model size (matters for deployment)
- **Stability:** mean ± std across 5 seeds

### 8.2 Plots and tables
- Leaderboard table (mean ± std) for all models.
- ROC and PR curves for the top models.
- Score distribution histograms (normal vs. attack) with the threshold line.
- Confusion matrix for the final model on the test set.
- Per-attack-type recall heatmap (model × attack type).
- Ablation bar charts for E2–E5; learning curve for E7; label-fraction curve for E10.

### 8.3 Model selection criteria (decide before looking at test results)

| Criterion | Weight |
|---|---|
| PR-AUC on validation | 30% |
| Recall at 1–5% FPR on validation | 25% |
| Stability across seeds (low std) | 15% |
| Generalization to unseen attack types (E8) | 15% |
| Inference latency and model size | 10% |
| Simplicity / explainability | 5% |

Select on **validation only**; run the test set once for the final report. Justify the winner with this table in the report.

### 8.4 Error analysis
- Inspect the false negatives: which attack types, what trace lengths, how similar to normal.
- Inspect the false positives: unusual but legitimate behavior (rare long traces, rare syscalls).
- Show 2–3 example traces with transition-level scores plotted along the trace.

---

## 9. Explainability (lightweight, for the demo)
- For the Markov / n-gram model: plot the **per-transition surprisal** along the trace and highlight the most unlikely transitions.
- For frequency/n-gram models: list the top syscalls/n-grams whose frequency deviates most from the normal profile (z-score vs. train mean).
- Map syscall numbers to names using the Linux x86 syscall table (verify which table matches the dataset's collection platform).

---

## 10. Deployment

### 10.1 Recommended stack
- **Streamlit** (fastest) or **FastAPI + small HTML frontend**.
- Host free on **Hugging Face Spaces** (or Streamlit Community Cloud). Keep a **local run** (`streamlit run app.py`) as a backup for the live session.
- CPU-only inference, so free hosting is enough.

### 10.2 What gets saved
- A single serialized **inference pipeline** (`joblib`): vocabulary, scaler/SVD, model, aggregation rule, threshold. For the Markov model, save the transition tables.
- A `config.json` with library versions, n-gram order, thresholds, and metrics.

### 10.3 App features
1. **Input:** upload a `.txt` trace (space-separated syscall IDs), paste a trace, or pick a built-in demo sample (normal / each attack type).
2. **Validation:** reject empty input, non-integers, or traces that are too short; handle unseen syscalls (`UNK`).
3. **Output:**
   - Anomaly score and verdict (Normal / Suspicious) with the threshold shown
   - A **threshold slider** (trade sensitivity vs. false alarms)
   - Plot of the per-transition score along the trace with the most suspicious segments highlighted
   - Top contributing syscalls/n-grams
4. **Model selector** (optional): best model plus a baseline, to show the comparison live.
5. **Batch mode** (optional): upload a ZIP/CSV of traces and download scores as CSV.

### 10.4 Testing the deployment
- Test with at least 10 held-out normal traces and 10 attack traces (at least 1 per attack type) and confirm the app matches the notebook scores.
- Measure end-to-end latency for a typical trace.
- Include the demo sample files in the repository so the jury can try them instantly.

---

## 11. Deliverables and repository structure

```
senticode/
├── README.md
├── data/               # raw/ (not committed), processed/, demo_samples/
├── notebooks/
│   ├── 01_eda_before.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_oneclass_models.ipynb
│   ├── 04_sequence_models.ipynb        # n-gram / Markov / HMM
│   ├── 05_semi_supervised.ipynb        # self-training, label spreading, RF reference
│   ├── 06_evaluation_selection.ipynb
│   └── 07_hdfs_generalization.ipynb
├── src/                # data.py, features.py, models.py, scoring.py, metrics.py
├── models/             # saved pipelines + config.json
├── app/                # app.py (Streamlit) or FastAPI
├── reports/            # figures/, report.pdf, slides.pptx
└── requirements.txt
```

Deliverables for the consultation session: **PPTX**, **Jupyter notebooks** (clean, runnable top to bottom), **deployed app**, and the **report** uploaded to Moodle by one member.

---

## 12. Report outline (matches requirement 6)

1. Introduction: problem, motivation, scope, contributions
2. Related work (short): host-based IDS from system calls, one-class methods
3. Theory behind the techniques used
   - One-class / semi-supervised anomaly detection, novelty vs. outlier detection
   - Isolation Forest, One-Class SVM, LOF, kNN, PCA reconstruction, Gaussian Mixture
   - n-gram / Markov chains with smoothing (and HMM if used)
   - Semi-supervised learning: self-training, label spreading
   - Evaluation metrics for imbalanced detection
4. Datasets (ADFA-LD, HDFS): description, statistics, splitting protocol
5. Data analysis and preprocessing
   - Visualizations **before** preprocessing
   - Preprocessing steps and justification
   - Visualizations **after** preprocessing
6. Experimental setup: models, hyperparameter grids, seeds, hardware
7. Results and comparative study: leaderboard, ablations, per-attack analysis, unseen-attack generalization, few-label study, cross-dataset
8. Best model and selection criteria (the weighted table)
9. Deployment: architecture, screenshots, limitations
10. Conclusion and future work (deep sequence models, live tracing, more datasets, explainability)
11. References

---

## 13. Team split (group of 4) and timeline

| Member | Main ownership |
|---|---|
| A | Data loading, EDA (before/after), splitting protocol, HDFS preprocessing |
| B | Feature engineering (A/B), one-class models (IF, OCSVM, LOF, kNN, PCA, GMM), ablations E2–E3 |
| C | Sequence models (Markov / HMM), semi-supervised experiments (E10), E4–E5, E7–E8 |
| D | Evaluation framework, report assembly, Moodle submission, slides |

Everyone contributes to the app integration and to the final presentation. One member uploads the report to Moodle (agree who, early).

**Suggested timeline (adapt to the semester end date):**

| Week | Milestones |
|---|---|
| 1 | Email Dr. Dif; download datasets; EDA; fix the splitting protocol |
| 2 | Preprocessing pipeline; representations A/B/C; "before/after" figures |
| 3 | One-class models + first leaderboard (E1–E3) |
| 4 | Sequence models (E4–E5); threshold study (E6) |
| 5 | Semi-supervised (E10); data-size and unseen-attack experiments (E7–E8); HDFS (E9); model selection |
| 6 | Deployment app; testing; report draft |
| 7 | Report + slides finalization; rehearsal; buffer |

---

## 14. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Professor does not accept anomaly detection as "unsupervised (association)" | Email early; frame it as semi-supervised (one-class + few-label self-training) |
| Classical-only project seen as too simple | Rich experiment matrix, unseen-attack and few-label studies, cross-dataset, and a deployed app with explanations |
| High-dimensional n-gram vectors hurt OCSVM / LOF / kNN | Top-K selection and SVD/PCA before distance-based models (E3) |
| Dataset hard to download or format differs | Keep a second source (Kaggle mirror/GitHub); HDFS preprocessed files as a fallback primary |
| Too-easy or too-hard results (AUC near 1.0 or 0.5) | Report honestly; add E8 (unseen attacks) and cross-dataset to show realistic difficulty |
| Data leakage inflating results | Fit everything on train only; deduplicate; seeds; single test pass |
| Deployment issues on demo day | Keep a local backup, pre-load demo samples, record a short screen video |
| Looks like "NLP" to the professor | State clearly that tokens are syscall/event IDs, not text |

---

## 15. Final checklist against the brief

- [ ] Topic confirmed with Dr. Dif (paradigm accepted)
- [ ] Datasets downloaded, described, split without leakage
- [ ] Preprocessing implemented, with before/after visualizations
- [ ] At least 8–10 model configurations compared, with hyperparameter variation
- [ ] Metrics beyond accuracy, with mean ± std over seeds
- [ ] Semi-supervised experiment (E10) completed with labeled + unlabeled data
- [ ] Best model chosen with documented criteria on validation, then tested once
- [ ] App deployed, tested on new traces, with demo samples
- [ ] Report complete (theory, visualizations, comparison, best model, criteria)
- [ ] Report uploaded to Moodle by one member
- [ ] PPTX + Jupyter notebooks + live app ready for the consultation session

---

## 16. References (verify details before citing)

- Creech, G., & Hu, J. (2013/2014). ADFA-LD intrusion detection dataset and the semantic approach to host-based IDS using system call patterns (IEEE Trans. Computers).
- Warrender, C., Forrest, S., & Pearlmutter, B. (1999). *Detecting Intrusions Using System Calls: Alternative Data Models.* IEEE Symposium on Security and Privacy.
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). *Isolation Forest.* IEEE ICDM.
- Schölkopf, B., et al. (2001). *Estimating the Support of a High-Dimensional Distribution.* Neural Computation.
- Breunig, M. M., et al. (2000). *LOF: Identifying Density-Based Local Outliers.* ACM SIGMOD.
- Zhu, X., & Goldberg, A. B. (2009). *Introduction to Semi-Supervised Learning.* Morgan & Claypool.
- Zhu, J., et al. (2020). *Loghub: A Large Collection of System Log Datasets towards Automated Log Analytics.*
