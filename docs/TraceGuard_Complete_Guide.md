# TraceGuard — Complete Project and Machine-Learning Companion

> **What this document is.** A full technical explanation of the TraceGuard project: what we built, why we built it that way, which algorithms and preprocessing steps we used, how every experiment was run, what the numbers mean, how the app works, and what the limits are. It is written so that you can defend any part of the project in a viva or explain it to someone who has not seen the code.
>
> The polished 36-page report is the presentation layer. This document is the reference layer: it includes the code-level details, formulas, experiment tables, and the reasoning behind each choice.

---

## How to use this document

- If you need the **short story**, read Section 0 and Appendix C.
- If you need to explain the **assignment requirements**, read Section 1.
- If you need to explain the **data and preprocessing**, read Sections 3 and 4.
- If you need to explain a **specific algorithm**, read Section 5 and Appendix A.
- If you need to explain the **experiments and results**, read Sections 6–8.
- If you need to explain the **app and deployment**, read Section 11.
- If you are preparing for **questions**, read Section 14.
- If you need **exact values**, read Appendix B.

A note on terminology: the repository and code use names such as `phase7.py`, `phase8.py`, etc. Those are historical stage names. In this document they are called **experiment groups** or **stages**, and the individual experiments are called **E1, E2, …** exactly as they appear in `reports/results.csv`.

**Verification.** Every quantitative claim in this document was checked against the repository artefacts: `reports/results.csv` (759 logged rows), `models/final_config.json` (frozen thresholds and test metrics), `reports/app_validation.json` (20-trace check and latency), `data/processed/splits/seed_*.json` (split sizes), and the code paths cited in Appendix D. Where the report and the frozen configuration disagree — notably the PCA variance target — the discrepancy is stated explicitly in Appendix B.16 rather than smoothed over.

---

## Contents

- [0. The project in one page](#0-the-project-in-one-page)
- [1. Assignment mapping](#1-assignment-mapping)
- [2. Problem, paradigm, and scope](#2-problem-paradigm-and-scope)
- [3. Data](#3-data)
- [4. Preprocessing and feature engineering](#4-preprocessing-and-feature-engineering)
- [5. The models](#5-the-models)
- [6. Experimental protocol and training sessions](#6-experimental-protocol-and-training-sessions)
- [7. Model selection](#7-model-selection)
- [8. Final test and error analysis](#8-final-test-and-error-analysis)
- [9. Explainability](#9-explainability)
- [10. Semi-supervised and self-supervised experiments](#10-semi-supervised-and-self-supervised-experiments)
- [11. Deployment and the app](#11-deployment-and-the-app)
- [12. Reproducibility](#12-reproducibility)
- [13. Limitations, ethics, and responsible use](#13-limitations-ethics-and-responsible-use)
- [14. Viva questions and answers](#14-viva-questions-and-answers)
- [15. Glossary](#15-glossary)
- [Appendix A. Formulas](#appendix-a-formulas)
- [Appendix B. Exact configurations and numbers](#appendix-b-exact-configurations-and-numbers)
- [Appendix C. One-page oral narrative](#appendix-c-one-page-oral-narrative)
- [Appendix D. File and claim cross-reference](#appendix-d-file-and-claim-cross-reference)

---

## 0. The project in one page

### The problem

A computer runs software by asking the operating system to perform **system calls** (`read`, `open`, `write`, `socketcall`, `mmap2`, …). A trace is the ordered list of those calls made by one process or session. Normal software has a recognisable rhythm. An intrusion often produces a sequence that normal software rarely or never produces.

TraceGuard asks a simple question:

> Given a new sequence of system calls, how unusual is it compared with what normal software usually does?

It answers with a **continuous anomaly score**, a **verdict** at a chosen threshold, and an **explanation** showing which transitions were surprising.

### The method in one sentence

We learn the probability of the next system call given the previous five, using **only normal training traces**, and score a new trace by the **average surprise** of its transitions:

```text
score(trace) = (1/n) · Σ  −ln P( next_call | previous_five_calls )
```

The champion is a **smoothed order-5 Markov chain** with **add-α smoothing** and **backoff**, trained on normal traces only. The alarm threshold is the **95th percentile of normal validation scores**.

### The headline result

| Quantity | Value |
|---|---|
| Dataset | ADFA-LD, 5,951 system-call traces |
| Training data | about 2,000 unique normal traces per seed; **zero attacks** |
| Validation | 1,041 normal + 223 attack traces |
| Test | 1,041 normal + 523 attack traces |
| Champion | order-5 Markov chain, α = 0.01, backoff, mean aggregation |
| Validation PR-AUC | **0.576 ± 0.021** |
| Test PR-AUC | **0.754 ± 0.023** |
| Test ROC-AUC | **0.867 ± 0.008** |
| Precision at threshold | **0.810** |
| Recall at threshold | **0.371 ± 0.026** |
| False-positive rate | **4.4%** |
| Threshold | **2.9798** (validation q95) |
| App latency | median **0.96 ms**, p95 **1.75 ms** per 351-call trace |
| App reproducibility | **20/20** verdicts, maximum score difference **0.0** |

The most important honesty statement is this: **at a realistic 1% attack prevalence, the same detector has a precision of about 7.9%** (7.6% for the improved champion), because false positives dominate when attacks are rare. TraceGuard is a **triage tool**, not an autonomous blocker.

> **Phase 14 addendum — post-report improvement.**
> The body of this guide documents the original, fully validated **order-5
> baseline** experiments. After the report was frozen we ran a separate,
> leak-free improvement cycle: configs were selected on validation only, seeds
> 0–4, and the test set was compared once afterwards. The improved champion is
> an **order-8 Markov chain with hierarchical interpolation** (α = 1.0):
> validation PR-AUC 0.576 → **0.595** (+0.019, 5/5 seeds), test PR-AUC
> 0.754 → **0.767** (+0.013, 5/5 seeds), test ROC-AUC 0.867 → **0.877**. The
> new frozen threshold is **3.3841**; the bundle is **28.6 MB** and median
> inference is **2.16 ms** (p95 3.18 ms). kNN (SVD 96%) and PCA (normalised
> residual) improved on validation but did **not** transfer to test, so the
> runner-up keeps its original kNN config and PCA remains a study only. Full
> evidence: `reports/improvement_cycle.csv` and
> `reports/improvement_summary.md`; serving config:
> `models/final_config.json`. No test number chose a hyperparameter.

### What makes the project complete

It is not only a model. It contains:

1. a verified public dataset and a second transfer dataset;
2. a leak-free split protocol with duplicate handling;
3. five feature representations and ablation evidence;
4. eight classical detectors, not one;
5. more than 750 logged experiments;
6. a frozen selection rubric and a single final test;
7. per-family, per-length, and per-prevalence error analysis;
8. an exact explanation layer;
9. a deployed Streamlit app with demo, paste, upload, batch, and validation modes;
10. a reproducibility check that the deployed app returns the same scores as the frozen bundle.

### The one-sentence defence

> “Normal software has a grammar; intrusions often speak ungrammatical system-call sequences. We learn that grammar from normal traces only, score a trace by its average surprise, calibrate the alarm on validation normals, explain the score transition by transition, and deploy the frozen model in an app that reproduces the reported numbers exactly.”

---

## 1. Assignment mapping

The assignment asks for six things. The table maps each requirement to what we actually did and where the evidence lives.

| # | Requirement | What TraceGuard does | Evidence |
|---|---|---|---|
| 1 | Choose an ML application based on unsupervised, semi-supervised, weakly supervised, or self-supervised learning | **Unsupervised one-class anomaly detection** is the core. The Markov chain is trained with a **self-supervised next-call objective** (the next call is the label, taken from the sequence itself). A **semi-supervised** experiment (self-training and label spreading) is included as a stress test. Trace labels are used only for evaluation and for the semi-supervised experiment. | Sections 2, 5, 10; `src/models.py`, `src/phase10.py` |
| 2 | Search for one or multiple datasets in the domain | **ADFA-LD** is the primary dataset; **HDFS Loghub** is the secondary transfer dataset. Both sources, checksums, file counts, and licence notes are recorded. | Section 3; `data/README.md` |
| 3 | Apply preprocessing appropriate to the domain and the methods | Parsing, vocabulary fitting, UNK mapping, five representations (A, A_idf, B2, B3, AB, C), trace-level extras, MaxAbs/Standard scaling, truncated SVD, and train-only fitting. | Section 4; `src/features.py` |
| 4 | Conduct multiple training sessions by varying algorithms or hyperparameters | 759 logged experiment rows: six one-class model families, an HMM, a Markov chain, representation ablations, scaler/reducer ablations, order and aggregation studies, threshold studies, learning curves, leave-one-type-out, HDFS transfer, and semi-supervised methods. | Section 6; `reports/results.csv` |
| 5 | Deploy the best model in an application that predicts on new user samples | A four-tab **Streamlit** app: Analyze (demo/paste/upload), Batch (CSV or many `.txt`), Validation (20-trace reproducibility + latency), Method & limits. Frozen bundles are committed, so no training is needed at runtime. | Section 11; `app/streamlit_app.py`, `app/core.py` |
| 6 | Write a report presenting the theory | A 36-page PDF with 18 figures, a plain-English theory body, a glossary, a reproducibility appendix, and a mathematical appendix covering the detector scores, semi-supervised procedures, and metrics. This document is the detailed companion. | `reports/TraceGuard_Report.pdf`, `reports/TraceGuard_Report.html` |

### The six requirements in the language of a defence

1. **“What kind of learning is it?”**
   It is primarily **unsupervised anomaly detection**: the model sees only normal traces at fit time and never sees an attack label. The Markov chain’s training objective is also **self-supervised**: it predicts the next token from the previous tokens, so the supervision comes from the sequence itself. The project additionally contains a **semi-supervised** experiment (few labels plus unlabeled data) and discusses **weak supervision** (trace-level labels) as an alternative that we deliberately did not use for the champion.

2. **“Which dataset and why?”**
   ADFA-LD is a public host-based intrusion-detection benchmark with real system-call traces and six attack families. It is small enough to run many controlled experiments on a CPU, and it has a well-known duplicate problem that lets us demonstrate leakage awareness. HDFS is a second corpus with a different alphabet (log-template ids) used only to test transfer.

3. **“What preprocessing did you apply and why?”**
   Raw traces are variable-length integer sequences. We parse and validate them, build a training-only vocabulary, map unseen ids to an `<UNK>` bucket for vector models, create relative-frequency and n-gram representations, add trace-level features, scale with MaxAbs, and compress with truncated SVD for distance/density models. Every transformer is fit on training rows only.

4. **“How did you vary training?”**
   We ran grid searches over each model’s hyperparameters, then varied the representation, the scaler, the reducer, the Markov order, the aggregation rule, the threshold strategy, and the training-set size. We repeated every split with five seeds and reported mean and standard deviation. We also ran leave-one-attack-type-out and a second dataset.

5. **“Where is the deployment?”**
   The frozen champion and runner-up are stored as `joblib` bundles in `models/`. The Streamlit app loads them once, validates user input, scores it, shows the verdict and threshold, plots per-transition surprise, lists suspicious segments, supports batch CSV, and includes a reproducibility tab. The entry point is `app/streamlit_app.py`.

6. **“What does the report contribute?”**
   The report is not a library tour. It states the protocol before the results, separates validation from test, reports negative results, prices the duplicate problem, shows the prevalence cliff, and explains every alarm. The mathematical appendix gives the formulas behind the scores.

---

## 2. Problem, paradigm, and scope

### 2.1 The task

We observe a **trace**:

```text
T = (s₁, s₂, …, sₙ),   sₜ ∈ {0, 1, 2, …}
```

Each `sₜ` is a system-call id. The trace length `n` varies from a few calls to several thousand. The label `y ∈ {0, 1}` is known only at the trace level: `0` = normal, `1` = attack. The attack family (Adduser, Hydra_FTP, …) is also known for evaluation, but **not used to fit the champion**.

We want a scoring function

```text
f(T) → ℝ
```

such that attacks tend to receive higher scores than normal traces, plus a threshold `t` such that

```text
ŷ(T) = 1 if f(T) ≥ t else 0.
```

The output is not a class probability. It is an **anomaly score** whose scale is model-specific. The threshold turns the score into a decision.

### 2.2 Why anomaly detection rather than ordinary classification

A supervised classifier would need labelled attacks for every attack family it must detect. That is a bad fit for intrusion detection for four reasons.

1. **Novel attacks are the point.** A classifier trained on the six ADFA-LD families may learn those families and fail on a seventh. An anomaly detector learns what normal looks like and can, in principle, flag something it has never seen.
2. **Labels are scarce and expensive.** Real attacks are rare, and labelling a whole trace as “attack” does not say which calls were malicious.
3. **Class imbalance is extreme.** Only 12.5% of ADFA-LD traces are attacks; in a real network the attack rate is far lower. A classifier that optimises accuracy can score well by saying “normal” almost always.
4. **The negative class is broad.** “Normal” includes many legitimate workloads. A one-class model can be trained on a large normal sample without inventing negative examples.

So the champion is trained on **normal traces only**. Attacks appear only in validation and test, and only for measuring performance. This is the defining property of **one-class / anomaly-detection** learning.

### 2.3 Where TraceGuard sits in the learning taxonomy

| Paradigm | Definition | Where it appears in TraceGuard |
|---|---|---|
| **Unsupervised** | No labels at fit time; find structure or outliers. | PCA reconstruction, Gaussian mixture, kNN distance, LOF, Isolation Forest, One-Class SVM. All fit on normal training traces only. |
| **Self-supervised** | The data supplies its own supervision signal. | The Markov chain predicts the next call from the previous calls. The “label” for each position is the next token in the same trace. No human annotation is used. The HMM’s EM training is also unsupervised/self-supervised in spirit. |
| **Semi-supervised** | A small labelled set plus a large unlabelled set. | Experiment E10: a few validation attacks and an equal number of normals are revealed; self-training and label spreading use them together with unlabelled traces. The champion itself is not semi-supervised. |
| **Weakly supervised** | Labels are coarse, noisy, or indirect. | The dataset gives one label per trace, not per call. Attack-family labels are coarser still. We use these labels for evaluation, not to train the champion. A supervised random forest on trace labels is included only as an upper-bound reference in E10. |
| **Association** | Find items or events that co-occur. | The Markov chain is a **probabilistic sequence-association** model: it estimates which call tends to follow which context. It is not Apriori/FP-growth frequent-itemset mining. See Section 2.4. |

### 2.4 Association, Markov, and what we did not do

The assignment mentions “association” as one possible unsupervised technique. It is worth being precise.

- **Association-rule mining** (Apriori, FP-growth) finds rules such as `{open, read} → {close}` with support, confidence, and lift. It treats a trace as a basket of items and usually ignores order.
- **A Markov chain** estimates `P(next | context)`. It is also an association model — it associates a next call with a context — but it is **conditional, sequential, and probabilistic**. It keeps order, which is exactly the signal we need.

We did **not** run Apriori. We can say:

> “We used sequence association rather than frequent-itemset association. The Markov chain is the sequential version: instead of asking which calls co-occur in a trace, it asks which call tends to follow a given five-call context. That preserves order, which the ablations show is the signal that matters.”

If a supervisor asks why not Apriori, the honest answer is: association rules would produce interpretable co-occurrence patterns, but they do not naturally produce a calibrated per-trace anomaly score, and they discard the order that separates a web shell from ordinary web traffic. The Markov chain gives us both a score and an exact per-transition explanation.

### 2.5 What “normal” means, and the assumptions we are making

The whole method rests on a few assumptions:

1. **Normal behaviour is repetitive enough to learn.** The EDA shows a Zipf-like call distribution and strong transition structure. If normal were pure noise, the Markov chain would have nothing to learn.
2. **Attacks deviate in sequence, not only in frequency.** The per-family results support this: sequence-aware models beat order-blind models on unseen families.
3. **The training normals are representative of deployment normals.** This is the weakest assumption. A new server, a software update, or a new workload can shift the normal distribution.
4. **The future resembles the past.** The evaluation is static. There is no drift adaptation.
5. **A trace is the right unit.** We score a whole trace. An intrusion that occupies a small fraction of a very long trace can be diluted; this is measured in Section 8.6.

These assumptions are not hidden. They become the limitations in Section 13.

### 2.6 Constraints and success criteria

The project was deliberately constrained:

- **Classical ML only**, no deep learning. The data is small (about 2,000 training normals), the compute is CPU-only, and interpretability matters.
- **A single frozen model** must be deployable without retraining.
- **Reproducibility** must be checkable: the app must return the same scores as the frozen bundle.
- **Honesty** matters more than a flattering number: validation and test are separated, duplicates are discussed, and negative results are reported.

Success is not “the highest possible accuracy”. Success is a **measured, explained, reproducible detector** with a clear operating point and a clear statement of when it fails.

---

## 3. Data

### 3.1 ADFA-LD: the primary dataset

**ADFA-LD** is a public host-based intrusion-detection dataset from UNSW Canberra (Creech & Hu, 2013). It was collected on a 32-bit Ubuntu 11.10 server providing web and database services. Each file is one trace: a space-separated list of system-call numbers.

The canonical folder structure is:

```text
ADFA-LD/
├── ADFA-LD+Syscall+List.txt     # syscall id → name mapping shipped with the dataset
├── Training_Data_Master/        #   833 normal traces
├── Validation_Data_Master/      # 4,372 normal traces
└── Attack_Data_Master/          #   746 attack traces in 60 subfolders
                                 #   (6 attack types × 10 rounds)
```

We used two mirrored copies and cross-checked them:

| Source | Role |
|---|---|
| GitHub mirror `verazuo/a-labelled-version-of-the-ADFA-LD-dataset` | Primary extracted copy |
| Kaggle `yianqaq/adfa-ld` | Cross-check copy |
| UNSW project page | Original publisher / citation |

The cross-check found **5,952 files in each copy with zero byte differences** on all common files. The Kaggle copy had one extra macOS `.DS_Store` file, which was ignored. After parsing, the dataset contains **5,951 valid traces**: 5,205 normal and 746 attack. There are no empty, corrupted, or non-integer traces.

### 3.2 What one trace looks like

A trace is just integers:

```text
11 6 6 12 33 33 45 33 33 33 45 33 33 33 45 33 33 33 45 ...
```

There are no arguments, file paths, user ids, process ids, or timestamps in the modelling input. The only information is the **ordered sequence of syscall ids**.

That is both the strength and the limitation:

- **Strength:** the sequence is compact and directly reflects behaviour.
- **Limitation:** `open("/etc/passwd")` and `open("/var/log/syslog")` are the same token. The model cannot see intent, only context.

### 3.3 Counts and attack families

| Split folder | Label | Traces |
|---|---|---:|
| `Training_Data_Master` | normal | 833 |
| `Validation_Data_Master` | normal | 4,372 |
| `Attack_Data_Master` | attack | 746 |
| **Total** | | **5,951** |

Attack families:

| Family | Traces | What it simulates |
|---|---:|---|
| Adduser | 91 | A hidden account is added — a privilege-escalation foothold. |
| Hydra_FTP | 162 | FTP password brute force driven by Hydra. |
| Hydra_SSH | 176 | SSH password brute force — the largest family. |
| Java_Meterpreter | 124 | Meterpreter running inside a Java process, largely in memory. |
| Meterpreter | 75 | An interactive attacker shell inside the host. |
| Web_Shell | 118 | Commands executed through an uploaded PHP backdoor. |

Overall attack prevalence is **746 / 5,951 = 12.5%**. The six families are uneven, which matters for per-family recall and for the error analysis.

### 3.4 The i386 syscall table

ADFA-LD is 32-bit software. Its syscall ids follow the **i386** table, not x86-64 and not the generic header shipped with some mirrors.

This matters. For example:

- id `168` is `poll` on i386;
- id `192` is `mmap2` on i386;
- id `195` is `stat64` on i386.

On x86-64 those numbers mean different calls. If we used the wrong table, every explanation in the app would be plausible but wrong.

We verified all **175 distinct ids** against the authoritative Linux `arch/x86/entry/syscalls/syscall_32.tbl`: **175/175 matched, zero unmatched**. The maximum id is 340 (`open_by_handle_at`), consistent with a 2011 kernel.

Two useful facts from the mapping:

- **174 distinct ids appear in normal traces.** The 175th, `rt_sigreturn` (id 173), appears only in Java_Meterpreter traces. This is a real security signal — `rt_sigreturn` is the primitive behind sigreturn-oriented programming — but one id is far too little to build a detector on.
- The most frequent calls are ordinary web/database work: `read` (389,696 occurrences), `open` (277,363), `poll` (229,143), `close` (181,725), `stat64` (178,748), `mmap2` (158,893), `clock_gettime` (154,344), `write` (105,379). The dataset contains 2,747,550 syscalls in total.

### 3.5 Exploratory findings

The EDA drove the modelling choices. The main findings:

1. **Severe class imbalance.** 12.5% attacks overall. Accuracy is a misleading metric. A model that always says “normal” is 87.5% accurate on the full dataset and 82.4% accurate on validation, while catching nothing.
2. **Trace length overlaps.** Median length is 343 calls; the longest trace is 4,494. Normal and attack length distributions overlap heavily, so length alone is not a detector. The tall spike near 343 is the duplicate cluster, not a population of similar attacks.
3. **A small, closed vocabulary.** Only 175 distinct syscall ids. This makes frequency features cheap and stable, but it also means many attacks reuse ordinary calls in unusual orders.
4. **Zipf-like frequencies.** A handful of calls dominate; a long tail is rare. This motivates relative frequencies and smoothing.
5. **Exact duplicates are everywhere.** About 40% of normal files are repeated sequences. This is the single most dangerous property of the dataset (Section 3.6).
6. **Classes overlap in projection.** PCA, t-SNE, and UMAP show local structure but no clean gap. A simple linear boundary will not solve the problem. In the SVD-compressed space, a normal validation trace sits a median **0.06** from its closest normal training trace; an attack sits at **0.40**. At the fifth neighbour the gap narrows to **0.25 vs 0.47**, but it survives. This is why distance-based detection works at all, and why it cannot finish the job alone.
7. **One attack-only call.** `rt_sigreturn` is exclusive to Java_Meterpreter, but relying on a single id would be brittle and would not generalise.

### 3.6 The duplicate trap

This is the most important data-quality issue in the project.

- **5,205 normal files contain only 3,122 unique sequences.** That means **2,083 files are extra copies** of a sequence already present — about **40%**.
- If we count every trace that belongs to a duplicate group, including the first copy, **2,467 of 5,205 normal traces (47.4%)** are in a group.
- Attacks are cleaner: **746 files, 732 unique sequences** — 14 duplicate copies.

Why this is dangerous:

If we split randomly, the same sequence can land in training and test. The model then looks like it generalises when it has merely memorised. A test score can be inflated by exact copies of training traces.

The split protocol therefore **deduplicates the training side**. It keeps duplicates in validation and test, matching the common ADFA-LD benchmark protocol, but it makes the risk explicit and measures it (Section 3.9 and Section 8.8).

### 3.7 The split protocol

All experiments use one frozen, leak-free protocol, implemented in `src/data.py` and repeated for seeds 0–4.

**Normals:**

1. Pool **all** normal traces (training + validation folders).
2. Shuffle with `numpy.random.RandomState(seed)`.
3. Split **60% train / 20% validation / 20% test**.
4. Deduplicate the **training** pool: keep the first occurrence of each exact token sequence. Log how many were removed.
5. Do **not** deduplicate validation or test in the standard protocol. This is deliberate: it matches the common benchmark and is the setting in which the duplicate risk is visible.

**Attacks:**

1. For each attack family, shuffle its traces with the same seed.
2. Put **30% in validation** and **70% in test**, stratified by family.
3. Guarantee at least one trace on each side for every family.
4. **No attack ever enters training.**

**Why 60/20/20 for normals and 30/70 for attacks?**

- Normals are plentiful (5,205), so 60/20/20 gives about 2,000 training normals, 1,041 validation normals, and 1,041 test normals.
- Attacks are scarce (746). A 60/20/20 split would leave only about 149 attacks in test. The 30/70 split keeps enough test attacks per family for a stable per-family recall estimate (53–123 per family).
- The cost is that the test set becomes **attack-heavy**: 523 / 1,564 = **33.4% attacks**, versus 12.5% in the full dataset and 17.6% in validation. This raises the PR-AUC baseline and inflates precision. It is reported explicitly, not hidden.

**Leakage checks:**

`check_split` asserts:

- no `trace_id` appears in two splits;
- every id is known;
- training contains only normals;
- every attack family appears in validation + test;
- the split sizes are as expected.

The split files are frozen as JSON in `data/processed/splits/seed_{0..4}.json`. Every experiment loads these files; no experiment re-splits the data.

### 3.8 Split sizes and what varies

| Seed | Train normal | Val normal | Test normal | Val attack | Test attack | Train duplicates removed |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2,003 | 1,041 | 1,041 | 223 | 523 | 1,120 |
| 1 | 2,034 | 1,041 | 1,041 | 223 | 523 | 1,089 |
| 2 | 1,994 | 1,041 | 1,041 | 223 | 523 | 1,129 |
| 3 | 1,987 | 1,041 | 1,041 | 223 | 523 | 1,136 |
| 4 | 2,009 | 1,041 | 1,041 | 223 | 523 | 1,114 |

The training size varies slightly because duplicate removal depends on which copies land in the training pool. Validation and test sizes are fixed by construction.

### 3.9 The strict duplicate sensitivity

The standard protocol keeps validation/test copies of training traces. To measure how much that flatters the result, we built a **strict variant**:

- remove every validation/test normal trace whose exact sequence already exists in training;
- keep all 523 test attacks;
- recompute the threshold on the cleaned validation set;
- evaluate on the cleaned test set.

On seed 0 this removes **43.1% of test normals** and **44.5% of validation normals**. Across the five seeds the strict test set averages about **578 normals** (range 565–592), so attack prevalence rises from 33.4% to about **47.5%**.

The result is in Section 8.8. The short version: the ranking survives, but the operating point moves. The threshold rises from **2.98 to 3.49**, and recall at q95 falls from **37.1% to 26.7%**. The conservative reading is therefore **one detection in four**, not one in three.

### 3.10 HDFS: the secondary dataset

**HDFS** (Loghub) is a log-anomaly dataset. Each block has a sequence of log-template ids and a label: normal or anomalous. It is used **only for transfer**, not for training the champion.

| Property | Value |
|---|---|
| Blocks in the subsample | 66,838 |
| Normal blocks | 50,000 (seeded sample) |
| Anomalous blocks | all 16,838 |
| Attack prevalence | 25.2% |
| Distinct event ids | 29 |
| Trace length | 2–284 events; median 19 |
| Exact duplicate blocks | 59,152 repeat copies (88%) |

The files used are preprocessed:

- `Event_traces.csv` — `BlockId → EventId` sequence;
- `anomaly_label.csv` — `BlockId → Normal/Anomaly`;
- `HDFS.log_templates.csv` — event id → template text (for explanation).

Caution: `Event_traces.csv` also has a `Label` column (“Success”), which is a job-status label, not the anomaly label. We ignored it.

**The duplicate problem is worse here.** Of 50,000 normal blocks, only **3,564 sequences are unique** — about 93% are exact copies. Under the standard split (dedupe training only), **94.3% of validation and test normal sequences already appear in training**. A model can score them from memory.

To measure the effect, we built a **leak-free HDFS variant**:

- deduplicate by `(label, token sequence)` **before** splitting;
- one representative per sequence: **3,564 normal + 4,124 attack = 7,688 blocks**;
- then apply the same 60/20/20 + 30/70 recipe with its own frozen split files.

The leak-free corpus is **53.6% attacks**, so PR-AUC is not comparable across the two variants. Recall at a fixed false-positive rate is the honest comparison. The results are in Section 6.7.5.

### 3.11 Dataset limitations

Even before modelling, the data limits what we can claim:

- **No arguments or context.** The trace records which call ran, not its arguments, path, user, or process tree.
- **ADFA-LD scope.** i386 system calls from 2011, one host, six attack families, 175 ids. Modern systems and modern attacks are not represented.
- **Small attack sample.** 523 test attacks, 53–123 per family. A binomial margin is about ±4 points overall and ±9–12 per family. Differences of two or three points between models are noise.
- **Label ambiguity.** Labels come from the attack tool that generated the trace; normals come from a limited workload set. Some hostile-looking normal work is labelled negative, and vice versa.
- **Static evaluation.** Train and test are frozen snapshots. Software updates and drift are not represented.
- **Duplicate familiarity.** 43% of test normals were seen in training under the standard split. The standard-split numbers are optimistic; the strict row is the lower bound.

---

## 4. Preprocessing and feature engineering

### 4.1 Parsing and validation

The raw dataset is a directory tree of text files. `src/data.py` parses each file once and caches a DataFrame with these columns:

| Column | Meaning |
|---|---|
| `trace_id` | Stable id: the relative path, e.g. `Attack_Data_Master/Adduser_5/UAD-Adduser-5-1613.txt` |
| `tokens` | `list[int]` of syscall ids |
| `length` | `len(tokens)` |
| `label` | `0` = normal, `1` = attack |
| `attack_type` | `"normal"` or one of the six family names |
| `source_folder` | Which master folder the trace came from |

The parse sanity checks confirm:

- no empty traces;
- no non-integer tokens;
- no corrupted files;
- the expected counts per folder and per attack family;
- the vocabulary size and duplicate statistics.

The app uses a separate parser, `parse_trace_text` in `app/core.py`, because user input is not a file tree. It accepts whitespace, commas, semicolons, or newlines; strips `#` comments; tolerates a copied CSV header; rejects non-integers, negative ids, and traces longer than 50,000 calls; and warns on traces shorter than 10 calls or ids never seen in training. The same validation logic is applied to demo traces, pasted text, uploads, and batch rows.

### 4.2 The train-only rule

Every preprocessing step that learns anything is fit on **training traces only**:

- vocabulary;
- UNK id;
- IDF weights;
- n-gram vocabulary;
- scaler statistics;
- SVD components;
- PCA mean and axes;
- GMM parameters;
- kNN stored training vectors;
- Markov transition counts;
- HMM parameters.

Validation and test are only transformed, never used to fit. This is the single most important guard against optimistic results. If we fit a scaler on all data, the validation score would be slightly optimistic; if we fit SVD on all data, the leakage would be worse; if we selected the vocabulary using test traces, the model would see the future.

The feature builder caches each matrix under a tag that includes dataset, representation, scaler, reducer, train fraction, and seed, so a cached full-training matrix is never confused with a 10%-training matrix or another split.

### 4.3 Vocabulary and UNK

For representations A and B, the vocabulary is the sorted set of syscall ids seen in training. An extra reserved id is chosen as

```text
unk_id = max(vocabulary) + 1
```

At transform time, any id not in the training vocabulary is mapped to `unk_id`. The model therefore always sees a valid column, even for a syscall it has never seen.

Why this matters:

- A new kernel version may introduce a syscall id that did not exist in 2011.
- A typed or pasted trace may contain an invalid id.
- The model should not crash; it should acknowledge the unknown and treat it with a learned bucket.

For representation C (raw sequences used by Markov/HMM), the app does **not** silently map to `<UNK>`; the Markov chain uses add-α smoothing and backoff, and the app warns that the id was never seen. This is a deliberate difference: the sequence model can still use the surrounding context, while the vector model needs a fixed column.

In a typical seed, **169 of the 175 ids** survive into the training vocabulary. The six missing ids are rare enough to be handled by the unknown bucket. Normal traces contain 174 distinct ids; the 175th (`rt_sigreturn`) appears only in Java_Meterpreter.

### 4.4 Representation A — bag of calls

Representation A turns a trace into a fixed-length vector of **relative frequencies** over the training vocabulary, plus three trace-level features.

For a trace with `n` tokens and vocabulary size `V` (including the UNK column):

```text
x_j = count(call j in trace) / n          for j = 1 … V
```

The three extras are:

```text
log1p(length) = ln(1 + n)
n_distinct    = number of distinct ids in the trace
unk_ratio     = count(UNK) / n
```

A typical width is **173 features**: 169 vocabulary ids + 1 UNK column + 3 extras.

Why relative frequencies rather than raw counts?

- Traces have different lengths. A 2,000-call trace would otherwise dominate a 200-call trace simply because it has more of everything.
- Dividing by length makes the vector a composition: “what fraction of this trace is `read`?”
- The three extras restore some information that normalisation removes: very short traces, very diverse traces, and traces full of unknown ids are all unusual in their own way.

Worked example for the fragment `read → open → read → poll → close` (ids `3, 5, 3, 168, 6`):

```text
read  : 2/5 = 0.40
open  : 1/5 = 0.20
poll  : 1/5 = 0.20
close : 1/5 = 0.20
length extra      = ln(6)      = 1.79
n_distinct extra  = 4
unk_ratio extra   = 0
```

The vector is sparse: most of the 173 columns are zero. The implementation keeps it as a SciPy CSR matrix.

**What A keeps:** how much of each call the trace contains, plus coarse length/diversity.
**What A loses:** order. `read → open → close` and `close → open → read` produce the same vector.

### 4.5 Representation A_idf — down-weighting ubiquitous calls

A_idf is the same as A, but each frequency is multiplied by an inverse-document-frequency weight fitted on training traces:

```text
idf_j = ln( (1 + N) / (1 + df_j) ) + 1
x_j   = frequency_j × idf_j
```

where `N` is the number of training traces and `df_j` is the number of training traces containing call `j`.

The `+1` smoothing avoids division by zero and keeps every weight positive. A call that appears in every trace gets a weight near 1; a rare call gets a larger weight.

Why include it? Because common calls such as `read`, `poll`, and `clock_gettime` dominate Euclidean and cosine distances. IDF is the standard way to say “a rare call is more informative than a ubiquitous one.”

Why didn't it win? The grid and the final selection favoured plain A for kNN and GMM. IDF can amplify rare but irrelevant calls, and the SVD already reweights directions by variance. A_idf remains implemented and reproducible, but it is not the selected representation.

### 4.6 Representations B2 and B3 — pairs and triples of calls

B2 counts **bigrams**: adjacent pairs of calls. B3 counts **trigrams**.

The implementation:

1. maps unseen ids to UNK;
2. builds a `CountVectorizer` with `ngram_range=(2, 2)` (or `(3, 3)`);
3. keeps the **top 1,000 n-grams** by training frequency (ties broken lexicographically);
4. normalises each trace by its length.

For a trace of length `n`, a bigram count is divided by `n`, not by `n − 1`, so the vector is a relative frequency and remains comparable across lengths.

B2 has **1,000 features** and is about **94% zeros**. It keeps local order — `read → open` is different from `open → read` — but it still loses long-range structure. B3 keeps a little more context but is sparser and noisier; it was tested in the representation ablation but did not beat B2 for the selected models.

Why top 1,000? The full bigram vocabulary is at most `175 × 175 = 30,625`, but most pairs never occur. Keeping the most frequent 1,000 controls dimensionality and noise. The selection is fit on training only.

### 4.7 Representation AB — fusion

AB concatenates A and B2 with a scikit-learn `FeatureUnion`. The result has **173 + 1,000 = 1,173 features**: global call composition plus local pairs.

The idea is that the two views might complement each other: A captures “this trace is 40% read”, B2 captures “read is followed by open unusually often.” In practice, AB did not beat the best single representation for the four models tested in E2. It remains a useful ablation: it shows that simply adding features does not automatically improve a detector, especially when the added features are sparse and the model is distance-based.

### 4.8 Representation C — the sequence itself

C does not vectorise at all. It returns the **UNK-mapped raw token sequence**:

```text
[3, 5, 3, 168, 6, …]
```

This is the representation used by the Markov chain and the HMM. It keeps:

- order;
- context;
- rhythm;
- variable length.

It loses nothing in principle, but it requires a model that can consume sequences. That is why the champion is a sequence model.

### 4.9 Which representation each model uses

The representation is not a universal best; it is part of the model choice. The selected configurations are:

| Model | Representation | Scaler | Reducer | Why |
|---|---|---|---|---|
| Markov | C (raw sequence) | MaxAbs (inert) | None | The model needs the order. |
| HMM | C (raw sequence) | MaxAbs (inert) | None | Same. |
| kNN | A (relative frequencies) | MaxAbs | SVD 95% | Distance needs a compact, scaled vector. |
| PCA reconstruction | B2 (bigrams) | MaxAbs | None (PCA itself) | Reconstruction on local-order counts. |
| GMM | A | MaxAbs | SVD 95% | Density estimation needs a low-dimensional, well-scaled space. |
| One-Class SVM | A | MaxAbs | SVD 95% | RBF boundary needs scaling and fewer dimensions. |
| LOF | B2 | MaxAbs | SVD 95% | Local density on bigram counts. |
| Isolation Forest | B2 | MaxAbs | None | Tree splits on bigram features. |

A note on the MaxAbs column for C: the sequence models do not consume a feature matrix, so the scaler is technically inert. It is kept in the configuration for cache tags and for a uniform experiment interface. This is a code-level detail, not a modelling claim.

### 4.10 Scaling

Three options were implemented:

| Name | Formula | Properties |
|---|---|---|
| `none` | `x' = x` | No change. |
| `standard` | `x' = x / σ_j` (no centring) | Sparse-safe; rare features with small σ are amplified. |
| `maxabs` | `x' = x / max_i abs(X_ij)` | Maps each feature into `[−1, 1]`; zeros stay zero. |

Why `StandardScaler(with_mean=False)` rather than ordinary standardisation?

Ordinary standardisation subtracts the mean. Subtracting a dense mean from a sparse matrix makes it dense, which is expensive and destroys the sparsity that makes the count data tractable. The implementation therefore divides by the standard deviation without centring. It is not the same as full standardisation, but it is the sparse-safe version.

Why MaxAbs for the final models?

- It preserves zeros, so sparsity survives.
- It preserves the natural frequency scale; a feature that is 10× more common remains 10× larger after scaling.
- It does not amplify rare features with tiny variance the way standardisation can.
- It is a linear rescale, so it does not change the ranking of values within a feature.

The ablation shows that scaling is not cosmetic. With SVD fixed at 95% on representation A:

- kNN scored **0.176 PR-AUC** when the reducer saw raw counts, and **0.567** when MaxAbs scaling came first.
- One-Class SVM moved from **0.120** with no scaling to **0.330** with standardisation.
- Isolation Forest moved from **0.153** with no scaling to **0.322** with standardisation + SVD.
- LOF moved from **0.270** with no scaling to **0.320** with MaxAbs.
- GMM moved from **0.188** with raw counts + SVD to **0.461** with MaxAbs + SVD.

The algorithm did not change; the geometry did. This is the clearest evidence that **preprocessing is part of the model**.

### 4.11 Truncated SVD

For distance and density models, we compress the feature matrix with **truncated singular value decomposition**:

```text
X ≈ U_k Σ_k V_kᵀ
```

The explained-variance ratio of component `j` is

```text
r_j = σ_j² / Σ_l σ_l²
```

and we keep the smallest `k` such that

```text
Σ_{j=1}^{k} r_j ≥ 0.95.
```

Important details:

- **No centring.** `TruncatedSVD` operates on the sparse matrix directly. It is not the same as PCA with mean subtraction, but it preserves sparsity and finds the dominant directions.
- **Fit on training only.** The components are learned from training rows; validation and test are projected with the same components.
- **Target, not fixed count.** The number of components is chosen by the variance target, not by a hand-picked `k`. On representation A, 95% is reached at **84 components**. On B2, it is reached at **331 components** in the exploratory curve.
- **Code nuance.** The `VarianceReducer` wrapper has a default `max_components=256`. For B2, the 95% target is 331, so a B2 + SVD model would be capped at 256 components by the current wrapper. The selected kNN and GMM use representation A (84 components), so this cap does not affect the final models. If you extend the project to B2 + SVD, raise or remove the cap deliberately.

Why compress at all?

- Distances in 1,000-dimensional sparse space are dominated by a few frequent features and by noise.
- SVD finds the directions of greatest variance, which are often the directions that separate normal workloads.
- Fewer dimensions make kNN and GMM faster and more stable.

Why not compress everything? PCA reconstruction and Isolation Forest worked better on the original bigram space; the reducer is a model-specific choice, not a global rule.

### 4.12 The final pipelines

The selected pipelines, exactly as stored in `models/final_config.json` and the bundles:

```text
Champion Markov:
  representation C (raw token sequence)
  scaler maxabs (inert)
  reducer none
  k = 5, alpha = 0.01, backoff = True, aggregation = "mean"

Runner-up kNN:
  representation A (relative frequencies + 3 extras)
  scaler maxabs
  reducer SVD 95% (84 components)
  k = 1, metric = "cosine"

PCA candidate:
  representation B2 (top 1,000 bigrams)
  scaler maxabs
  reducer none (the PCA scorer keeps 99% variance internally)
  var_target = 0.99

GMM candidate:
  representation A
  scaler maxabs
  reducer SVD 95%
  n_components = 8, covariance_type = "full", reg_covar = 1e-5

One-Class SVM candidate:
  representation A
  scaler maxabs
  reducer SVD 95%
  nu = 0.01, gamma = 0.001, kernel = "rbf"

LOF candidate:
  representation B2
  scaler maxabs
  reducer SVD 95%
  n_neighbors = 20, metric = "euclidean", novelty = True

Isolation Forest candidate:
  representation B2
  scaler maxabs
  reducer none
  n_estimators = 300, max_samples = "auto"

HMM candidate:
  representation C
  scaler maxabs (inert)
  reducer none
  n_components = 20, n_iter = 10, emissionprob_prior = 1.1
```

### 4.13 What the ablations taught us

Two experiment groups isolate preprocessing:

**E2 — representation ablation.** For Isolation Forest, One-Class SVM, GMM, and PCA, we compared A, B2, B3, and AB with the best hyperparameters per representation. The table below is the **seed-0 P7 grid** (one fit per cell), which is how the per-representation configuration was chosen:

| Model | Best representation | Validation PR-AUC (seed 0) |
|---|---|---:|
| One-Class SVM | A | 0.255 |
| GMM | A | 0.461 |
| PCA reconstruction | B2 | 0.508 |
| Isolation Forest | B2 | 0.177 |

Across five seeds (E2), the same ordering survives for Isolation Forest (A 0.164, B2 0.185), PCA (A 0.370, B2 0.521, AB 0.520), and One-Class SVM (A and B2 both 0.263). GMM's A and B2 are within noise (0.392 vs 0.397), which is consistent with its weak overall result. The best representation is model-dependent; there is no universal “best features”.

**E3 — scaler × reducer ablation.** On representation A, seed 0, for five models:

| Model | Configuration | PR-AUC |
|---|---|---:|
| kNN | no scaling + SVD | 0.176 |
| kNN | MaxAbs + SVD | **0.567** |
| kNN | no scaling, no reducer | 0.593 |
| One-Class SVM | no scaling | 0.120 |
| One-Class SVM | standardisation | **0.330** |
| Isolation Forest | no scaling | 0.153 |
| Isolation Forest | standardisation + SVD | **0.322** |
| LOF | no scaling | 0.270 |
| LOF | MaxAbs | **0.320** |
| GMM | raw counts + SVD | 0.188 |
| GMM | MaxAbs + SVD | **0.461** |

The lesson is not “MaxAbs is always best”. The lesson is that **the interaction between representation, scaling, and model is the thing being tuned**. A model compared with the wrong preprocessing is not a fair comparison.

---

## 5. The models

### 5.1 The shared contract

Every detector follows the same interface in `src/models.py`:

```python
model.fit(X, tokens=None)    # fit on training normals only
model.score(X, tokens=None)  # higher = more anomalous
```

`X` is the feature matrix for vector models, or the list of token sequences for sequence models. `tokens` carries the raw sequences for models that need them.

Two implementation conventions matter:

1. **Higher means more anomalous.** Scikit-learn's outlier detectors return “higher means more normal” for some methods. We negate once at the model boundary so that every score in the project has the same orientation.
2. **No attack labels at fit time.** The training set is 100% normal by protocol. The model never sees `y`.

Every model is registered in `MODEL_REGISTRY`, so a new class immediately works with the experiment runner and lands in `results.csv`.

### 5.2 The champion: a smoothed order-5 Markov chain

#### Intuition

A Markov chain assumes the next call depends only on the last `k` calls:

```text
P(s_t | s_1, …, s_{t−1}) ≈ P(s_t | s_{t−k}, …, s_{t−1})
```

Train it on normal traces, and it becomes a map of “what usually happens next” in a healthy system. A normal trace follows well-travelled paths, so its transitions have high probability and low surprise. An intrusion contains transitions the normal data rarely or never produced, so its average surprise rises.

The model is not a classifier of attack types. It is a **language model of normal system-call sequences**.

#### Training: counts

For each training trace, the implementation pads the start with `k` beginning-of-sequence symbols (`BOS = -1`):

```text
spad = [BOS, BOS, BOS, BOS, BOS, s_1, s_2, …, s_n]
```

It then walks every position and counts:

- `ctx[context]`: how many times a context occurred;
- `trans[(context, next)]`: how many times that next call followed that context.

Crucially, it counts **every suffix order from 1 to k**, not only the full order-5 context:

```text
for j in 1 … k:
    context = spad[i−j : i]
    ctx[context] += 1
    trans[(context, next)] += 1
```

Why? Because backoff needs real shorter contexts to fall back on. The order-1 counts are the raw next-call frequencies; the order-2 counts are pair frequencies; and so on. This makes the model a **backoff language model**, not just a sparse order-5 table.

#### Probability with add-α smoothing

For a context `c` and next call `x`:

```text
P(x | c) = ( count(c, x) + α ) / ( count(c) + α · V )
```

where:

- `count(c, x)` is the number of times `x` followed `c`;
- `count(c)` is the number of times `c` occurred;
- `V` is the vocabulary size (number of distinct real calls in training);
- `α = 0.01` is the smoothing strength.

Add-α smoothing reserves a small amount of probability for transitions never seen. Without it, an unseen transition would have probability zero and infinite surprisal. With it, the model says “rare, but not impossible.”

A numerical example. Suppose a context occurred 100 times, the next call occurred 40 times after it, `V = 170`, and `α = 0.01`:

```text
P = (40 + 0.01) / (100 + 0.01 × 170)
  = 40.01 / 101.7
  = 0.3934
surprisal = −ln(0.3934) = 0.933
```

If the same context was seen 100 times but this particular next call was never seen after it:

```text
P = 0.01 / 101.7 = 9.83 × 10⁻⁵
surprisal = −ln(9.83 × 10⁻⁵) = 9.23
```

That is a large surprise, but not infinite. If the context is extremely frequent, the smoothed probability can be even smaller: with `count(c) = 20,000`, an unseen next call has `P ≈ 5 × 10⁻⁷` and surprisal ≈ 14.5. This is why the report can show a 15.2-surprisal transition: a very common context followed by a call it has never produced.

#### Backoff

A full order-5 context is often unseen because the state space is enormous. With 169 vocabulary items, there are `169⁵ ≈ 1.4 × 10¹¹` possible five-call contexts; the training data has only about 700,000 transitions. Most five-grams are unseen.

Backoff handles this:

1. Try the full context of length `k`.
2. If it has never occurred, drop the oldest call and try the suffix of length `k−1`.
3. Continue down to length 1.
4. If even the one-call context is unseen, fall back to the uniform distribution `1/V`.

This is a **hard backoff** (use the longest seen suffix), not an interpolation or Kneser–Ney smoothing. It is simple, fast, and works well on this data.

Important nuance: backoff is triggered when the **context** is unseen. If the context is seen but the particular next call is unseen, the model uses the smoothed probability above, which can be very small. So “backoff” does not cap every surprisal at `ln V`; it only rescues unseen contexts.

#### Scoring a trace

For a trace of length `n`, every position gets a surprisal:

```text
z_t = −ln P(s_t | s_{t−k}, …, s_{t−1})
```

and the trace score is an aggregation of `z`:

| Aggregation | Definition | Meaning |
|---|---|---|
| `mean` | average of all `z_t` | sustained weirdness |
| `max` | largest `z_t` | one weird call |
| `top5_mean` | mean of the 5 largest | a few weird calls |
| `top10_mean` | mean of the 10 largest | a few more |
| `frac_rare` | fraction of `z_t` above `−ln(0.01)` | how often the model is surprised |

The champion uses **mean**. The score is in **nats per transition**, not a probability. A normal trace is mostly predictable, so its average stays low; an intrusion contains a stretch of improbable transitions, which pulls the average up.

The exact formula, with BOS padding, is:

```text
score(T) = (1/n) · Σ_{t=1}^{n} −ln P(s_t | BOS…BOS, s_1, …, s_{t−1})
```

The first `k` positions are conditioned on BOS symbols, so trace starts are modelled too.

#### Why mean instead of max?

A single surprising call is common: a rare file is `stat`ed, a timer fires, a library loads once. Taking the maximum makes the detector jumpy. Averaging asks for **sustained** weirdness, which is much harder to produce by accident.

The experiment agrees:

| Aggregation | Validation PR-AUC | Recall @ 5% FPR |
|---|---:|---:|
| mean | **0.576** | **0.373** |
| frac_rare | 0.513 | 0.369 |
| top10_mean | 0.445 | 0.265 |
| top5_mean | 0.438 | 0.275 |
| max | 0.382 | 0.180 |

Mean is best on both ranking and operating recall. `max` is the weakest: one spike is not enough.

The limitation is equally clear: mean dilutes a localized intrusion in a very long trace. A 2,700-call attack that spends 2,500 calls behaving normally can push its few strange transitions below the threshold. This is measured in Section 8.6.

#### Why order 5?

The order study:

| k (previous calls) | Validation PR-AUC | Recall @ 5% FPR |
|---:|---:|---:|
| 1 | 0.474 | 0.349 |
| 2 | 0.540 | 0.380 |
| 3 | 0.567 | 0.359 |
| 5 | **0.576** | **0.373** |

Ranking improves monotonically with context length; recall at a fixed false-positive rate is roughly flat. Five calls capture short routines rather than isolated pairs. The gain from 3 to 5 is small (0.009), so “order 5” is a reasonable choice, not a dramatic discovery. A larger order would be sparser and more expensive; the backoff is what makes 5 practical.

#### Hyperparameter grid

The Markov grid in `src/phase8.py`:

```text
k ∈ {1, 2, 3, 5}
α ∈ {0.01, 0.1, 1.0}
backoff ∈ {True, False}
aggregation = mean
```

That is 24 configurations on seed 0. The selected configuration is `k=5, α=0.01, backoff=True, mean`.

#### Complexity and memory

- **Training:** one pass over all transitions, counting every suffix order. Roughly `O(k · total_tokens)`.
- **Scoring:** one pass over the trace, `O(n · k)` in the worst case because backoff may try several suffixes.
- **Memory:** only observed n-grams are stored, not the full `V^k` table. The frozen bundle is about **7.1 MB**.
- **Inference:** about **1.36 ms per trace** in the experiment runner; the app's median is about **0.96 ms** for a 351-call trace, including explanation overhead.

#### Why it is exactly explainable

The trace score is the mean of the per-position surprisals. There is no approximation: the explanation is literally the terms that produced the score. For each position, the app can show the transition, the surprisal, and whether it is above the training q95. That is why the Markov champion was chosen not only for accuracy but for **inspectability**.

#### Failure modes

- Long traces dilute localized attacks (mean aggregation).
- A novel but benign workload can produce many rare transitions and trigger a false alarm.
- The model cannot name an attack family; it only says “unusual”.
- The threshold is environment-specific; a q95 from one normal sample may not transfer.
- Very short traces (<10 calls) are unstable because there are few transitions to average.

### 5.3 Runner-up: k-nearest-neighbour distance

#### Intuition

Store all normal training traces as vectors. For a new trace, find the `k` closest normal traces. If the nearest normal trace is far away, the new trace is suspicious.

```text
score(x) = (1/k) · Σ_{i=1}^{k} d(x, x_i)
```

The selected configuration is `k = 1` with **cosine distance**, on representation A + MaxAbs + SVD 95%.

#### Cosine distance

For two vectors `x` and `z`:

```text
cosine_similarity = (x · z) / (||x|| · ||z||)
cosine_distance   = 1 − cosine_similarity
```

Cosine compares direction, not magnitude. That is useful for relative-frequency vectors: a long trace and a short trace with the same composition point in the same direction.

#### Why k = 1?

The grid searched `k ∈ {1, 5, 10}` and `metric ∈ {euclidean, cosine}`. `k=1` won on validation PR-AUC. Intuitively, the nearest normal trace is the best local evidence; averaging more neighbours can smooth away the very locality that makes the detector sensitive. This is data-specific; on a denser dataset, a larger `k` might be more stable.

#### Why SVD?

In 173-dimensional sparse frequency space, cosine distance is dominated by a few frequent calls. SVD compresses to 84 dimensions, removes noise, and makes neighbour distances more meaningful. The ablation shows the interaction: raw counts + SVD scored **0.176**, MaxAbs + SVD scored **0.567**.

#### Results

| Metric | Value |
|---|---:|
| Validation PR-AUC (5 seeds) | **0.558 ± 0.031** |
| Validation recall @ 1% FPR | 0.135 |
| Validation recall @ 5% FPR | 0.352 |
| Test PR-AUC (seed 0) | 0.717 |
| Test ROC-AUC (seed 0) | 0.862 |
| Test precision / recall (seed 0) | 0.755 / 0.354 |
| Test FPR (seed 0) | 5.76% |
| Inference | about **0.07 ms** per trace |
| Bundle size | about **1.4 MB** |
| Threshold | 0.04843 (validation q95) |

#### Strengths and weaknesses

**Strengths:**

- Very fast: about 20× faster than the Markov chain.
- Small bundle.
- Strong ranking (0.558 validation, 0.735 mean test PR-AUC).
- A genuinely different inductive bias from Markov, which makes it a useful second opinion.

**Weaknesses:**

- Stores all training data; inference scales with the training set.
- Cosine distance in high-dimensional sparse space is sensitive to representation and scaling.
- It is order-blind: it sees the bag of calls, not the sequence.
- Its errors differ from Markov's: it beats Markov on Hydra_SSH but loses badly on Adduser. That is why it is kept as a comparison, not as a replacement.

### 5.4 PCA reconstruction error

#### Intuition

PCA finds the main axes of variation in normal traces. A new trace is projected onto those axes and reconstructed. If the reconstruction error is large, the trace does not lie in the normal subspace.

#### Formula

Let `μ` be the training mean, `W_k` the first `k` principal axes (columns, orthonormal), and `x` a new trace. The reconstruction is

```text
x̂ = μ + W_k W_kᵀ (x − μ)
```

and the anomaly score is the squared reconstruction error:

```text
s_PCA(x) = ||x − x̂||²
         = Σ_{j=k+1}^{d} [ w_jᵀ (x − μ) ]²
```

The second form says it plainly: the score is the energy left in the directions that were discarded.

#### Selected configuration

The PCA candidate uses representation **B2** (top 1,000 bigrams), MaxAbs scaling, and a **99% variance target**. The grid searched 90%, 95%, and 99%; 99% won on validation PR-AUC.

Why 99%? Keeping more components preserves more of the normal subspace, so the reconstruction error focuses on genuinely unusual directions rather than on coarse approximation error. The cost is a larger model and less compression.

#### Results

| Metric | Value |
|---|---:|
| Validation PR-AUC | **0.521 ± 0.021** |
| Validation recall @ 1% FPR | 0.122 |
| Validation recall @ 5% FPR | **0.439** (best of the four finalists) |
| Inference | about **0.07 ms** per trace |
| Bundle size | about **7.7 MB** |

PCA has the best recall at a 5% false-alarm budget even though its overall ranking is weaker. It is good at the extreme tail, less good in the middle. That is why it advanced to the weighted selection as a specialist, not as a challenger for first place.

#### Weaknesses

- Captures correlation, not order. It sees bigram counts, so it has some local order, but not the sequence.
- A linear subspace is a rough approximation of a broad, multimodal normal cloud.
- The 99% target keeps many components, which increases size and inference cost.

### 5.5 Gaussian mixture model

#### Intuition

A Gaussian mixture models the normal density as a weighted sum of `M` Gaussian components:

```text
p(x) = Σ_{m=1}^{M} π_m · N(x | μ_m, Σ_m)
```

Each component is a multivariate Gaussian:

```text
N(x | μ, Σ) = (2π)^(−d/2) |Σ|^(−1/2)
               exp[ −½ (x − μ)ᵀ Σ⁻¹ (x − μ) ]
```

The weights satisfy `π_m ≥ 0` and `Σ π_m = 1`.

The anomaly score is the negative log-likelihood:

```text
s_GMM(x) = −ln p(x)
```

A trace that the normal mixture considers unlikely receives a large score.

#### Training

Parameters are fitted by **expectation–maximisation (EM)** on normal training traces:

- **E-step:** compute the responsibility of each component for each trace;
- **M-step:** update weights, means, and covariances;
- repeat until convergence or `max_iter=200`.

The implementation uses `sklearn.mixture.GaussianMixture` with `reg_covar=1e-5` to keep covariance matrices invertible.

#### Selected configuration and grid

The grid searched `M ∈ {2, 4, 8, 16}` and `covariance_type ∈ {diag, full}`. The selected model is:

```text
representation A + MaxAbs + SVD 95%
M = 8
covariance_type = full
```

#### Results

| Metric | Value |
|---|---:|
| Validation PR-AUC | **0.392 ± 0.053** |
| Validation recall @ 1% FPR | 0.124 |
| Validation recall @ 5% FPR | 0.302 |
| Inference | about **0.02 ms** per trace |
| Bundle size | about **1.4 MB** |

#### Why it lands there

A full covariance matrix in 84 dimensions has `84 × 85 / 2 = 3,570` parameters per component, times 8 components ≈ 28,560 covariance parameters, plus means and weights, estimated from about 2,000 traces. That is a lot of parameters for the sample size. The model is fast but overconfident in the tails, and the normal cloud is broad and multimodal. The density estimate is a rough approximation, and the ranking suffers.

GMM is a good illustration of a general lesson: **more parameters do not automatically mean a better detector**. The HMM shows the same lesson in a different model family.

### 5.6 One-Class SVM

#### Intuition

A one-class SVM finds a small region in a kernel feature space that contains most of the normal training data. Points outside the boundary are anomalies.

#### Primal objective

With slack variables `ξ_i`, the primal problem is

```text
min_{w, ρ, ξ}   ½ ||w||² − ρ + (1 / (ν n)) Σ_i ξ_i
subject to      wᵀ φ(x_i) ≥ ρ − ξ_i,   ξ_i ≥ 0
```

The parameter `ν ∈ (0, 1]` is an upper bound on the fraction of training points allowed outside the boundary (and a lower bound on the fraction of support vectors).

#### Dual

The solver actually optimises the dual:

```text
min_α   ½ Σ_i Σ_j α_i α_j K(x_i, x_j)
subject to  0 ≤ α_i ≤ 1 / (ν n),   Σ_i α_i = 1
```

The decision value is

```text
f(x) = Σ_i α_i K(x_i, x) − ρ
```

and the anomaly score is

```text
s_OCSVM(x) = −f(x)
```

#### RBF kernel

```text
K(x, x′) = exp(−γ ||x − x′||²)
```

`γ` controls the width of the boundary. A small `γ` gives a smooth, broad boundary; a large `γ` gives a tight, local boundary.

#### Selected configuration

```text
representation A + MaxAbs + SVD 95%
nu = 0.01
gamma = 0.001
kernel = rbf
```

#### Results

| Metric | Value |
|---|---:|
| Validation PR-AUC | **0.263 ± 0.058** |
| Validation recall @ 5% FPR | 0.045 |
| Inference | about **0.005 ms** per trace |

#### Why it lands there

The RBF boundary is hard to place in high-dimensional sparse space. The model is very sensitive to scaling: without scaling it scored **0.120**, with standardisation **0.330**. Even at its best, it is far behind the sequence model. The normal cloud is broad and multimodal; a single smooth boundary either encloses too much (low recall) or too little (many false alarms).

### 5.7 Local Outlier Factor

#### Intuition

LOF compares the local density around a point with the local densities around its neighbours. A point in a locally sparse region has a high LOF.

#### Definitions

For a point `p`:

- `d_k(p)` = distance to its `k`-th nearest training point;
- `N_k(p)` = its `k` nearest neighbours, excluding itself;
- reachability distance:

```text
reach-dist_k(p, q) = max{ d_k(q), d(p, q) }
```

- local reachability density:

```text
lrd_k(p) = 1 / [ (1/|N_k(p)|) Σ_{q ∈ N_k(p)} reach-dist_k(p, q) ]
```

- Local Outlier Factor:

```text
LOF_k(p) = [ (1/|N_k(p)|) Σ_{q ∈ N_k(p)} lrd_k(q) ] / lrd_k(p)
```

`LOF ≈ 1` means the point's density matches its neighbours; `LOF > 1` means it sits in a locally sparser region.

#### Implementation details

- `n_neighbors = 20`
- `metric = "euclidean"`
- `novelty=True` so the model can score new points after fitting
- representation B2 + MaxAbs + SVD 95%
- the score is `−score_samples`, which is a shifted LOF; the shift is constant, so the ranking is unchanged.

#### Results

| Metric | Value |
|---|---:|
| Validation PR-AUC | **0.322 ± 0.038** |
| Validation recall @ 5% FPR | 0.156 |
| Inference | about **0.045 ms** per trace |

#### Why it lands there

LOF is useful for local outliers in a relatively homogeneous density. Normal system-call behavior is not homogeneous: web serving, database work, administration, and background daemons occupy different regions. A point can be “locally sparse” simply because it belongs to a different normal workload. LOF also relies on distances, which are noisy in high-dimensional sparse space.

### 5.8 Isolation Forest

#### Intuition

An isolation tree partitions the data by random splits. A point that is isolated after only a few splits is unusual. The method is attractive because it is unsupervised, fast, and does not assume a density shape.

#### Formula

For tree `t`, let `h_t(x)` be the number of edges from the root to the leaf that isolates `x`. Over `T` trees:

```text
E[h(x)] = (1/T) Σ_{t=1}^{T} h_t(x)
```

The path length is normalised by the average depth of a random binary search tree:

```text
c(n) = 2H(n − 1) − 2(n − 1)/n
H(m) = Σ_{i=1}^{m} 1/i ≈ ln m + γ
```

where `n` is the subsample size and `γ ≈ 0.5772` is Euler's constant.

The isolation score is

```text
s_IF(x) = 2^(−E[h(x)] / c(n))
```

The score tends to 1 for isolated points, 0.5 for average path length, and 0 for dense regions.

#### Implementation details

- `n_estimators = 300`
- `max_samples = "auto"`
- `contamination="auto"` (irrelevant here; it affects only the internal decision offset, not `score_samples` ranking)
- representation B2 + MaxAbs, no reducer
- score = `−score_samples`, so higher is more anomalous.

#### Results

| Metric | Value |
|---|---:|
| Validation PR-AUC | **0.185 ± 0.012** |
| Validation recall @ 5% FPR | 0.073 |
| Inference | about **0.086 ms** per trace |

#### Why it fails here

Isolation Forest is excellent on tabular point anomalies. A system-call trace is not a point anomaly in a clean tabular space: normal traces are broad and multimodal, attacks overlap normal, and the signal lives in transitions. Random splits on 1,000 sparse bigram features do not isolate an attack any more easily than a rare normal workload. The result — barely above the random baseline of 0.176 — is a useful negative result, not an implementation bug.

### 5.9 Hidden Markov Model

#### Intuition

A hidden Markov model adds hidden “moods” or “regimes” to a Markov chain. Each hidden state has a transition distribution over hidden states and an emission distribution over observed calls. The model can, in principle, represent a system that switches between behaviours.

#### Training and scoring

- `CategoricalHMM` from `hmmlearn`
- `n_components ∈ {5, 10, 20}`; 20 selected
- `n_iter = 10`
- `emissionprob_prior = 1.1` (a Laplace-style prior to avoid zero emission probabilities)
- trained by EM (Baum–Welch) on normal token sequences
- score = **mean negative log-likelihood per symbol**:

```text
s_HMM(T) = − log P(T) / n
```

Normalising by length makes traces of different lengths comparable.

#### Results

| Metric | Value |
|---|---:|
| Validation PR-AUC | **0.326 at seed 0**; 0.337 ± 0.020 across seeds 0–4 |
| Validation ROC-AUC | 0.557 at seed 0 |
| Inference | about 3.4 ms per trace, slower than the explicit chain |

#### Why it is worse than the explicit Markov chain

The HMM has strictly more capacity than the order-5 Markov chain, yet it scores much worse. The reasons are instructive:

1. **Too many parameters for the data.** A 20-state categorical HMM has a 20×20 transition matrix and a 20×170 emission matrix, plus initial probabilities, estimated from about 2,000 traces. The data cannot support that capacity.
2. **EM finds local optima.** The likelihood surface is non-convex; different initialisations can produce different models. With `n_iter=10`, the fit may also stop before full convergence.
3. **Hidden states are not aligned with attack families.** The model learns latent regimes that may correspond to ordinary workload changes, not to malicious behaviour.
4. **The explicit chain is already a good fit.** System-call sequences are well described by a short-memory conditional model; adding hidden states buys complexity without adding the right inductive bias.

This is one of the report's main findings: **more parameters did not help**. It is a concrete argument for starting simple and measuring.

### 5.10 Trivial baselines

The framework includes deliberately trivial scorers:

- `random`: random scores, used to check that the pipeline gives ROC-AUC ≈ 0.5;
- `length`: score = trace length;
- `n_distinct`: score = number of distinct calls;
- `first_token`: score based on the first call.

They are not competitive. They exist to catch bugs: if a trivial scorer beats a real model, something is wrong with the evaluation. They also make the point that length and diversity alone are not enough; the classes overlap on both.

### 5.11 Why the sequence model wins

The leaderboard is the summary:

| Model | What it sees | Validation PR-AUC | Recall @ 1% FPR | Recall @ 5% FPR | Score time |
|---|---|---:|---:|---:|---:|
| **Markov chain** | five-call context → next call | **0.576** | **0.187** | 0.373 | 1.36 ms |
| kNN distance | SVD-compressed count vector | 0.558 | 0.135 | 0.352 | 0.07 ms |
| PCA reconstruction | bigram counts, reconstruction | 0.521 | 0.122 | **0.439** | 0.07 ms |
| Gaussian mixture | feature density (log-likelihood) | 0.392 | 0.124 | 0.302 | 0.02 ms |
| Hidden Markov Model | hidden regimes over sequences | 0.326 (seed 0) | — | — | 3.40 ms |
| LOF | local density | 0.322 | — | 0.156 | 0.045 ms |
| One-Class SVM | RBF boundary | 0.263 | — | 0.045 | 0.005 ms |
| Isolation Forest | random isolation | 0.185 | — | 0.073 | 0.086 ms |

The pattern:

- Models that respect sequence — Markov, and indirectly kNN on compressed counts — lead.
- Models that treat a trace as an unordered point cloud lose the signal that separates an intrusion from a busy server.
- Complexity is not the differentiator; the **representation and inductive bias** are.

The margin between Markov and kNN on PR-AUC is only 0.018, about one standard deviation. That is why we do not stop at the leaderboard: the weighted selection (Section 7) and the leave-one-type-out experiment (Section 6.7.4) ask which model is more robust, not just which has the best average.

---

## 6. Experimental protocol and training sessions

### 6.1 The experiment runner

Every experiment goes through one function, `run_experiment` in `src/scoring.py`. It performs the same steps in the same order:

1. **Load the frozen split** for the requested seed. No experiment creates its own split.
2. **Build the features** with `build_features`, fitting on the training split only. The cache tag encodes representation, scaler, reducer, dataset, and train fraction.
3. **Fit the model** on the training split. For sequence models, pass the raw token sequences; for vector models, pass the feature matrix.
4. **Score validation and test.** The test scores are computed but not used for tuning.
5. **Choose the threshold on validation only**, using the requested strategy.
6. **Compute metrics** on the requested evaluation split. The default is validation; test is reserved for the single final pass.
7. **Log one row** to `reports/results.csv` with the config, threshold strategy, metrics, timing, and a human-readable note.
8. **Compute per-type recall** for the validation attacks, so the leaderboard can be read family by family.

The runner returns a dictionary with the metrics, the chosen threshold, the per-type recall, the raw scores, and the logged row. The phase drivers use it; the app does not. The app loads the frozen bundles directly.

Why one runner? Because it makes comparisons fair. If every model went through a slightly different preprocessing or threshold path, the leaderboard would be measuring the code, not the model.

### 6.2 Hyperparameter grids

The one-class model grids (seed 0, both representations A and B2 where applicable):

| Model | Grid | Configurations per representation |
|---|---|---:|
| Isolation Forest | `n_estimators ∈ {100, 300}`, `max_samples ∈ {256, "auto"}` | 4 |
| One-Class SVM | `nu ∈ {0.01, 0.05, 0.1}`, `gamma ∈ {"scale", 1e-3, 1e-2}` | 9 |
| LOF | `n_neighbors ∈ {10, 20, 50}`, `metric ∈ {euclidean, cosine}` | 6 |
| kNN | `k ∈ {1, 5, 10}`, `metric ∈ {euclidean, cosine}` | 6 |
| PCA reconstruction | `var_target ∈ {0.90, 0.95, 0.99}` | 3 |
| GMM | `n_components ∈ {2, 4, 8, 16}`, `covariance_type ∈ {diag, full}` | 8 |

The sequence grids:

| Model | Grid | Configurations |
|---|---|---:|
| Markov | `k ∈ {1, 2, 3, 5}`, `α ∈ {0.01, 0.1, 1.0}`, `backoff ∈ {True, False}`, mean aggregation | 24 |
| HMM | `n_components ∈ {5, 10, 20}` | 3 |

The grid logs are:

- **P7 grid:** 84 rows (the one-class models).
- **P7 mini:** 6 rows (One-Class SVM gamma mini-search for B3/AB).
- **P8 grid:** 27 rows (Markov + HMM).

The best configuration per model is selected by **mean validation PR-AUC** across the logged rows for that model/representation cell. PR-AUC is threshold-free and appropriate for imbalance. The best configurations are persisted in `reports/phase7_best_configs.json` and `reports/phase8_best_configs.json`, so later phases reuse exactly the same configuration.

### 6.3 Seeds and what they actually vary

Every split is repeated with **seeds 0, 1, 2, 3, 4**. The seed controls the shuffle that creates the train/validation/test split. It does **not** control the model's random initialisation: stochastic models such as Isolation Forest, GMM, and HMM use a fixed `random_state=0` inside the model. The reported standard deviation is therefore predominantly **split uncertainty**, not initialisation uncertainty.

This is a subtle but important point to state honestly:

- Five seeds answer: “Would a different random split tell a different story?”
- They do not fully answer: “Would a different random initialisation of the GMM tell a different story?”
- The models that are deterministic (Markov, kNN, PCA with full SVD) have no initialisation variance at all; for them, the spread is purely the split.
- The stochastic models have some initialisation variance, but it is not separately measured. A stricter design would nest seeds within split seeds or repeat each fit with several model seeds.

We report mean and standard deviation across the five splits. A difference smaller than the spread is not treated as a finding.

### 6.4 Threshold strategies

A score is continuous; a detector needs a line. We implemented four strategies, all fitted on validation:

| Strategy | Definition | What it means |
|---|---|---|
| `val_q95` | 95th percentile of **normal validation** scores | Accept a 5% false-alarm budget by construction. |
| `val_q99` | 99th percentile of normal validation scores | A stricter budget: about one false alarm per hundred normals. |
| `val_best_f1` | Threshold that maximises F1 on validation | An explicit trade-off tuned to validation prevalence; not deployable without attack labels. |
| `train_q95` | 95th percentile of **training** normal scores | Used in the semi-supervised pseudo-labelling step; not the final operating point. |

The champion uses **`val_q95`**. The reason is principled: a false alarm is a review cost, and the threshold should be set by the budget, not by the score distribution or by test performance. q95 means “flag about 5% of normal validation traces”; the actual test FPR is close to 4.4%, slightly below budget because the test normals differ.

The threshold study (E6) compares the three operating points on the four finalists, five seeds each:

| Rule | Precision | Recall | FPR | F1 |
|---|---:|---:|---:|---:|
| q95 | 0.602 | 0.367 | 5.1% | 0.455 |
| q99 | 0.730 | 0.142 | 1.1% | 0.236 |
| Best F1 | 0.486 | 0.656 | 15.9% | 0.538 |

These are means over Markov, kNN, PCA, and GMM, seeds 0–4, on validation.

The trade-off is clear:

- q99 buys about **13 points of precision** and costs about **22 points of recall**.
- The F1-optimal point is aggressive: it catches many more attacks but flags about one normal trace in six.
- q95 is the middle: a 5% false-alarm budget with moderate recall.

For a triage queue, q95 is a defensible default. For a high-volume environment with a small analyst team, q99 may be better. For a security operation that can investigate many alerts, the F1-optimal point may be acceptable. The project chooses q95 and states why; it does not pretend the choice is universal.

### 6.5 Metrics

#### The four counts

At a fixed threshold `t`, with `score ≥ t` meaning “attack”:

```text
TP = # attacks with score ≥ t
FP = # normals with score ≥ t
FN = # attacks with score < t
TN = # normals with score < t
```

#### The metrics used

| Metric | Formula | Question it answers |
|---|---|---|
| Precision | `TP / (TP + FP)` | When it raises an alarm, how often is the alarm real? |
| Recall (TPR) | `TP / (TP + FN)` | Of all attacks, how many did it catch? |
| False-positive rate | `FP / (FP + TN)` | How often does ordinary behaviour trigger it? |
| F1 | `2PR / (P + R)` | One number balancing precision and recall. |
| ROC-AUC | `P(s⁺ > s⁻) + ½ P(s⁺ = s⁻)` | How well does it rank a random attack above a random normal? |
| PR-AUC (average precision) | `Σ_n (R_n − R_{n−1}) P_n` | How well does it rank attacks, with the correct prevalence baseline? |
| Recall @ β FPR | recall when the threshold is the `1−β` quantile of normal scores | Coverage at a fixed false-alarm budget. |
| Per-type recall | recall within one attack family | Which families are hard? |

#### Why accuracy is absent

The dataset is imbalanced. On validation, 1,041 of 1,264 traces are normal (82.4%). A model that always says “normal” is 82.4% accurate and catches zero attacks. On test, 1,041 of 1,564 traces are normal (66.6%); always-normal is 66.6% accurate and still catches zero attacks. Accuracy rewards the majority class and hides the failure that matters.

#### Why PR-AUC rather than ROC-AUC alone

ROC-AUC is threshold-free and useful, but it can look excellent when attacks are rare because the false-positive rate is divided by a large number of normals. PR-AUC concentrates on the attack class: its random baseline is the attack prevalence, not 0.5.

- On validation, prevalence is 17.6%, so a random PR-AUC is 0.176. The champion's 0.576 is a real signal.
- On test, prevalence is 33.4%, so a random PR-AUC is 0.334. The champion's 0.754 is a real signal.

PR-AUC is prevalence-dependent. That is why the test PR-AUC (0.754) is higher than validation (0.576): the test set is attack-heavy, not because the model suddenly improved. A suspiciously identical number across different prevalences would be a warning sign.

#### Why recall at a fixed FPR

An analyst team can afford a certain number of false alarms per day. “How many attacks do we catch if 1 in 20 normal traces may be flagged?” is a question a deployment can answer. “What is the best F1?” is not, because it depends on prevalence and on the cost ratio, which the model does not know.

`recall_at_fpr` computes the threshold as the `1 − target` quantile of normal scores and then measures recall on attacks. The actual FPR may differ slightly because of ties and finite samples.

#### Why per-type recall

Aggregate recall can hide a family that is never detected. The per-type view shows, for example, that Hydra_FTP is easier than Meterpreter. It also supports the leave-one-type-out experiment: if a model has never seen a family during threshold tuning, can it still catch it?

#### Why standard deviation and coefficient of variation

The five seeds produce five numbers. Reporting only the mean hides instability. We report:

- mean and standard deviation of PR-AUC;
- coefficient of variation `CV = std / mean` for the selection stability criterion (lower is better).

A model with a slightly lower mean but much lower variance may be preferable in deployment. The selection rubric rewards stability for this reason.

### 6.6 The experiment catalogue

The log contains **759 rows** (756 experiment rows plus 3 official-split sanity rows). Each row is one evaluation configuration, not necessarily one unique model fit: E6 logs three threshold rows per fit, and E7 logs four training fractions per fit.

| Tag | Experiment | Purpose | Models | Seeds | Rows |
|---|---|---|---|---:|---:|
| `P7 grid` | One-class grid | Find good hyperparameters per model/representation | IF, OCSVM, LOF, kNN, PCA, GMM | 0 | 84 |
| `P7 mini` | OCSVM gamma mini-search | Complete the representation ablation | OCSVM | 0 | 6 |
| `P8 grid` | Sequence grid | Find Markov/HMM hyperparameters | Markov, HMM | 0 | 27 |
| `E1 leaderboard` | Best config per model | Fair comparison of eight detectors | 6 one-class models | 0–4 | 30 |
| `P8 champion` | Best Markov/HMM config | Five-seed champion rows | Markov, HMM | 0–4 | 10 |
| `E2 rep-ablation` | Representation ablation | Does A/B2/B3/AB matter? | IF, OCSVM, GMM, PCA | 0–4 | 145 |
| `E3 scaling-reduction` | Scaler × reducer | Does preprocessing change the ranking? | IF, OCSVM, LOF, kNN, GMM | 0 | 30 |
| `E4 order-effect` | Markov order | How much context helps | Markov | 0–4 | 20 |
| `E5 aggregation-effect` | Trace aggregation | Mean vs max vs top-k vs frac_rare | Markov | 0–4 | 25 |
| `E6 thresholds` | Operating points | q95 vs q99 vs best F1 | Markov, kNN, PCA, GMM | 0–4 | 60 |
| `E7 train-size` | Learning curve | 10/25/50/100% of training data | Markov, kNN, PCA | 0–4 | 60 |
| `E8 LOTO` | Leave-one-type-out | Unseen-family robustness | Markov, kNN, PCA, GMM | 0–2 | 90 |
| `E9 generalization` | HDFS transfer | Does the pipeline travel? | Markov, kNN, PCA | 0–2 | 27 |
| `E9 test` | HDFS final test rows | Test-side transfer numbers | Markov, kNN, PCA | 0–2 | 18 |
| `E10 semi-supervised` | Few labels | Self-training vs label spreading vs one-class | 5 method families | 0–2 | 99 |
| `P12 final test` | Final test | The one sanctioned test pass | Markov, kNN | 0–4 | 10 |
| `sanity` | Framework checks | Random, length, n_distinct, first_token | trivial | 0 | 10 |
| `strict` | Duplicate sensitivity | Remove test copies of train traces | Markov | 0–4 | 5 |
| `official sanity` | Dataset's own split | Sanity check against the published protocol | Markov, kNN | -1 | 3 |

The exact row counts are in `reports/results.csv`; the table above groups the main experiments.

**Official-split sanity check.** The dataset's own protocol (train on `Training_Data_Master`, test on `Validation_Data_Master` + attacks) has no validation set, so the threshold is taken from train-normal scores. On 780 deduplicated training traces and 5,118 test traces (14.6% attacks), the champion reaches ROC-AUC **0.834** and PR-AUC **0.447** (about 3× the 0.146 prevalence baseline). The ranking is stable; calibration is not. A threshold set on in-sample training scores flags **31%** of test normals, and even a threshold calibrated on a held-out 20% of `Training_Data_Master` flags **15.6%** — because `Validation_Data_Master` is a different collection session. This is the same "calibration is local" lesson as the HDFS check, now on the dataset's own split. The runner-up kNN ranks lower (ROC-AUC 0.664, PR-AUC 0.248). The script is `reports/official_sanity.py`; the three rows are logged with seed `-1` and tag `official split sanity`.

### 6.7 Results

#### 6.7.1 The leaderboard (E1 / P8 champion)

Validation, mean over seeds 0–4:

| Model | PR-AUC | Recall @ 1% FPR | Recall @ 5% FPR | Inference |
|---|---:|---:|---:|---:|
| Markov | **0.576 ± 0.021** | **0.187** | 0.373 | 1.36 ms |
| kNN | 0.558 ± 0.031 | 0.135 | 0.352 | 0.07 ms |
| PCA reconstruction | 0.521 ± 0.021 | 0.122 | **0.439** | 0.07 ms |
| GMM | 0.392 ± 0.053 | 0.124 | 0.302 | 0.02 ms |
| HMM | 0.326 (seed 0) | — | — | 3.40 ms |
| LOF | 0.322 ± 0.038 | — | 0.156 | 0.045 ms |
| One-Class SVM | 0.263 ± 0.058 | — | 0.045 | 0.005 ms |
| Isolation Forest | 0.185 ± 0.012 | — | 0.073 | 0.086 ms |

The HMM row is reported at seed 0 because that is the row the report uses; its five-seed mean is 0.337 ± 0.020. The conclusion is unchanged: it is far below the four finalists.

What this establishes:

- The top three are close; the bottom four are not competitive on this data.
- The gap between Markov and kNN is about one standard deviation. On PR-AUC alone, this is a close race, not a coronation.
- PCA has the best recall at a 5% false-alarm budget even though its overall ranking is weaker. It is a tail specialist.
- HMM, LOF, OCSVM, and Isolation Forest are clearly below the finalists. Their failure is informative: order-blind or high-capacity models do not fit this data.

#### 6.7.2 Representation and scaling (E2/E3)

The best representation per model, from the seed-0 P7 grid used to choose the per-representation configuration:

| Model | Best representation | Validation PR-AUC (seed 0) |
|---|---|---:|
| One-Class SVM | A | 0.255 |
| GMM | A | 0.461 |
| PCA reconstruction | B2 | 0.508 |
| Isolation Forest | B2 | 0.177 |

The best representation is model-dependent. A is compact and global; B2 keeps local pairs. Neither is universally better. On the five-seed E2 means the pattern is mostly stable: Isolation Forest A 0.164 vs B2 0.185; PCA A 0.370 vs B2 0.521; One-Class SVM A and B2 both 0.263; GMM A 0.392 vs B2 0.397, a tie within noise.

The scaling/reduction ablation (representative values, seed 0, representation A):

| Model | Weak configuration | PR-AUC | Strong configuration | PR-AUC |
|---|---|---:|---|---:|
| kNN | raw counts + SVD | 0.176 | MaxAbs + SVD | **0.567** |
| One-Class SVM | no scaling | 0.120 | standardisation | **0.330** |
| Isolation Forest | no scaling | 0.153 | standardisation + SVD | **0.322** |
| LOF | no scaling | 0.270 | MaxAbs | **0.320** |
| GMM | raw counts + SVD | 0.188 | MaxAbs + SVD | **0.461** |

This is the strongest evidence that preprocessing is not a detail. The same algorithm can move from useless to competitive depending on the geometry it sees.

#### 6.7.3 Markov order and aggregation (E4/E5)

Order:

| k | PR-AUC | Recall @ 5% FPR |
|---:|---:|---:|
| 1 | 0.474 | 0.349 |
| 2 | 0.540 | 0.380 |
| 3 | 0.567 | 0.359 |
| 5 | **0.576** | **0.373** |

Aggregation:

| Aggregation | PR-AUC | Recall @ 5% FPR |
|---|---:|---:|
| mean | **0.576** | **0.373** |
| frac_rare | 0.513 | 0.369 |
| top10_mean | 0.445 | 0.265 |
| top5_mean | 0.438 | 0.275 |
| max | 0.382 | 0.180 |

The interpretation: order helps ranking, but the gain from 3 to 5 is small. Mean aggregation is clearly better than max because it asks for sustained weirdness. These two experiments justify the champion's two most important hyperparameters.

#### 6.7.4 Leave-one-attack-type-out (E8)

This is the most important robustness test. The random split keeps all six attack families in validation, so the threshold is calibrated with knowledge of every family. Real deployment does not offer that courtesy: a new tool or exploit appears after the alarm line was set.

The protocol:

1. Hold out one attack family entirely from threshold tuning.
2. Tune the threshold on the remaining validation families (best F1, because the held-out family has no validation attacks).
3. Measure recall on the held-out family's test traces.
4. Repeat for each of the six families and seeds 0–2.

Results, mean held-out test recall:

| Model | Held-out recall |
|---|---:|
| **Markov** | **0.849 ± 0.106** |
| kNN | 0.708 ± 0.192 |
| PCA | 0.472 ± 0.193 |
| GMM | 0.317 ± 0.116 |

Markov never drops below about 0.72 on any family. kNN, PCA, and GMM have bright families and deep failures. Per-family examples from the report:

- Adduser: Markov 82%, kNN 53%, PCA 23%.
- Web_Shell: Markov 85%, kNN 44%.

Why does Markov transfer? It is not because it has seen these attacks — it has seen no attacks at all. It is because “what usually comes next” transfers to a family it has never met. The model learns the grammar of normal behaviour, and a new attack violates that grammar in ways the model can still recognise.

A nuance: E8 uses a **best-F1 threshold** on the remaining families, not q95. The recall numbers are therefore not directly comparable to the q95 test recall in Section 8. They measure ranking transfer under a different operating point. This is stated so the numbers are not misread.

#### 6.7.5 HDFS transfer (E9)

The same pipeline, with no retuning, on a corpus with a different alphabet (log-template ids instead of syscalls):

| Model | ADFA PR-AUC | HDFS standard PR-AUC | HDFS leak-free PR-AUC | ADFA recall @ 5% FPR | HDFS standard | HDFS leak-free |
|---|---:|---:|---:|---:|---:|---:|
| Markov | 0.576 | 0.944 | 0.967 | 0.383 | **0.831** | **0.567** |
| kNN | 0.562 | 0.998 | 0.993 | 0.363 | 0.995 | 0.992 |
| PCA | 0.507 | 0.998 | 0.991 | 0.430 | 0.999 | 0.898 |

The ADFA column is recomputed on the same seeds 0–2 as the HDFS columns, so it differs by a few thousandths from the five-seed leaderboard.

The first thing to notice: PR-AUC stays above 0.94 everywhere. The pipeline travels; the alphabet change is invisible to it because it only sees integer sequences.

The second thing: the operating point does not always travel.

- **Markov** loses a third of its coverage at a 5% false-alarm budget: 0.831 → 0.567. At a 1% budget it loses three quarters: 0.725 → 0.177. The duplicate-heavy ranking was flattered by memorised normals sitting at the bottom of the score distribution.
- **kNN** keeps an excellent ranking but its alarm line is badly calibrated: it flags **26.7%** of HDFS test normals in the standard split and **13.4%** in the leak-free split, with one seed reaching **56.8%**. A q95 threshold estimated on one sample of HDFS normals does not transfer to another.
- **PCA** degrades least at the operating point (0.999 → 0.898), because an exact copy reinforces bigram counts that were already there.

The lesson is fundamental: **a ranking and a calibrated alarm are different objects**. PR-AUC measures the ranking; FPR measures the calibration. A model can rank well and still alarm too often in a new environment.

#### 6.7.6 Thresholds and learning curves (E6/E7)

The threshold table is in Section 6.4. The learning curve:

| Training fraction | Markov PR-AUC | kNN PR-AUC | PCA PR-AUC |
|---:|---:|---:|---:|
| 10% | 0.479 | 0.327 | 0.338 |
| 25% | 0.517 | 0.400 | 0.380 |
| 50% | 0.538 | 0.482 | 0.459 |
| 100% | **0.576** | **0.558** | **0.521** |

Recall at 5% FPR follows the same pattern: Markov 0.254 → 0.373; kNN 0.170 → 0.352; PCA 0.182 → 0.439.

What this establishes:

- More normal data helps every model. There is no plateau at 50%; the full training set is justified.
- Markov is the least data-hungry: it is already at 0.479 with 10% of the data, because transition counts are efficient to estimate.
- kNN and PCA gain more from additional data, which is consistent with their need for a denser sample of the normal manifold.

The subsample is **nested**: one shuffle per seed, then prefixes 10% ⊂ 25% ⊂ 50% ⊂ 100%. This makes the curve monotone in data by construction, not by sampling luck.

#### 6.7.7 Semi-supervised results

E10 is covered in Section 10. The short version: with 1% labelled attacks, the supervised forest is worse than the label-free Markov; with 5–10%, the forest overtakes it; self-training and label spreading do not beat the label-free baseline at this scale.

### 6.8 What each experiment establishes

| Experiment | Question | Answer |
|---|---|---|
| E1 | Which model ranks best on validation? | Markov, narrowly. |
| E2 | Does representation matter? | Yes, and the best representation is model-dependent. |
| E3 | Does scaling/reduction matter? | Yes, dramatically. |
| E4 | How much context helps | More context helps ranking; 5 is a reasonable choice. |
| E5 | How to aggregate surprises | Mean beats max and top-k. |
| E6 | How to set the alarm | q95 is a defensible false-alarm budget; q99 is stricter; best-F1 is aggressive. |
| E7 | How much data is needed | More helps; Markov is least data-hungry. |
| E8 | Does it work on an unseen family? | Markov transfers best; kNN/PCA/GMM degrade. |
| E9 | Does it transfer to another corpus? | The pipeline travels; the threshold may not. |
| E10 | Do a few labels help? | Only after about 5%; semi-supervised methods did not pay off here. |
| P12 | What is the final test result? | PR-AUC 0.754, ROC-AUC 0.867, precision 0.810, recall 0.371, FPR 4.4%. |

---

## 7. Model selection

### 7.1 Criteria and weights

The best average PR-AUC is not automatically the best detector. Selection is where a project is easiest to cheat by accident, so the criteria and weights were written down before the final scores were known.

| Criterion | Weight | What it rewards | How it is measured |
|---|---:|---|---|
| Ranking quality | 30% | Separating attacks from normal across every threshold | Validation PR-AUC, mean over five seeds |
| Low-false-alarm recall | 25% | Coverage when analysts can afford few false alarms | Mean of recall at 1% and 5% FPR |
| Stability | 15% | Not depending on a lucky split | Coefficient of variation of PR-AUC across seeds (lower is better) |
| Unseen-attack recall | 15% | Working against a family absent from threshold tuning | Mean held-out-type recall, six types × three seeds |
| Latency and size | 10% | Fitting a real monitoring loop | 50% inference time, 50% on-disk bundle size |
| Simplicity | 5% | A model a human can inspect and defend | Documented rubric: Markov 1.00, PCA 0.75, GMM 0.55, kNN 0.50 |

The weights are a judgment, not a law. They were frozen before the final selection. The test set was not touched.

### 7.2 Normalisation

Each criterion is min-max normalised across the four candidates:

```text
s' = (s − min) / (max − min)
```

For criteria where smaller is better (CV, latency, size), the normalised score is inverted:

```text
s' = 1 − (s − min) / (max − min)
```

The weighted total is

```text
total = 0.30 · s_ranking
      + 0.25 · s_low_FPR
      + 0.15 · s_stability
      + 0.15 · s_unseen
      + 0.10 · s_latency_size
      + 0.05 · s_simplicity
```

The total is a ranking device, not a physical quantity. It says “under these priorities, this model is ahead”, not “this model is 0.904 good”.

### 7.3 Selection table

| Candidate | PR-AUC | R@1–5% FPR | CV ↓ | Unseen | ms/trace | Bundle | Simple | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Markov** | 0.576 | 0.280 | 0.037 | 0.849 | 1.36 | 7.1 MB | 1.00 | **0.904** |
| kNN | 0.558 | 0.244 | 0.056 | 0.708 | 0.07 | 1.4 MB | 0.50 | 0.739 |
| PCA | 0.521 | **0.281** | 0.039 | 0.472 | 0.07 | 7.7 MB | 0.75 | 0.734 |
| GMM | 0.392 | 0.213 | 0.135 | 0.317 | 0.02 | 1.4 MB | 0.55 | 0.127 |

Markov wins four criteria outright — ranking, stability, unseen attacks, and simplicity — and is a hair behind PCA on raw low-false-alarm recall (0.280 vs 0.281). kNN wins latency and size comfortably, but loses 0.14 on unseen attacks and 0.15 on stability. The total separates Markov and kNN by 0.165, far more than the 0.018 gap on PR-AUC alone.

That is the point of a multi-criterion decision: it shows **why** the leader is the leader, not just that it is.

### 7.4 Sensitivity: what would change the answer

Weights are not sacred. Three alternative weightings were tested after the fact, without touching test:

| Scenario | Winner | Margin |
|---|---|---:|
| Frozen weights | Markov | +0.165 |
| No unseen-attack criterion | Markov | +0.064 |
| PR-AUC only | Markov | +0.099 |
| Speed and size weighted 35% | **kNN** | +0.124 |

The speed scenario uses 20% ranking, 20% recall, 10% stability, 10% unseen, 35% latency/size, and 5% simplicity.

The interpretation:

- Under the project's stated priority — detection quality, including unseen families — Markov wins.
- If throughput dominates (a high-volume endpoint sensor), kNN is a legitimate choice: it is about 20× faster and 5× smaller.
- The exercise is reported because a selection table that cannot change its mind is not a table; it is decoration.

### 7.5 The frozen configuration

The champion and runner-up were written to disk before the final test:

```text
Champion — Markov:
  representation C (raw sequence)
  MaxAbs scaling (inert)
  k = 5
  α = 0.01
  backoff = True
  aggregation = "mean"
  threshold = 2.9797703044174435 (validation q95)

Runner-up — kNN:
  representation A (relative frequencies + extras)
  MaxAbs scaling
  SVD 95%
  k = 1
  cosine distance
  threshold = 0.04842771671693702 (validation q95)
```

Both bundles contain the fitted model, the feature pipeline (for kNN), the threshold, the threshold strategy, and the explanation statistics. `models/final_config.json` records the weights, the selection table, the thresholds, and the test metrics.

---

## 8. Final test and error analysis

### 8.1 Test discipline

The test set was opened once, after the champion and threshold were frozen. No test number chose a representation, a hyperparameter, a threshold, or the winner. This is the most important experimental-honesty rule in the project.

The test split has 1,041 normal and 523 attack traces. Its attack prevalence is **33.4%**, by construction (the 30/70 attack split). That is not a realistic base rate; it is a deliberate choice to keep enough per-family test attacks. Precision and PR-AUC must be read against that baseline.

### 8.2 Headline result

| Metric | Value |
|---|---:|
| Test PR-AUC | **0.754 ± 0.023** |
| Test ROC-AUC | **0.867 ± 0.008** |
| Precision at threshold 2.98 | **0.810** |
| Recall at threshold 2.98 | **0.371 ± 0.026** |
| F1 | 0.509 |
| False-positive rate | **4.4%** |

The test PR-AUC is higher than validation (0.576) mainly because the test split is attack-heavy: 33.4% attacks against 17.6% in validation, and PR-AUC rises with prevalence. A suspiciously identical number would have been a warning sign, not a triumph.

### 8.3 Per-seed table

| Seed | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.761 | 0.870 | 0.807 | 0.392 | 0.528 | 4.7% |
| 1 | 0.785 | 0.877 | 0.819 | 0.405 | 0.542 | 4.5% |
| 2 | 0.762 | 0.872 | 0.822 | 0.354 | 0.495 | 3.8% |
| 3 | 0.728 | 0.856 | 0.806 | 0.358 | 0.495 | 4.3% |
| 4 | 0.736 | 0.862 | 0.795 | 0.348 | 0.484 | 4.5% |
| **Mean** | **0.754** | **0.867** | **0.810** | **0.371** | **0.509** | **4.4%** |

Five different test splits of the same frozen detector. PR-AUC ranges 0.728–0.785, recall 0.348–0.405, FPR 3.8–4.7%. No seed produces a qualitatively different story. That is the point of repeating the split.

### 8.4 Confusion matrix at seed 0

Validation, champion at q95:

| | Predicted normal | Predicted attack |
|---|---:|---:|
| Actually normal | 988 TN | 53 FP |
| Actually attack | 141 FN | 82 TP |

Test, champion at 2.98:

| | Predicted normal | Predicted attack |
|---|---:|---:|
| Actually normal | 992 TN | 49 FP |
| Actually attack | 318 FN | 205 TP |

At seed 0 the detector flags 254 traces: 205 attacks and 49 normals. It misses 318 attacks. For every attack caught, about one and a half are missed. That ratio is a consequence of the operating point, not a surprise. The same ranking at the F1-optimal threshold catches roughly twice as many attacks, at several times the false-alarm rate.

### 8.5 Per-family recall

| Attack family | Test traces | Recall @ 2.98 | Missed at seed 0 | What makes it hard or easy |
|---|---:|---:|---:|---|
| Hydra_FTP | 113 | **0.50** | 53 | Long, repetitive network brute force |
| Hydra_SSH | 123 | 0.42 | 67 | Same, with more normal-looking preamble |
| Web_Shell | 83 | 0.37 | 52 | Common calls in an uncommon order |
| Adduser | 64 | 0.32 | 46 | Short; overlaps with legitimate administration |
| Java_Meterpreter | 87 | 0.25 | 63 | Interactive, low volume, long quiet stretches |
| Meterpreter | 53 | 0.23 | 37 | Few transitions; much ordinary process work |
| **All attacks** | **523** | **0.37** | **318** | — |

Recall is the mean over five seeds at the fixed threshold; missed counts are from seed 0. The ranking of families is stable across seeds, although the absolute values move by a few points.

Why the Hydra families are easier: they are long and repetitive. Their unusual transitions are numerous and repeated, so the average has time to rise. Meterpreter and Java_Meterpreter are interactive and low-volume; much of their trace looks like ordinary process work, and the few strange transitions are diluted. The two Meterpreter families are 27% of test attacks but 31% of the misses; the two Hydra families are 45% of attacks and 38% of the misses.

### 8.6 Error anatomy: misses are long, false alarms are short

Length is the strongest single correlate of a miss:

- **Missed attacks:** median length **352** syscalls (IQR 169–720).
- **Detected attacks:** median length **166** (IQR 119–372).
- **False positives:** median length **212**, against **343** for true negatives.

Why? The score is a mean. A 2,700-call attack that spends 2,500 calls behaving normally can dilute its few strange transitions below the threshold. The longest miss in the test set is a **2,712-call Hydra_SSH session with score 1.23** — well below 2.98. Its explanation shows almost nothing: the highest segment is a single `clock_gettime` at 4.54, with no sustained run.

False positives are the mirror image: short, unusual pieces of legitimate work — an installer, a one-off administration script — that pack many rare transitions into a few hundred calls. Length normalisation is not a fix: dividing by length is already what the mean does. The real issue is that an intrusion occupying a small fraction of a long trace is genuinely a small signal. A sliding-window score would address it, at the price of more alarms per trace.

### 8.7 The prevalence cliff

Precision is not a property of the model alone; it depends on how common attacks are. Fix the measured true-positive rate (37.1%) and false-positive rate (4.4%) and vary only the prevalence:

| Attack prevalence | Attacks per 10,000 | True alerts | False alerts | Precision | Typical setting |
|---:|---:|---:|---:|---:|---|
| 1% | 100 | 37 | 434 | **7.9%** | A quiet corporate fleet |
| 5% | 500 | 186 | 416 | 30.9% | A busy server with routine probes |
| 12.5% | 1,254 | 466 | 383 | 54.9% | The ADFA-LD dataset |
| 33.4% | 3,344 | 1,242 | 292 | 81.0% | The test split used here |

The formula is Bayes:

```text
precision = (π · TPR) / (π · TPR + (1 − π) · FPR)
```

where `π` is prevalence, `TPR` is recall, and `FPR` is the false-positive rate.

At 1% prevalence, 37 true alerts arrive with 434 false ones. That is not a bug in the model; it is arithmetic. It is why the project insists on triage, not autonomous blocking.

### 8.8 Strict duplicate sensitivity

The standard protocol keeps test normals that are exact copies of training traces. The strict variant removes them:

| Protocol | Test normals | Threshold | Recall @ q95 | Recall @ 5% FPR | Recall @ 1% FPR | FPR @ q95 |
|---|---:|---:|---:|---:|---:|---:|
| Standard split (reported) | 1,041 | 2.98 | **0.371** | 0.392 | 0.163 | 4.4% |
| Strict split (no test copy of a train trace) | 578 | 3.49 | **0.267** | 0.292 | 0.118 | 4.1% |

Means over seeds 0–4; attacks fixed at 523. PR-AUC is not shown because prevalence changes: 0.754 at 33.4% attacks versus 0.763 at 47.5%, which is relatively weaker, not stronger. Recall at a fixed false-positive rate is prevalence-independent and is the honest comparison.

The model does not collapse: the ranking survives, the false-positive rate stays near budget. What moves is the operating point. A threshold calibrated on a validation set full of familiar normals is too permissive — 2.98 instead of 3.49. At the corrected line, recall falls from 37.1% to 26.7%; at a fixed 5% budget it falls from 39.2% to 29.2%.

The conservative reading of the headline is therefore **one detection in four**, not one in three. The standard row is reported because it is the protocol the whole project used and the one comparable with published ADFA-LD work; the strict row is the lower bound.

### 8.9 How to read the result

All three statements are true at once:

1. **0.754** is the ranking quality on an attack-heavy test set.
2. **0.371 recall at 4.4% FPR** is the operating point.
3. **7.9% precision at 1% prevalence** is what a quiet network would experience.

Quoting only one of them would mislead. The practical conclusion is **triage, not autonomous blocking**. A stricter q99 operating point would raise precision at 1% prevalence to about 12%, while catching only 14 attacks per 10,000 instead of 37.

---

## 9. Explainability

### 9.1 Why Markov is exactly explainable

The champion's score is the mean of per-position surprisals:

```text
score = (1/n) Σ z_t
z_t = −ln P(s_t | previous five)
```

There is no approximation. The explanation is the terms that produced the score. For any trace, the app can show:

- the score and the threshold;
- the verdict;
- the per-transition surprisal curve;
- the segments above the training q95;
- the top individual transitions;
- the syscall names.

This is a property of the model choice, not a post-hoc trick. A neural model would need saliency, surrogate models, or sampling; the Markov chain gives exact attribution for free.

### 9.2 From score to segments

The explanation layer in `src/explain.py` does three things:

**Step 1 — score every position.** For each call, compute `−ln P(call | previous five)`. A normal routine contributes a small number; an unexpected transition contributes a large one. No windows, no sampling — every position is scored.

**Step 2 — mark and merge.** Flag positions where the surprisal is at or above the **training transition q95** (2.46). Merge flagged positions separated by at most two quiet steps, so a single ordinary call does not split one suspicious run into three.

**Step 3 — rank and name.** Rank segments by mean surprisal (then length), keep the top three, and translate every syscall id to its i386 name. Return the same structure for the CLI, the API, and the app.

Two thresholds are used deliberately:

- **Transition q95 = 2.46** answers: “Is this position unusual compared with normal training transitions?” It is a local claim.
- **Trace threshold = 2.98** answers: “Is the average surprise over the whole trace above the alarm line?” It is a trace-level claim.

A trace can contain a genuinely rare transition and still be normal overall. That is exactly what the false-positive example demonstrates.

Why rank segments by mean rather than peak? One 15-surprisal transition can come from a single rare file or a one-off timer. A 21-step run with a mean of 5.6 is sustained evidence that a human can inspect. Ranking by mean favours the kind of evidence an analyst can verify, not the single loudest spike.

### 9.3 A real example

The report's Adduser example:

```text
Score 4.14 vs threshold 2.98 — ATTACK
Adduser, 766 calls, test seed 0

1 · positions 507–508 · mean 7.75
    sigreturn → clock_gettime

2 · positions 111–131 · mean 5.59
    writev → read → _newselect → setitimer

3 · positions 136–144 · mean 5.55
    read → clock_gettime → _newselect → read
```

The first segment is only two calls long but very rare. The second is a 21-step run that mixes a network write with timer manipulation; the third overlaps the same routine a few calls later. An analyst does not have to trust the score: they can open the trace at position 111 and read the calls for themselves.

The five most surprising individual transitions are shown alongside the segments: `read → setitimer` at 15.22, `_newselect → writev` at 12.66, and `clock_gettime → _newselect` at 12.29 and 12.09. They are the atoms from which the segments are built.

### 9.4 What an explanation is — and is not

**It is a localisation device.** It answers “where in this trace is the model surprised?” with positions and syscall names. That is enough to prioritise a review, compare two models on the same trace, or debug a false alarm. In the app, the same structure drives the chart and the segment list.

**It is not a causal claim.** The model sees numbers and order, not arguments, file paths, users, or network addresses. A benign `open` of a sensitive file and a malicious one produce the same token; only the surrounding sequence differs. The explanation says “this transition is rare in normal training data”, not “this process is malicious”.

**It inherits the model's mistakes.** When the score is wrong, the explanation can be confidently wrong. The false positive in the report (score 3.22) is flagged by a 39-step run around `munmap → ioctl` (11.27) and `open → close` (11.00) — an installer really does unusual things. The false negative (2,712 calls, score 1.23) produces almost nothing to show: its highest segment is a single `clock_gettime` at 4.54, with no sustained run.

**It is deliberately simple.** No saliency approximation, no surrogate model, no sampling. For a Markov chain the attribution is exact. That simplicity is a feature, not a limitation.

The explanation contract:

> For any trace, TraceGuard returns the score, the threshold, the verdict, the three most suspicious segments with names and positions, and the five most surprising transitions. It does not claim intent, and it does not hide the threshold. The analyst gets a place to look — and enough context to disagree with the machine.

---

## 10. Semi-supervised and self-supervised experiments

### 10.1 Why this experiment exists

The champion is label-free. But the assignment allows semi-supervised learning, and a natural question is: if we reveal a few attack labels, can we do better? The experiment answers that question honestly, including the possibility that the answer is no.

### 10.2 Setup

- **Labelled set:** a fraction of validation attacks plus the **same number** of validation normals. Fractions: 1%, 5%, 10% of the 223 validation attacks, i.e. about **2, 11, 22** attacks.
- **Unlabelled set:** all training normals plus the remaining validation traces.
- **Evaluation:** the remaining validation traces (the labelled ones are excluded).
- **Test:** never touched.
- **Feature space:** B2 + MaxAbs + SVD 95%, shared by all methods for a fair comparison.
- **Seeds:** 0–2.

The label-free reference is the champion Markov chain, trained on training normals only. The supervised reference is a random forest on the few labels. The semi-supervised methods are self-training and label spreading. The upper bound is a random forest trained on training normals + **all** validation labels and evaluated in-sample — a deliberately leaky ceiling, shown only to mark the top of the graph.

### 10.3 Self-training

Self-training uses the model's own confident predictions as pseudo-labels:

1. Start from the champion Markov's pseudo-labels on the unlabelled pool, using the **training q95** threshold.
2. Fit a classifier (random forest or logistic regression) on the labelled rows plus the pseudo-labelled rows. In round 0 every unlabelled row is used; in later rounds only the confident rows survive.
3. Predict probabilities on the unlabelled pool.
4. Keep rows with probability ≥ τ for class 1 or ≤ 1−τ for class 0; discard the uncertain middle.
5. Refit for **3 rounds**.
6. Use the final class-1 probability as the score.

The confidence thresholds are `τ ∈ {0.80, 0.90, 0.95}`. The base classifiers are:

- random forest: 200 trees, `class_weight="balanced"`, fixed random state;
- logistic regression: `max_iter=2000`, `class_weight="balanced"`.

This is the standard self-training loop. The important detail is that the pseudo-labels come from the **champion**, not from a separate model, so the method is a form of distillation/refinement of the Markov signal.

### 10.4 Label spreading

Label spreading builds a similarity graph over labelled and unlabelled traces and propagates labels along the graph.

For an RBF graph:

```text
W_ij = exp(−γ ||x_i − x_j||²)
```

The implementation also tests a k-nearest-neighbour graph. `D = diag(Σ_j W_ij)` is the degree matrix and

```text
S = D^(−1/2) W D^(−1/2)
```

is the normalised affinity.

Let `Y` hold one-hot labels on labelled rows and zeros on unlabelled rows. The iteration is

```text
F^(t+1) = α S F^(t) + (1 − α) Y
```

and its closed-form limit is

```text
F* = (I − α S)^(−1) Y
```

`α ∈ (0, 1)` controls how far labels spread. `F*_ik` is the score of class `k` for trace `i`; the class-1 column is used as the anomaly score.

The implementation uses scikit-learn's `LabelSpreading` with default RBF or kNN kernels. It is transductive: the evaluation rows are in the graph, which is allowed here because they are unlabelled during fitting. No hyperparameter tuning was done, to keep the comparison fair.

### 10.5 Results

PR-AUC on the remaining validation traces, mean over seeds 0–2:

| Method | 1% labels (~2 attacks) | 5% labels (~11 attacks) | 10% labels (~22 attacks) |
|---|---:|---:|---:|
| One-class reference (Markov, no labels) | **0.575** | 0.565 | 0.561 |
| Random forest on few labels | 0.346 | **0.634** | **0.713** |
| Self-training | 0.522 | 0.539 | 0.552 |
| Label spreading | 0.217 | 0.482 | 0.520 |
| Random forest upper bound (leaky, in-sample) | 1.000 | 1.000 | 1.000 |

### 10.6 Lessons

1. **At 1% labels, the label-free model wins.** Two attacks are not enough to generalise; the forest scores 0.346 against 0.575 for the one-class model.
2. **The crossing is between 1% and 5%.** At 5%, the forest reaches 0.634 and overtakes the label-free 0.565. At 10%, it reaches 0.713. About ten labelled attacks beat the unsupervised model; two do not.
3. **Self-training stays flat.** 0.522 → 0.552, never beating the label-free baseline. The pseudo-labels inherit the champion's mistakes, and the confidence filter does not create new information.
4. **Label spreading climbs but remains below the baseline.** 0.217 → 0.520. At this scale, the graph is too sparse and the labels too few.
5. **The upper bound is a leak, not a result.** The in-sample forest scores 1.000 because it is evaluated on its own labels. It marks the ceiling, not a deployable model.

This is a **negative result for two specific methods at one scale**, not a verdict on semi-supervised learning. More unlabelled data, a different base classifier, or a better graph could change the ordering. What the experiment establishes is the shape of the decision:

- below about 5% labels, the label-free model is the rational choice;
- above it, supervised learning wins;
- the semi-supervised middle ground did not pay for its complexity here.

That is exactly the kind of result a good project should report. It is easy to show a semi-supervised method “works” by comparing it to a weak baseline; it is more honest to compare it to a strong label-free model and report that it loses.

---

## 11. Deployment and the app

### 11.1 Architecture

The app is a thin UI over a frozen model. There is no training at runtime and no second implementation of the detector.

```text
app/streamlit_app.py   UI: four tabs, sidebar, charts, downloads
        │
        ▼
app/core.py            parsing, validation, scoring, batch, consistency, latency
        │
        ├── src/explain.py        per-transition explanation
        └── models/*.joblib       frozen champion + runner-up bundles
                │
                └── models/final_config.json   thresholds, metrics, metadata
```

The UI never calls scikit-learn directly. It calls `analyze_tokens` in `app/core.py`, which calls `explain_trace` in `src/explain.py` with the bundle loaded by `champion_bundle()`. The bundle is cached with `functools.lru_cache`, so the first request loads it and every later request reuses it. This is why the app is fast and why the Validation tab can compare the app path with the direct bundle path.

### 11.2 The four tabs

#### Analyze a trace

Three input paths:

- **Demo trace.** One held-out normal plus one held-out trace per attack type. The picker shows the true label and the frozen reference score, so the demo cannot silently mislabel a trace.
- **Paste.** Syscall ids separated by spaces, commas, semicolons, or newlines; `#` comments are stripped.
- **Upload.** A `.txt` file.

The result panel shows:

- the anomaly score, verdict, trace length, and request latency;
- a gauge with the threshold;
- a per-transition surprisal chart, with the training q95 line and the top segments shaded;
- the top suspicious transitions with syscall names;
- the top segments with position ranges and mean surprisal;
- an optional champion-vs-runner comparison;
- a JSON download of the full result.

The sidebar has three sliders:

1. **Decision threshold** — 0.0 to 10.0, step 0.05, defaulting to the frozen value. The score never changes; only the line moves. When the slider is at the displayed default, the app uses the exact frozen number `2.9797703044174435`, not the rounded `2.98`. That small detail matters: it guarantees the demo reproduces the reported verdicts bit-for-bit.
2. **Number of suspicious segments** — 1 to 6, default 3.
3. **Number of top transitions** — 3 to 10, default 5.

There is also a **Compare with runner-up (kNN)** toggle. The two scores live on different scales (mean surprisal vs cosine distance), so the UI tells the user to compare **verdicts**, not raw numbers.

#### Batch scoring

Two input modes:

- a CSV with a trace text column (`trace`, `tokens`, `syscalls`, `trace_text`, or `sequence`) and an optional id column (`trace_id`, `id`, or `name`);
- several `.txt` files.

Each row is parsed and scored independently. A parse error is reported for that row and does not abort the batch. The output table contains the trace id, token count, score, threshold, verdict, optional runner-up score and verdict, the top transition, latency, and warnings. It can be downloaded as CSV.

#### Validation

The tab runs a fixed 20-trace check:

- 10 held-out normals and 10 held-out attacks;
- all six attack types represented;
- each trace is scored twice: through the app path and through the frozen bundle path;
- the tab reports the maximum absolute score difference, verdict agreement, coverage, and latency.

The 20 traces and their reference scores live in `reports/app_consistency_cases.json`, so the check runs on the deployed app without shipping the full ADFA pickle.

Latest result (2026-11-21):

| Check | Result |
|---|---|
| Maximum absolute score difference | **0.0** |
| Verdict agreement at the frozen threshold | **20/20** |
| Coverage | 10 normal + 10 attack, 6/6 attack types |
| Median latency | **0.96 ms** per trace (351 syscalls, 50 runs) |
| p95 latency | **1.75 ms** |
| Mean latency | **1.10 ms** |
| Throughput | about **1,038 traces/s** |

These 20 traces test **reproducibility**, not recall. The sample is fixed and small, so the detection counts on it are not an estimate of test performance.

#### Method & limits

The tab states the dataset, the train/test protocol, the frozen threshold and its source, the seed-0 test metrics from `final_config.json`, and the limitations. It also gives the local run command. This is deliberately visible in the product: a user should not have to read the report to learn that the detector is a triage signal.

### 11.3 Input validation

`parse_trace_text` is shared by demo, paste, upload, and batch. It:

- rejects empty input, including input that is only comments;
- strips `#` comments and tolerates a copied CSV header;
- accepts whitespace, commas, semicolons, and newlines;
- rejects non-integers with the offending token and position;
- rejects negative ids;
- rejects traces longer than **50,000** calls (a safety cap);
- warns below **10** calls, because the mean is unstable;
- warns on ids never seen in training, listing up to 10.

The last point is important. The vector models map unseen ids to `<UNK>`; the Markov chain scores them with smoothing and backoff. In both cases the app **warns** rather than silently pretending the id is known.

### 11.4 Latency measurement

The latency number is measured around the scoring call with `time.perf_counter()`. The Validation tab repeats a representative 351-call trace 50 times, discards nothing, and reports median, mean, p95, minimum, maximum, and traces per second. The Analyze tab reports the latency of the actual request.

What the number includes: parsing is done before the timer in the Validation tab, so the reported latency is **scoring plus explanation**, not file I/O or Streamlit rendering. This is stated in the report. It is the right number for “how long does the model take?”, not for “how long does a page load take?”.

### 11.5 Deployment target: Streamlit Community Cloud

The chosen deployment target is **Streamlit Community Cloud**, which is free for public repositories and for private repositories once the Streamlit GitHub app is authorized. The repository is packaged for that target: the entry point, pinned requirements, and theme are committed, and the commands below reproduce the cloud setup locally. The live app is deployed at <https://traceguard-final-z3su4pcffbbhyj3rgyiwdf.streamlit.app>. The entry point is:

```text
app/streamlit_app.py
```

The requirements are pinned in `requirements.txt` to the environment that froze the bundles:

```text
numpy==2.5.4
pandas==3.1.1
scikit-learn==1.9.1
scipy==1.18.1
joblib==1.6.0
streamlit==1.67.0
altair==6.3.0
```

Pinning matters because a joblib bundle is tied to the scikit-learn version that wrote it. Loading a bundle written by one version into another can warn or fail. The pins make the deployment reproducible.

`.streamlit/config.toml` sets the theme, a 50 MB upload limit, and disables usage stats. The frozen bundles are committed, so the cloud app does not need the raw dataset or a training step.

A Docker/Gradio Hugging Face Space was considered and rejected: free CPU Spaces require a paid plan for Docker Spaces, while Streamlit Community Cloud fits the free constraint and the existing entry point.

**Deployment status.** The app is live on Streamlit Community Cloud at <https://traceguard-final-z3su4pcffbbhyj3rgyiwdf.streamlit.app>. It serves the frozen champion and runner-up bundles, so it reproduces the reported scores without retraining. The repository is also packaged for local reproduction (entry point, pinned requirements, theme). If the GitHub repository is private, the Streamlit GitHub app must be authorized and the app's sharing setting must allow the intended audience.

### 11.6 Reproducibility on the deployed app

The Validation tab is the deployment's self-test. It compares:

- the app path: `analyze_tokens` → `explain_trace` → cached bundle;
- the reference path: direct scoring with the frozen bundle.

A maximum difference of **0.0** and **20/20** verdict agreement means the UI is not silently changing the model. This is a stronger claim than “the app runs”: it says the app computes the same function that produced the report.

The check is limited to 20 traces. It does not prove correctness on all inputs; it proves that the deployed code path and the frozen model agree on a representative fixed sample.

### 11.7 What the app deliberately does not do

- It does not retrain, fine-tune, or adapt the threshold online.
- It does not accept live system calls from a host; it scores traces the user provides.
- It does not claim to identify an attack family.
- It does not block anything.
- It does not hide the threshold or the score scale.
- It does not ship the raw dataset; only the frozen bundles and 20 validation traces are committed.

These are scope choices, not omissions. A demo that pretends to be a production IDS would be less honest and harder to defend.

---

## 12. Reproducibility

### 12.1 The frozen artefacts

| Artefact | Role |
|---|---|
| `data/processed/splits/seed_{0..4}.json` | Frozen train/validation/test ids. Every experiment loads these. |
| `reports/results.csv` | 759 logged rows; the source of every metric in the report. |
| `reports/phase7_best_configs.json`, `reports/phase8_best_configs.json` | Grid winners reused by later phases. |
| `models/final_config.json` | Champion and runner-up configs, thresholds, test metrics, selection table. |
| `models/final_pipeline.joblib` | Frozen champion: model + threshold + explanation statistics. |
| `models/runnerup_pipeline.joblib` | Frozen kNN runner-up. |
| `reports/app_consistency_cases.json` | 20 fixed traces + reference scores for the app self-test. |
| `reports/app_validation.json` | Validation summary and latency. |

### 12.2 How to reproduce from scratch

```bash
# 1. environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

# 2. data: place ADFA-LD under data/raw/adfa-ld/ (see data/README.md)
#    raw data is git-ignored and not redistributed

# 3. parse and cache
python -m src.data

# 4. experiment groups (each writes rows to reports/results.csv)
python -m src.phase7    # one-class grids, leaderboard, representation ablation
python -m src.phase8    # Markov/HMM grids
python -m src.phase9    # thresholds, learning curve, leave-one-type-out
python -m src.phase10   # semi-supervised
python -m src.phase11   # HDFS transfer and duplicate sensitivity
python -m src.phase12   # weighted selection, final test, bundle saving

# 5. app
python -m app.make_validation
streamlit run app/streamlit_app.py
```

Exact command names may differ slightly by file; each module is runnable with `python -m src.<module>` and writes its own log. The important property is that every stage reads frozen splits and never re-splits.

### 12.3 What is deterministic and what is not

| Component | Determinism |
|---|---|
| Splits | Deterministic given the seed; stored as JSON. |
| Vocabulary, scaler, SVD | Deterministic given the training rows. |
| Markov, kNN, PCA | Deterministic. |
| GMM, Isolation Forest, HMM | Fixed `random_state=0`; deterministic on the same machine and library version, not guaranteed across versions. |
| Streamlit app scoring | Deterministic; no sampling. |

The version pins in `requirements.txt` are part of reproducibility, especially for joblib bundles.

### 12.4 What a reviewer should check first

1. `reports/results.csv` has 759 rows and the tags in Section 6.6.
2. `models/final_config.json` has the champion threshold `2.9797703044174435` and the selection table.
3. `reports/app_consistency_cases.json` has 20 cases and the Validation tab reproduces them.
4. The test metrics in `final_config.json` match Section 8.2.
5. The report's Appendix C formulas match Appendix A of this document.

---

## 13. Limitations, ethics, and responsible use

### 13.1 Statistical limitations

- **Small attack sample.** 523 test attacks, 53–123 per family. The binomial margin is about ±4 points overall and ±9–12 per family. Differences of two or three points between models are noise.
- **Split uncertainty dominates.** Five seeds vary the split, not the model initialisation. The reported standard deviation answers “would a different split tell a different story?”, not “would a different GMM initialisation tell a different story?”.
- **Prevalence sensitivity.** PR-AUC and precision depend on the attack base rate. The test set is 33.4% attacks; a real network is far below 1%.
- **Duplicate familiarity.** Under the standard split, 43% of test normals are exact copies of training traces. The strict sensitivity is the honest lower bound.
- **No drift.** The evaluation is a frozen snapshot. A software update or a new workload can move the normal distribution.

### 13.2 Modelling limitations

- **Order-blind alternatives.** kNN, PCA, GMM, LOF, OCSVM, and Isolation Forest treat a trace as a vector and lose sequence. They are useful comparisons, not replacements.
- **Mean dilution.** The champion averages surprisal over the whole trace. A localized intrusion in a long trace can be diluted. A sliding-window score would address it, at the cost of more alarms per trace.
- **No attack-type output.** The model says “unusual”, not “Hydra SSH”. Per-family recall is an evaluation result, not a prediction.
- **Threshold transfer.** A q95 threshold from one normal sample does not automatically transfer to another environment. The HDFS experiment shows this directly.
- **Short traces.** Below 10 calls the score is unstable; the app warns.
- **Unknown ids.** Novel syscalls are smoothed, so novelty is not the same as malice.

### 13.3 Data and ethical limitations

- **No arguments or context.** The trace has syscall ids only. `open("/etc/shadow")` and `open("/tmp/x")` are the same token.
- **Lab data.** ADFA-LD is a 2011 i386 lab dataset with six simulated families. Modern systems, containers, and attacks are not represented.
- **Label provenance.** Labels come from the attack tool that generated the trace; normals come from a limited workload set. Some hostile-looking normal work is labelled negative, and vice versa.
- **Privacy.** System-call traces can reveal software behaviour. A real deployment would need access controls, retention limits, and a legal basis.
- **Dual use.** An anomaly detector can support defence or surveillance. The project is presented as a defensive triage tool with an explicit human in the loop.

### 13.4 Responsible-use statement

TraceGuard is a **research prototype and a triage aid**. It must not be used as an autonomous blocker, a disciplinary tool, or a sole basis for accusing a user or process. At a realistic 1% prevalence its precision is about 7.9%: most alarms would be false. Any deployment needs:

- a human review step;
- a stated false-alarm budget;
- monitoring for drift;
- a feedback loop that records confirmed and refuted alarms;
- a privacy and retention policy.

The honest summary is: **it finds roughly one attack in three at a 5% false-alarm budget on this benchmark, and roughly one in four under the strict duplicate-controlled split.** That is useful for prioritising analyst attention. It is not a security guarantee.

---

## 14. Viva questions and answers

The questions are grouped by theme. Each answer is short enough to say aloud, with a pointer to the section that supports it.

### 14.1 Problem and paradigm

**Q1. What problem does TraceGuard solve?**
It scores a sequence of system calls for how unusual it is compared with normal software, and flags traces above a threshold. It is host-based anomaly detection, not signature matching.

**Q2. Why anomaly detection instead of classification?**
Attacks are rare, labels are expensive, and novel attacks are the point. A classifier trained on six known families may fail on a seventh. A one-class model learns normal and can flag what it has never seen.

**Q3. Is this supervised, unsupervised, semi-supervised, or self-supervised?**
The champion is unsupervised at fit time: it sees only normal traces and no labels. Its training objective is also self-supervised: it predicts the next call from the previous calls, so the supervision comes from the sequence itself. The project also includes a semi-supervised experiment (E10) and uses trace-level labels for evaluation and for a supervised upper bound.

**Q4. Where is the “association” technique the assignment mentions?**
The Markov chain is a sequential association model: it learns which call tends to follow a given context. We did not run Apriori/FP-growth because frequent-itemset rules discard order and do not naturally produce a calibrated per-trace score.

**Q5. What is the unit of analysis?**
One trace: the ordered syscall sequence of one process or session. The label is trace-level. The model does not localise the malicious calls, although the explanation highlights unusual transitions.

### 14.2 Data

**Q6. Which datasets did you use and why?**
ADFA-LD as the primary benchmark: real host syscall traces, six attack families, small enough for many CPU experiments, and a well-known duplicate problem. HDFS Loghub as a transfer corpus with a different alphabet, used only to test whether the pipeline travels.

**Q7. How did you verify the data?**
Two mirrored copies were compared file by file: 5,952 files each, zero byte differences on common files. Parsing found 5,951 valid traces, no empty or non-integer files. The 175 distinct syscall ids were checked against the i386 table: 175/175 matched.

**Q8. Why does the syscall table matter?**
The ids are platform-specific. Id 168 is `poll` on i386 but something else on x86-64. Using the wrong table would make every explanation plausible and wrong.

**Q9. What is the duplicate problem?**
5,205 normal files contain only 3,122 unique sequences: about 40% are extra copies. If a copy lands in both train and test, the model looks like it generalises when it has memorised. We deduplicate the training side and measure the effect with a strict split.

**Q10. Why not deduplicate everywhere?**
The standard protocol matches common ADFA-LD benchmarking practice and makes the duplicate risk visible. The strict variant removes every test copy of a training trace and is reported as the lower bound.

**Q11. Why 60/20/20 for normals but 30/70 for attacks?**
Normals are plentiful, so 60/20/20 gives about 2,000 training traces. Attacks are scarce, so 30/70 keeps enough test attacks per family for a stable per-family recall. The cost is an attack-heavy test set, which is reported.

**Q12. What is the attack prevalence in validation and test?**
Validation 17.6%, test 33.4%, full dataset 12.5%. PR-AUC and precision must be read against these baselines.

### 14.3 Preprocessing

**Q13. Why relative frequencies rather than raw counts?**
Traces have different lengths. Relative frequencies make the vector a composition, so a long trace does not dominate simply because it has more calls. The three extras (log length, distinct count, UNK ratio) restore coarse length and diversity information.

**Q14. What is `<UNK>` and why is it needed?**
The vocabulary is fitted on training ids. An id never seen in training is mapped to a reserved unknown column so the vector model always has a valid input. The Markov chain instead uses smoothing and warns the user.

**Q15. Why MaxAbs scaling?**
It preserves zeros and sparsity, keeps the natural frequency scale, and avoids amplifying rare low-variance features. It is a linear rescale, so within-feature order is unchanged.

**Q16. Why not ordinary standardisation?**
Subtracting a dense mean from a sparse matrix makes it dense. We use `StandardScaler(with_mean=False)` when standardisation is tested: divide by the standard deviation without centring.

**Q17. Why truncated SVD?**
Distances in high-dimensional sparse space are dominated by frequent features and noise. SVD finds the dominant directions and compresses to 84 components for representation A at 95% variance, making kNN and GMM faster and more stable.

**Q18. Is SVD the same as PCA?**
No. `TruncatedSVD` does not centre the data. It preserves sparsity. PCA with mean subtraction is used separately in the reconstruction detector.

**Q19. What did the preprocessing ablation show?**
It is not cosmetic. With SVD fixed, kNN moved from 0.176 (raw counts) to 0.567 (MaxAbs first). OCSVM moved from 0.120 (no scaling) to 0.330 (standardised). The algorithm did not change; the geometry did.

**Q20. Why B2 bigrams for some models?**
B2 keeps local order: `read → open` differs from `open → read`. PCA reconstruction and Isolation Forest did better on bigram counts than on global frequencies. The best representation is model-dependent.

### 14.4 Models

**Q21. How does the Markov champion work?**
It estimates the probability of the next call given the previous five, using counts from normal traces, add-α smoothing, and hard backoff to shorter contexts when the full context is unseen. The trace score is the mean negative log-probability per transition.

**Q22. Why order 5?**
The order study shows PR-AUC rising from 0.474 at order 1 to 0.576 at order 5. The gain from 3 to 5 is small, so 5 is a reasonable choice, not a dramatic discovery. Backoff makes the sparse high-order table practical.

**Q23. Why add-α smoothing?**
Without it, an unseen transition has probability zero and infinite surprisal. Smoothing reserves a small probability for unseen transitions, so the score is finite and comparable.

**Q24. Why backoff?**
There are about 169⁵ possible five-call contexts but only about 700,000 training transitions. Most five-grams are unseen. Backoff falls back to the longest seen suffix, down to a uniform distribution.

**Q25. Why mean aggregation rather than max?**
A single rare call is common and benign. Mean asks for sustained weirdness. The ablation shows mean 0.576 vs max 0.382 PR-AUC, and recall at 5% FPR 0.373 vs 0.180.

**Q26. How does kNN score a trace?**
It stores normal training vectors and uses the distance to the nearest normal trace (k=1, cosine) after MaxAbs scaling and SVD. A far nearest neighbour means an unusual trace.

**Q27. Why cosine rather than Euclidean?**
Cosine compares direction, not magnitude, which suits relative-frequency vectors: a long and a short trace with the same composition point the same way.

**Q28. How does PCA reconstruction detect anomalies?**
It projects a trace onto the normal subspace and reconstructs it. The squared reconstruction error is the energy left in the discarded directions. A large residual means the trace does not lie in the normal subspace.

**Q29. How does a Gaussian mixture score a trace?**
It models the normal density as a weighted sum of Gaussians fitted by EM, and scores the negative log-likelihood. A trace unlikely under the normal mixture gets a high score.

**Q30. Why did the GMM underperform?**
A full covariance in 84 dimensions has about 3,570 parameters per component, times 8 components, estimated from about 2,000 traces. That is too much capacity for the sample, and the normal cloud is broad and multimodal.

**Q31. How does a one-class SVM work?**
It finds a region in an RBF feature space that contains most normal training points. ν bounds the fraction of training points outside the boundary. Points outside get a high anomaly score.

**Q32. Why did the one-class SVM underperform?**
The normal cloud is broad and multimodal, and a single smooth boundary either encloses too much (low recall) or too little (many false alarms). It is also very sensitive to scaling.

**Q33. How does LOF work?**
It compares the local density around a point with the densities around its neighbours. A point in a locally sparse region has a high LOF. It assumes a relatively homogeneous density, which normal syscall behaviour is not.

**Q34. How does Isolation Forest work?**
Random splits isolate a point; an anomalous point is isolated in fewer splits. It is excellent on tabular point anomalies but the signal here lives in transitions, not in isolated feature values.

**Q35. Why did the HMM lose to the explicit Markov chain despite having more capacity?**
A 20-state HMM has a 20×20 transition matrix and a 20×170 emission matrix, too many parameters for 2,000 traces. EM finds local optima, and the hidden states do not align with attack families. More capacity is not automatically better.

**Q36. Why not deep learning?**
The data is small, the compute is CPU-only, and interpretability matters. A sequence model with exact per-transition attribution is a better fit than a black box that would need post-hoc explanation. This is a scope choice, not a claim that deep learning cannot work.

### 14.5 Experiments and metrics

**Q37. How many experiments did you run?**
759 logged rows across grids, the leaderboard, representation and scaling ablations, order and aggregation studies, thresholds, learning curves, leave-one-type-out, HDFS transfer, semi-supervised methods, and the final test. The tags and counts are in Section 6.6.

**Q38. Why PR-AUC rather than accuracy?**
Accuracy rewards the majority class. A model that always says normal is 82.4% accurate on validation and catches nothing. PR-AUC focuses on the attack class, and its random baseline is the attack prevalence.

**Q39. Why is the test PR-AUC higher than validation?**
The test set is attack-heavy: 33.4% vs 17.6%. PR-AUC rises with prevalence. The model did not suddenly improve; the baseline moved.

**Q40. Why report recall at a fixed FPR?**
It answers a deployment question: how many attacks do we catch if we can afford a 1% or 5% false-alarm budget? It is prevalence-independent and comparable across datasets.

**Q41. How did you choose the threshold?**
q95 on normal validation scores: about 5% of normal traces are flagged by construction. The test FPR is 4.4%, close to budget. q99 and best-F1 are reported as alternatives.

**Q42. What is the difference between validation and test?**
Validation is for model selection, threshold tuning, and all comparisons. Test is opened once, after the champion and threshold are frozen. No test number chose anything.

**Q43. What did leave-one-type-out show?**
Markov held-out recall is 0.849 ± 0.106, versus 0.708 for kNN, 0.472 for PCA, and 0.317 for GMM. The sequence model transfers to a family it never saw during threshold tuning. Note that E8 tunes with best-F1, so its recall is not directly comparable to the q95 test recall.

**Q44. What did the learning curve show?**
More normal data helps every model. Markov is the least data-hungry: 0.479 PR-AUC with 10% of the training data, 0.576 at 100%. kNN and PCA gain more, consistent with needing a denser sample of the normal manifold.

**Q45. What did the HDFS transfer show?**
The pipeline travels: PR-AUC stays above 0.94. The operating point may not: Markov recall at 5% FPR falls from 0.831 to 0.567 under leak-free deduplication, and kNN flags 13–27% of HDFS normals. Ranking and calibration are different objects.

**Q46. Why does the strict duplicate split lower recall?**
The threshold is calibrated on a validation set full of familiar normals. Removing test copies of training traces reveals that the line is too permissive: it rises from 2.98 to 3.49, and recall falls from 37.1% to 26.7%.

**Q47. What is the prevalence cliff?**
Precision depends on prevalence. At 1% attacks, a 37.1% TPR and 4.4% FPR give about 7.9% precision: 37 true alerts against 434 false ones. That is arithmetic, not a model bug, and it is why the tool is triage.

**Q48. Did semi-supervised learning help?**
Not at this scale. With 1% labels (about 2 attacks), the label-free Markov (0.575) beats a random forest (0.346). At 5–10% labels the forest overtakes it (0.634, 0.713). Self-training and label spreading did not beat the label-free baseline. It is an honest negative result for those methods at that scale.

**Q49. How did you choose the winner?**
A frozen weighted rubric: 30% ranking, 25% low-FPR recall, 15% stability, 15% unseen-attack recall, 10% latency/size, 5% simplicity. Markov scores 0.904, kNN 0.739, PCA 0.734, GMM 0.127. A sensitivity analysis shows kNN would win if speed and size were weighted 35%.

**Q50. Is the margin between Markov and kNN significant?**
On PR-AUC alone it is 0.018, about one standard deviation, so it is close. The multi-criterion selection separates them more clearly because Markov is more stable and transfers better to unseen families. We say “narrowly” rather than “clearly”.

### 14.6 Deployment

**Q51. What does the app do?**
It scores a demo, pasted, or uploaded trace; shows the score, verdict, threshold, per-transition surprisal, and top suspicious segments; supports batch CSV and multiple `.txt` files; and includes a 20-trace reproducibility check and a method/limits tab.

**Q52. Does the app retrain?**
No. It loads frozen joblib bundles once and reuses them. Training happens offline in the experiment pipeline.

**Q53. How do you know the app matches the report?**
The Validation tab compares the app path with the direct frozen-bundle path on 20 fixed traces. The maximum score difference is 0.0 and verdict agreement is 20/20.

**Q54. What is the latency?**
Median 0.96 ms, p95 1.75 ms, mean 1.10 ms for a 351-call trace, about 1,038 traces/s. The measurement is scoring plus explanation, not file I/O or page rendering.

**Q55. Why is the threshold slider safe?**
The score is fixed; only the decision line moves. At the slider's default, the app uses the exact frozen threshold, not the rounded display value, so the demo reproduces the reported verdicts.

**Q56. Why Streamlit Community Cloud?**
It is free for the project's constraints and serves the existing Python entry point. A Docker/Gradio Hugging Face Space would require a paid plan for free CPU. The pinned requirements make the deployment reproducible.

### 14.7 Critical questions

**Q57. What is the weakest part of the project?**
The data. The traces have no arguments or context, the test set is attack-heavy, and duplicates flatter the standard split. The strict sensitivity (one detection in four) is the honest number. The model is also static and does not adapt to drift.

**Q58. If you had another month, what would you do?**
A sliding-window or segment-level score to address mean dilution; a proper nested seed design to separate split and initialisation variance; a temporal split to measure drift; argument-aware features if available; and a small human-in-the-loop evaluation of the triage queue.

**Q59. Why should anyone trust the numbers?**
Because the protocol is frozen and auditable: splits are stored, thresholds are fitted on validation only, test is opened once, every metric comes from `results.csv`, the app reproduces the frozen scores, and the negative results (HMM, Isolation Forest, semi-supervised) are reported rather than hidden.

**Q60. What is the one-sentence defence?**
Normal software has a grammar; intrusions often speak ungrammatical syscall sequences. We learn that grammar from normal traces only, score a trace by its average surprise, calibrate the alarm on validation normals, explain the score transition by transition, and deploy the frozen model in an app that reproduces the reported numbers exactly.

---

## 15. Glossary

| Term | Meaning |
|---|---|
| **ADFA-LD** | Australian Defence Force Academy Linux Dataset: host syscall traces with normal and six attack families. |
| **Anomaly score** | A continuous number where higher means more unusual. Its scale is model-specific. |
| **Add-α smoothing** | Adding a small constant α to every count so unseen events have non-zero probability. |
| **Backoff** | Falling back to a shorter context when the full context was never seen. |
| **Bigram** | A pair of adjacent tokens. |
| **BOS** | Beginning-of-sequence symbol used to pad the start of a trace for the Markov chain. |
| **Calibration** | Turning a score into a decision at a chosen false-alarm budget. |
| **Cosine distance** | `1 − cosine_similarity`; compares direction, not magnitude. |
| **CV** | Coefficient of variation, `std / mean`; lower is more stable. |
| **EM** | Expectation–maximisation; fits latent-variable models such as GMM and HMM. |
| **FPR** | False-positive rate: fraction of normals flagged. |
| **HDFS** | Hadoop Distributed File System log-anomaly dataset used as a transfer corpus. |
| **HMM** | Hidden Markov Model: a Markov chain over hidden states with emissions. |
| **i386** | 32-bit x86 syscall table used by ADFA-LD. |
| **Isolation Forest** | An ensemble of random partition trees; anomalies isolate quickly. |
| **kNN** | k-nearest neighbours; here, distance to normal training traces. |
| **LOF** | Local Outlier Factor; compares local density with neighbours' density. |
| **Markov chain** | A model where the next state depends on a finite context of previous states. |
| **MaxAbs** | Divide each feature by its maximum absolute training value; preserves zeros. |
| **Mean surprisal** | Average negative log-probability per transition; the champion's score. |
| **One-Class SVM** | A boundary estimator trained on normal data only. |
| **PR-AUC** | Area under the precision–recall curve; random baseline equals prevalence. |
| **Precision** | Of the traces flagged, the fraction that are attacks. |
| **Recall / TPR** | Of the attacks, the fraction flagged. |
| **ROC-AUC** | Probability a random attack ranks above a random normal. |
| **Self-supervised** | Supervision derived from the data itself, e.g. predict the next token. |
| **Semi-supervised** | A small labelled set plus a large unlabelled set. |
| **SVD** | Singular value decomposition; truncated SVD compresses sparse features. |
| **Surprisal** | `−ln P(event)`; high surprisal means an unlikely event. |
| **Threshold** | The score line that turns a score into a verdict. |
| **Trace** | One ordered sequence of syscall ids. |
| **UNK** | Reserved token for ids not in the training vocabulary. |
| **Weak supervision** | Coarse or noisy labels, e.g. one label per trace. |

---

## Appendix A. Formulas

This appendix collects every formula used in the project, in the notation of the code. It is the mathematical companion to the plain-English body.

### A.1 Notation

| Symbol | Meaning |
|---|---|
| `T = (s₁, …, sₙ)` | A trace of `n` syscall ids. |
| `V` | Vocabulary size (number of distinct training ids, plus UNK where relevant). |
| `k` | Markov context order. |
| `α` | Additive smoothing constant. |
| `c` | A context, i.e. a tuple of previous calls. |
| `count(c)` | Number of times context `c` occurred in training. |
| `count(c, x)` | Number of times call `x` followed context `c`. |
| `x` | A feature vector (one trace). |
| `d` | Feature dimension. |
| `μ`, `Σ` | Mean and covariance. |
| `π` | A mixture weight, or attack prevalence (context makes it clear). |
| `π̂` | Estimated prevalence. |
| `TP, FP, FN, TN` | Confusion-matrix counts at a fixed threshold. |

### A.2 Markov chain

**Context probability with add-α smoothing:**

```text
P(x | c) = ( count(c, x) + α ) / ( count(c) + α · V )
```

**Backoff:** let `c_j` be the suffix of `c` of length `j`. The model uses

```text
P(x | c) = P(x | c_{j*}),   j* = max{ j : count(c_j) > 0 }
```

and if no suffix is seen,

```text
P(x | c) = 1 / V.
```

**Per-transition surprisal:**

```text
z_t = −ln P( s_t | s_{t−k}, …, s_{t−1} )
```

with `k` BOS symbols before `s₁`.

**Trace score (mean aggregation):**

```text
score(T) = (1/n) · Σ_{t=1}^{n} z_t
```

**Other aggregations:**

```text
max:        max_t z_t
top5_mean:  mean of the 5 largest z_t
top10_mean: mean of the 10 largest z_t
frac_rare:  (1/n) · #{ t : z_t > −ln 0.01 }
```

**Threshold:** the `q`-quantile of normal validation scores:

```text
τ_q = Quantile_q( { score(T) : T ∈ validation normals } )
champion: q = 0.95 → τ = 2.9797703044174435
```

### A.3 k-nearest neighbours

**Cosine similarity and distance:**

```text
sim(x, z) = (x · z) / (||x||₂ · ||z||₂)
dist(x, z) = 1 − sim(x, z)
```

**Score:**

```text
score(x) = (1/k) · Σ_{i=1}^{k} dist(x, x_i)
```

where `x_i` are the `k` nearest normal training vectors. Selected: `k = 1`, cosine.

### A.4 PCA reconstruction

Let `μ` be the training mean, `W_k ∈ ℝ^{d×k}` the first `k` principal axes (orthonormal columns), and `x` a trace.

**Projection and reconstruction:**

```text
a = W_kᵀ (x − μ)
x̂ = μ + W_k a
```

**Reconstruction error:**

```text
score_PCA(x) = ||x − x̂||₂²
             = Σ_{j=k+1}^{d} ( w_jᵀ (x − μ) )²
```

**Variance retained:**

```text
retained(k) = Σ_{j=1}^{k} λ_j / Σ_{j=1}^{d} λ_j ≥ target
```

where `λ_j` are the eigenvalues of the training covariance (in practice, squared singular values). Selected target: 0.99 on representation B2.

### A.5 Gaussian mixture model

**Mixture density:**

```text
p(x) = Σ_{m=1}^{M} π_m · N(x | μ_m, Σ_m)
Σ_m π_m = 1,   π_m ≥ 0
```

**Multivariate Gaussian:**

```text
N(x | μ, Σ) = (2π)^{−d/2} |Σ|^{−1/2}
              exp[ −½ (x − μ)ᵀ Σ^{−1} (x − μ) ]
```

**Anomaly score:**

```text
score_GMM(x) = −ln p(x)
```

**EM updates (informal):**

```text
E-step:  γ_{im} = π_m N(x_i | μ_m, Σ_m) / Σ_l π_l N(x_i | μ_l, Σ_l)
M-step:  π_m = (1/N) Σ_i γ_{im}
         μ_m = Σ_i γ_{im} x_i / Σ_i γ_{im}
         Σ_m = Σ_i γ_{im} (x_i − μ_m)(x_i − μ_m)ᵀ / Σ_i γ_{im}
```

`reg_covar = 1e-5` is added to the diagonal of `Σ_m` for numerical stability.

### A.6 One-Class SVM

**Primal:**

```text
min_{w, ρ, ξ}  ½ ||w||² − ρ + (1 / (ν n)) Σ_i ξ_i
s.t.           wᵀ φ(x_i) ≥ ρ − ξ_i,   ξ_i ≥ 0
```

**Dual:**

```text
min_α  ½ Σ_i Σ_j α_i α_j K(x_i, x_j)
s.t.   0 ≤ α_i ≤ 1/(ν n),   Σ_i α_i = 1
```

**Decision function and score:**

```text
f(x) = Σ_i α_i K(x_i, x) − ρ
score_OCSVM(x) = −f(x)
```

**RBF kernel:**

```text
K(x, z) = exp(−γ ||x − z||²)
```

Selected: `ν = 0.01`, `γ = 1e-3`.

### A.7 Local Outlier Factor

**k-distance:** `d_k(p)` is the distance from `p` to its `k`-th nearest neighbour.

**k-nearest-neighbour set:** `N_k(p)`, excluding `p` itself.

**Reachability distance:**

```text
reach-dist_k(p, q) = max{ d_k(q), d(p, q) }
```

**Local reachability density:**

```text
lrd_k(p) = 1 / [ (1/|N_k(p)|) · Σ_{q ∈ N_k(p)} reach-dist_k(p, q) ]
```

**LOF:**

```text
LOF_k(p) = [ (1/|N_k(p)|) · Σ_{q ∈ N_k(p)} lrd_k(q) ] / lrd_k(p)
```

`LOF ≈ 1` means the point's density matches its neighbours; `LOF > 1` means it is in a locally sparser region. The implementation scores `−score_samples`, a constant shift of LOF, so the ranking is unchanged.

### A.8 Isolation Forest

**Path length:** `h_t(x)` is the number of edges from the root of tree `t` to the leaf isolating `x`.

**Average path length:**

```text
E[h(x)] = (1/T) Σ_{t=1}^{T} h_t(x)
```

**Normalising constant:**

```text
c(n) = 2H(n − 1) − 2(n − 1)/n
H(m) = Σ_{i=1}^{m} 1/i ≈ ln m + γ
```

where `n` is the subsample size and `γ ≈ 0.5772` is Euler's constant.

**Isolation score:**

```text
s_IF(x) = 2^{−E[h(x)] / c(n)}
```

**Anomaly score used:**

```text
score_IF(x) = −s_IF(x)
```

so higher means more anomalous, consistent with the rest of the project.

### A.9 Hidden Markov Model

**Model:** hidden states `Z_t ∈ {1, …, M}`, initial distribution `π`, transition matrix `A`, emission matrix `B`:

```text
P(Z_1 = i) = π_i
P(Z_t = j | Z_{t−1} = i) = A_{ij}
P(s_t = x | Z_t = j) = B_{jx}
```

**Likelihood of a trace (forward algorithm):**

```text
α_1(j) = π_j B_{j, s_1}
α_t(j) = [ Σ_i α_{t−1}(i) A_{ij} ] B_{j, s_t}
P(T) = Σ_j α_n(j)
```

**Score:**

```text
score_HMM(T) = −ln P(T) / n
```

The `1/n` normalisation makes traces of different lengths comparable.

**Training:** Baum–Welch (EM), `n_iter = 10`, `emissionprob_prior = 1.1`.

### A.10 Metrics

**Confusion counts at threshold `τ`, with `score ≥ τ` meaning attack:**

```text
TP = #{ attacks : score ≥ τ }
FP = #{ normals : score ≥ τ }
FN = #{ attacks : score < τ }
TN = #{ normals : score < τ }
```

**Precision, recall, false-positive rate, F1:**

```text
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
FPR       = FP / (FP + TN)
F1        = 2 · Precision · Recall / (Precision + Recall)
```

**ROC-AUC:**

```text
ROC-AUC = P( score(attack) > score(normal) )
        + ½ · P( score(attack) = score(normal) )
```

**Average precision (PR-AUC):**

```text
AP = Σ_n (R_n − R_{n−1}) · P_n
```

where `P_n` and `R_n` are precision and recall at the `n`-th threshold, and `R_0 = 0`.

**Recall at a fixed false-positive rate:**

```text
τ_β = Quantile_{1−β}( { score(T) : T normal } )
Recall@β = (1 / #attacks) · #{ attacks : score ≥ τ_β }
```

**Per-type recall:**

```text
Recall_type(t) = (1 / #attacks of type t) · #{ attacks of type t with score ≥ τ }
```

**Precision at a given prevalence (Bayes):**

```text
Precision(π) = (π · TPR) / ( π · TPR + (1 − π) · FPR )
```

**Coefficient of variation:**

```text
CV = std(PR-AUC across seeds) / mean(PR-AUC across seeds)
```

### A.11 Self-training

Let `L` be the labelled set, `U` the unlabelled set, `f` the base classifier, and `τ` a confidence threshold.

```text
1. Fit f on L.
2. For each x ∈ U: p(x) = f.predict_proba(x)[1].
3. Pseudo-label:
       x is positive if p(x) ≥ τ
       x is negative if p(x) ≤ 1 − τ
       otherwise discard.
4. L' = L ∪ pseudo-labelled rows.
5. Fit f on L'; repeat for 3 rounds.
6. Score = final p(x).
```

Confidence thresholds: `τ ∈ {0.80, 0.90, 0.95}`. Base classifiers: random forest (200 trees, balanced) or logistic regression (`max_iter=2000`, balanced).

### A.12 Label spreading

**Affinity matrix:**

```text
W_ij = exp(−γ ||x_i − x_j||²)          (RBF graph)
W_ij = 1 if x_j is a k-NN of x_i        (kNN graph)
```

**Degree matrix and normalised affinity:**

```text
D = diag( Σ_j W_ij )
S = D^{−1/2} W D^{−1/2}
```

**Iteration:**

```text
F^{(t+1)} = α S F^{(t)} + (1 − α) Y
```

where `Y` holds one-hot labels on labelled rows and zeros elsewhere, and `α ∈ (0, 1)`.

**Closed-form limit:**

```text
F* = (I − α S)^{−1} Y
```

The class-1 column of `F*` is the anomaly score.

### A.13 Feature transforms

**Relative frequency (representation A):**

```text
x_j = count_j(T) / n
```

**Trace-level extras:**

```text
x_{V+1} = ln(1 + n)
x_{V+2} = number of distinct ids in T
x_{V+3} = count_unk(T) / n
```

**IDF (representation A_idf):**

```text
idf_j = ln( (1 + N) / (1 + df_j) ) + 1
x_j   = frequency_j · idf_j
```

**Bigram relative count (representation B2):**

```text
x_g = count_g(T) / n
```

where `g` is an adjacent pair, and only the top 1,000 training bigrams are kept.

**MaxAbs scaling:**

```text
x'_j = x_j / max_i |X_{ij}|
```

**Standardisation without centring:**

```text
x'_j = x_j / σ_j
```

**Truncated SVD:**

```text
X ≈ U_k Σ_k V_kᵀ
x' = x V_k
```

**Explained variance ratio:**

```text
r_j = σ_j² / Σ_l σ_l²
```

**Weighted selection score:**

```text
total = 0.30 · s_ranking
      + 0.25 · s_low_FPR
      + 0.15 · s_stability
      + 0.15 · s_unseen
      + 0.10 · s_latency_size
      + 0.05 · s_simplicity
```

with min-max normalisation

```text
s' = (s − min) / (max − min)
```

and inversion `s' = 1 − s'` for criteria where smaller is better.

---

## Appendix B. Exact configurations and numbers

This appendix is the quick-reference sheet. Every number comes from `models/final_config.json` or `reports/results.csv`.

### B.1 Dataset

| Item | Value |
|---|---:|
| ADFA-LD traces | 5,951 |
| Normal | 5,205 |
| Attack | 746 |
| Attack prevalence | 12.5% |
| Distinct syscall ids | 175 |
| Ids in normal traces | 174 |
| Median trace length | 343 |
| Longest trace | 4,494 |
| Total syscalls | 2,747,550 |
| Unique normal sequences | 3,122 |
| Redundant normal copies | 2,083 (~40%) |
| Normal traces in duplicate groups | 2,467 (47.4%) |
| Unique attack sequences | 732 |
| Attack duplicate copies | 14 |

Attack families:

| Family | Traces |
|---|---:|
| Adduser | 91 |
| Hydra_FTP | 162 |
| Hydra_SSH | 176 |
| Java_Meterpreter | 124 |
| Meterpreter | 75 |
| Web_Shell | 118 |

### B.2 Splits (seed 0)

| Split | Normal | Attack |
|---|---:|---:|
| Train | 2,003 | 0 |
| Validation | 1,041 | 223 |
| Test | 1,041 | 523 |

Validation prevalence 17.6%; test prevalence 33.4%. Train duplicates removed: 1,120.

Seed variation:

| Seed | Train normal | Duplicates removed |
|---:|---:|---:|
| 0 | 2,003 | 1,120 |
| 1 | 2,034 | 1,089 |
| 2 | 1,994 | 1,129 |
| 3 | 1,987 | 1,136 |
| 4 | 2,009 | 1,114 |

Validation and test sizes are fixed by construction.

### B.3 Representations

| Name | Width | What it is |
|---|---:|---|
| A | ~173 | Relative frequencies + log length + distinct count + UNK ratio |
| A_idf | ~173 | A with IDF weights |
| B2 | 1,000 | Top-1,000 bigram relative counts |
| B3 | 1,000 | Top-1,000 trigram relative counts |
| AB | 1,173 | A ⊕ B2 |
| C | variable | Raw UNK-mapped token sequence |

SVD components at 95% variance: A needs 84; B2 needs 331 in the exploratory curve. The `VarianceReducer` default cap is 256, which does not affect the selected models because they use A.

### B.4 Frozen model configurations

| Model | Representation | Scaler | Reducer | Key hyperparameters |
|---|---|---|---|---|
| **Markov (champion)** | C | MaxAbs (inert) | none | `k=5`, `α=0.01`, `backoff=True`, `aggregation=mean` |
| **kNN (runner-up)** | A | MaxAbs | SVD 95% | `k=1`, `metric=cosine` |
| PCA reconstruction | B2 | MaxAbs | none | `var_target=0.99` |
| GMM | A | MaxAbs | SVD 95% | `n_components=8`, `covariance_type=full`, `reg_covar=1e-5` |
| One-Class SVM | A | MaxAbs | SVD 95% | `nu=0.01`, `gamma=1e-3`, `kernel=rbf` |
| LOF | B2 | MaxAbs | SVD 95% | `n_neighbors=20`, `metric=euclidean`, `novelty=True` |
| Isolation Forest | B2 | MaxAbs | none | `n_estimators=300`, `max_samples="auto"` |
| HMM | C | MaxAbs (inert) | none | `n_components=20`, `n_iter=10`, `emissionprob_prior=1.1` |

### B.5 Thresholds

| Model | Threshold | Strategy |
|---|---:|---|
| Markov | **2.9797703044174435** | validation q95 |
| kNN | **0.04842771671693702** | validation q95 |

The app displays `2.98` but uses the exact frozen value when the slider is at its default.

### B.6 Final test (seeds 0–4)

| Metric | Markov | kNN |
|---|---:|---:|
| PR-AUC | **0.754 ± 0.023** | 0.735 ± 0.026 |
| ROC-AUC | **0.867 ± 0.008** | 0.868 |
| Precision | **0.810** | 0.790 |
| Recall | **0.371 ± 0.026** | 0.347 |
| FPR | **4.4%** | 4.6% |
| F1 | **0.509** | — |

Per-seed Markov:

| Seed | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.761 | 0.870 | 0.807 | 0.392 | 0.528 | 4.7% |
| 1 | 0.785 | 0.877 | 0.819 | 0.405 | 0.542 | 4.5% |
| 2 | 0.762 | 0.872 | 0.822 | 0.354 | 0.495 | 3.8% |
| 3 | 0.728 | 0.856 | 0.806 | 0.358 | 0.495 | 4.3% |
| 4 | 0.736 | 0.862 | 0.795 | 0.348 | 0.484 | 4.5% |

### B.7 Validation leaderboard (seeds 0–4)

| Model | PR-AUC | Recall @1% FPR | Recall @5% FPR | ms/trace |
|---|---:|---:|---:|---:|
| Markov | **0.576 ± 0.021** | **0.187** | 0.373 | 1.36 |
| kNN | 0.558 ± 0.031 | 0.135 | 0.352 | 0.07 |
| PCA | 0.521 ± 0.021 | 0.122 | **0.439** | 0.07 |
| GMM | 0.392 ± 0.053 | 0.124 | 0.302 | 0.02 |
| HMM | 0.326 (seed 0; five-seed 0.337 ± 0.020) | — | — | 3.40 |
| LOF | 0.322 ± 0.038 | — | 0.156 | 0.045 |
| OCSVM | 0.263 ± 0.058 | — | 0.045 | 0.005 |
| Isolation Forest | 0.185 ± 0.012 | — | 0.073 | 0.086 |

### B.8 Per-family recall at the frozen threshold

| Family | Test traces | Recall |
|---|---:|---:|
| Hydra_FTP | 113 | 0.50 |
| Hydra_SSH | 123 | 0.42 |
| Web_Shell | 83 | 0.37 |
| Adduser | 64 | 0.32 |
| Java_Meterpreter | 87 | 0.25 |
| Meterpreter | 53 | 0.23 |
| **All** | **523** | **0.37** |

### B.9 Strict duplicate sensitivity

| Protocol | Test normals | Threshold | Recall @ q95 | Recall @5% FPR |
|---|---:|---:|---:|---:|
| Standard | 1,041 | 2.98 | 0.371 | 0.392 |
| Strict | 578 | 3.49 | 0.267 | 0.292 |

### B.10 Leave-one-type-out (test recall)

| Model | Held-out recall |
|---|---:|
| Markov | **0.849 ± 0.106** |
| kNN | 0.708 ± 0.192 |
| PCA | 0.472 ± 0.193 |
| GMM | 0.317 ± 0.116 |

### B.11 Threshold study (means over four finalists, validation)

| Rule | Precision | Recall | FPR | F1 |
|---|---:|---:|---:|---:|
| q95 | 0.602 | 0.367 | 5.1% | 0.455 |
| q99 | 0.730 | 0.142 | 1.1% | 0.236 |
| Best F1 | 0.486 | 0.656 | 15.9% | 0.538 |

### B.12 Learning curve

| Train fraction | Markov PR-AUC | kNN PR-AUC | PCA PR-AUC |
|---:|---:|---:|---:|
| 10% | 0.479 | 0.327 | 0.338 |
| 25% | 0.517 | 0.400 | 0.380 |
| 50% | 0.538 | 0.482 | 0.459 |
| 100% | 0.576 | 0.558 | 0.521 |

### B.13 Semi-supervised (validation PR-AUC)

| Method | 1% labels | 5% labels | 10% labels |
|---|---:|---:|---:|
| One-class reference | **0.575** | 0.565 | 0.561 |
| Random forest on few labels | 0.346 | **0.634** | **0.713** |
| Self-training | 0.522 | 0.539 | 0.552 |
| Label spreading | 0.217 | 0.482 | 0.520 |
| Random forest upper bound (leaky) | 1.000 | 1.000 | 1.000 |

### B.14 HDFS transfer

| Model | ADFA PR-AUC | HDFS PR-AUC | HDFS leak-free PR-AUC | ADFA R@5% | HDFS R@5% | HDFS leak-free R@5% |
|---|---:|---:|---:|---:|---:|---:|
| Markov | 0.576 | 0.944 | 0.967 | 0.383 | 0.831 | 0.567 |
| kNN | 0.562 | 0.998 | 0.993 | 0.363 | 0.995 | 0.992 |
| PCA | 0.507 | 0.998 | 0.991 | 0.430 | 0.999 | 0.898 |

Seeds 0–2 for all columns, so the ADFA values differ slightly from the five-seed leaderboard.

### B.15 App validation and latency

| Check | Result |
|---|---|
| Cases | 10 normal + 10 attack, 6/6 types |
| Max score difference | 0.0 |
| Verdict agreement | 20/20 |
| Median latency | 0.96 ms |
| p95 latency | 1.75 ms |
| Mean latency | 1.10 ms |
| Throughput | ~1,038 traces/s |

### B.16 A note on the report's Appendix C.2

The report's Appendix C.2 says the PCA reconstruction detector keeps **95%** of the variance. The selected configuration in `reports/phase7_best_configs.json` and `models/final_config.json` uses **`var_target = 0.99`**. The grid searched 0.90, 0.95, and 0.99, and 0.99 won on validation PR-AUC. If the report is revised, the line should read 99%, or the text should say that 95% is the default while the selected model uses 99%. This companion uses 99% because that is what the frozen configuration and the code use.

---

## Appendix C. One-page oral narrative

Use this as the spine of a five-minute presentation. Each sentence maps to a section above.

> **The problem.** A program talks to the operating system through system calls. The ordered list of those calls is a trace. Normal software has a recognisable rhythm; an intrusion often produces a sequence that normal software rarely or never produces.
>
> **The idea.** Learn the grammar of normal traces, then score a new trace by how surprised that grammar is.
>
> **The model.** An order-5 Markov chain: it estimates the probability of the next call given the previous five, trained only on normal traces, with add-α smoothing and backoff. The trace score is the mean surprisal per transition. A high average means sustained weirdness.
>
> **The data.** ADFA-LD: 5,951 host syscall traces, six attack families. We verified two mirrored copies byte for byte, checked all 175 syscall ids against the i386 table, and found that about 40% of normal files are exact duplicates.
>
> **The protocol.** Pool all normals, split 60/20/20, deduplicate the training side only, and put 30% of each attack family in validation and 70% in test. No attack ever enters training. Five seeds. Test is opened once.
>
> **The preprocessing.** Training-only vocabulary, UNK mapping, relative frequencies, bigrams, trace-level extras, MaxAbs scaling, truncated SVD. The ablation shows preprocessing is part of the model: kNN moves from 0.176 to 0.567 PR-AUC when MaxAbs comes before SVD.
>
> **The comparison.** Eight classical detectors: Markov, HMM, kNN, PCA reconstruction, GMM, one-class SVM, LOF, Isolation Forest. 759 logged experiment rows, including grids, representation and scaling ablations, order and aggregation studies, thresholds, learning curves, leave-one-type-out, HDFS transfer, and semi-supervised methods.
>
> **The result.** Validation PR-AUC 0.576 ± 0.021 for Markov, narrowly ahead of kNN at 0.558. Test PR-AUC 0.754, ROC-AUC 0.867, precision 0.810, recall 0.371, FPR 4.4%. At a realistic 1% prevalence, precision is about 7.9% — the tool is triage, not a blocker.
>
> **The robustness.** Leave-one-type-out: Markov holds 0.849 recall on a family it never saw during threshold tuning, versus 0.708 for kNN, 0.472 for PCA, 0.317 for GMM. HDFS transfer: the ranking travels, the threshold may not.
>
> **The honesty.** Under a strict split that removes test copies of training normals, recall falls from 37.1% to 26.7%. The conservative reading is one detection in four. The standard split is reported because it is the project protocol; the strict row is the lower bound.
>
> **The deployment.** A Streamlit app: demo, paste, upload, batch CSV, 20-trace reproducibility check, latency, and a method/limits tab. The app loads frozen bundles, never retrains, and reproduces the frozen scores exactly: max difference 0.0, 20/20 verdicts, median latency 0.96 ms.
>
> **The explanation.** Because the score is a mean of per-transition surprisals, the explanation is exact: the app shows the transitions that produced the score, with syscall names and positions. No saliency approximation.
>
> **The one sentence.** Normal software has a grammar; intrusions often speak ungrammatical syscall sequences. We learn that grammar from normal traces only, score a trace by its average surprise, calibrate the alarm on validation normals, explain the score transition by transition, and deploy the frozen model in an app that reproduces the reported numbers exactly.

---

## Appendix D. File and claim cross-reference

Use this table when a reviewer asks “where is that in the code?”.

| Claim | Where to verify |
|---|---|
| Dataset counts, folders, duplicates | `data/README.md`; `src/data.py` |
| i386 syscall mapping, 175/175 match | `data/README.md`; `data/raw/syscall_32.tbl` |
| Frozen splits, dedupe rule, 60/20/20 and 30/70 | `src/data.py`; `data/processed/splits/seed_*.json` |
| Representations A/A_idf/B2/B3/AB/C | `src/features.py` |
| MaxAbs/standard scaling, SVD | `src/features.py` |
| Markov, HMM, kNN, PCA, GMM, OCSVM, LOF, IF | `src/models.py` |
| Experiment runner, thresholds, logging | `src/scoring.py` |
| Metrics | `src/metrics.py` |
| One-class grids, E1–E3 | `src/phase7.py` |
| Markov/HMM grids, E4–E5 | `src/phase8.py` |
| E6 thresholds, E7 learning curve, E8 leave-one-type-out | `src/phase9.py` |
| E10 self-training, label spreading | `src/phase10.py` |
| E9 HDFS transfer, duplicate sensitivity | `src/phase11.py` |
| Weighted selection, final test, bundles | `src/phase12.py` |
| Phase 14 improvement benchmark + refreeze | `src/improvement.py` |
| Improvement before/after log + summary | `reports/improvement_cycle.csv`, `reports/improvement_summary.md` |
| Frozen thresholds and test metrics | `models/final_config.json` |
| 759 experiment rows | `reports/results.csv` |
| App parsing, scoring, batch, validation, latency | `app/core.py` |
| Four-tab UI, sliders, comparison | `app/streamlit_app.py` |
| Explanation layer | `src/explain.py` |
| 20-trace reproducibility data | `reports/app_consistency_cases.json` |
| App validation summary | `reports/app_validation.json` |
| Report, 36 pages, 18 figures, Appendix C | `reports/TraceGuard_Report.pdf`, `reports/TraceGuard_Report.html` |
| Deployment instructions | `README.md` |
| Pinned runtime | `requirements.txt` |
| Theme and upload limit | `.streamlit/config.toml` |

### D.1 Claims that are easy to overstate

| Claim | Correct phrasing |
|---|---|
| “The model detects attacks.” | “The model ranks attacks above normal traces better than chance, and at q95 it catches about 37% of test attacks with a 4.4% false-positive rate.” |
| “The app is deployed.” | “The app is live on Streamlit Community Cloud at <https://traceguard-final-z3su4pcffbbhyj3rgyiwdf.streamlit.app>; it runs the frozen bundles, so it reproduces the reported scores.” |
| “Semi-supervised learning helps.” | “At 1% labels it does not; supervised learning overtakes the label-free model between 1% and 5%; self-training and label spreading did not beat the label-free baseline at this scale.” |
| “HDFS proves generalisation.” | “HDFS shows the pipeline travels across alphabets; the threshold may not, and the leak-free variant lowers recall.” |
| “The duplicate problem is solved.” | “Training is deduplicated; the standard split still keeps test copies, and the strict sensitivity quantifies the effect.” |
| “PCA keeps 95% variance.” | “The selected PCA configuration uses 99%; 95% is the default and one grid point.” |
| “The test PR-AUC is 0.754, so precision is 81%.” | “Precision is 81% only at the test set's 33.4% prevalence; at 1% prevalence it is about 7.9%.” |

---

*End of companion. The report remains the presentation layer; this document is the reference layer.*
