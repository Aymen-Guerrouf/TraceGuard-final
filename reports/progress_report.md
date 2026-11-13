# TraceGuard — Progress Report (Phases 0–5)

**Anomaly detection in system-call traces with classical ML**
ML Mini Project — ESI-SBA (Dr. N. Dif) · Aymen Guerrouf · status as of Phase 5 · Nov 2026

| Phase | What | Status |
|---|---|---|
| 0 | Setup: repo, environment, conventions, name decision | ✅ |
| 1 | Data acquisition: ADFA-LD + HDFS, verified | ✅ |
| 2 | EDA *before* preprocessing (8 figures + observations) | ✅ |
| 3 | Leak-free splitting protocol (seeds 0–4) | ✅ |
| 4 | Preprocessing & feature engineering (A / A_idf / B2 / B3 / C) | ✅ |
| 5 | EDA *after* preprocessing (7 figures + observations) | ✅ |
| 6–17 | Evaluation framework → models → ablations → app → report | ⏳ |

---

## 1. What TraceGuard is

TraceGuard learns what **normal software behavior** looks like from *system-call traces*, then
flags traces that deviate from it — intrusions, malicious payloads, abnormal executions.

**What is a system call?** Every action a program takes that needs the operating system —
reading a file, opening a network connection, writing to the screen — goes through a small,
numbered set of *system calls* (`read`, `write`, `open`, `close`, `connect`, …). A **trace** is
the ordered list of syscall numbers one process produced during its life. Crucially, this is
**not text**: tokens are integer IDs, so this is not an NLP problem — it is a
*sequence-of-symbols* problem.

**Why "one-class / semi-supervised"?** Attacks are rare and mostly look like normal behavior
with a few deviating segments. So instead of learning "what an attack looks like" (which needs
many attack examples), we learn **the shape of normal behavior** and treat everything far from
that shape as suspicious:

- **One-class models** (Isolation Forest, One-Class SVM, LOF, kNN-distance, PCA reconstruction,
  Gaussian Mixture) train on **normal traces only**;
- **Sequence-aware models** (n-gram / Markov chain, optional HMM) score how *unlikely* a
  trace's transitions are under normal behavior;
- **Semi-supervised models** (self-training, label spreading) additionally exploit a *small*
  number of labeled attacks (experiment E10 — the core answer to the brief);
- A supervised Random Forest with all labels is included **only as an upper-bound reference**,
  clearly marked as not being the project's method.

**Output for any trace:** an anomaly score `A(T) ∈ ℝ` (higher = more anomalous) and a verdict
`A(T) > τ` for a threshold τ chosen on validation data. The best model is later served in a web
app where the user pastes a trace and gets a score, a verdict, and its most suspicious segments.

---

## 2. Our data

### 2.1 Primary dataset: ADFA-LD

**What it is.** The *ADFA Linux Dataset* (UNSW Canberra, Creech & Hu, 2013): system-call traces
recorded on a **32-bit Ubuntu 11.10 Linux server** (web + database services). One file = one
trace = one line of space-separated integers. It is the standard modern successor of KDD'99 for
host-based intrusion detection.

**Structure (verified on disk):**

| Folder | Content | Traces |
|---|---|---|
| `Training_Data_Master/` | normal traces | 833 |
| `Validation_Data_Master/` | normal traces | 4,372 |
| `Attack_Data_Master/` | attack traces in 60 subfolders = 6 attack types × 10 rounds | 746 |
| **Total** | | **5,951** (0 corrupted, 0 empty, 0 malformed tokens) |

**The six attack types** (each is a different way an attacker enters/operates a Linux server):

| Type | Traces | What it simulates |
|---|---|---|
| Adduser | 91 | attacker adds a hidden user account (privilege escalation foothold) |
| Hydra_FTP | 162 | FTP password brute-force (Hydra tool) |
| Hydra_SSH | 176 | SSH password brute-force |
| Java_Meterpreter | 124 | Metasploit *Meterpreter* payload run inside a Java process (in-memory attack) |
| Meterpreter | 75 | Meterpreter payload (interactive attacker shell) |
| Web_Shell | 118 | commands executed through an uploaded web shell (e.g., PHP backdoor) |

**Key properties we measured:**

- **Lengths:** 75 → 4,494 calls; normal median **343** (mean 467), attack median **290** (mean 425).
  The distributions **overlap heavily** → trace length alone cannot separate the classes.
- **Vocabulary:** only **175 distinct syscall IDs** in the whole dataset (174 in normal traces).
  Small and closed → frequency features are cheap.
- **Only ONE syscall appears exclusively in attacks:** `rt_sigreturn` (id 173), used only by
  Java_Meterpreter. This syscall is the core primitive of *sigreturn-oriented programming*
  (SROP) exploits — a genuinely explainable security signal, but at dataset level the
  "unseen syscall (UNK)" feature will be weak.
- **Duplicates: 40% of normal traces are exact copies** (2,083 repeat copies; 3,122 unique
  normals) and 14 of 746 attack traces. The tall spike at ≈343 calls in the length histogram
  *is* the duplicate cluster. → Deduplication before training is **mandatory**, otherwise the
  same trace would appear in train *and* test and every metric would be silently inflated.

**The syscall-numbering detective story (why we re-verified everything).** The dataset ships
no name table, and the list attached to one popular mirror turned out to be the **wrong CPU
architecture** (a generic/ARM-style header — it labeled the most frequent syscall "io_cancel",
absurd for a web server). We identified the true platform from the data itself:

- The most frequent IDs are 3, 4, 5, 6 with ~100k–390k occurrences each → on **32-bit x86
  (i386)** these are exactly `read, write, open, close`;
- id **192** = `mmap2` and ids **195/197** = `stat64/fstat64` — syscalls that **only exist on
  32-bit Linux**;
- id 102 (`socketcall` — the network hub on i386) is highly frequent; max id **340** =
  `open_by_handle_at`, introduced in kernel 2.6.39 (2011) — matching the collection era;
- **All 175 IDs map cleanly into the official i386 table** (`arch/x86/entry/syscalls/syscall_32.tbl`)
  with zero leftovers.

Conclusion: every id→name mapping in TraceGuard uses the **i386 table** (saved in
`data/raw/syscall_32.tbl`). The most frequent syscalls are a textbook web-server profile:
`read, open, poll, close, stat64, mmap2, clock_gettime, write, fstat64, futex, socketcall`.

**Integrity verification.** We downloaded ADFA-LD from **two independent sources** — a GitHub
mirror and Kaggle — and compared them **byte-for-byte (MD5)**: 5,952 files in both, **0
differences** on all common files. (The Kaggle copy had one extra non-trace file, macOS
`.DS_Store` junk; its extra `TRAINING/`+`VALIDATE/` folders and `run.py` are third-party
coursework, not part of the dataset, and were not used.)

### 2.2 Secondary dataset: HDFS (Loghub)

A completely different *kind* of behavior sequence — **Hadoop Distributed File System log
events** grouped by block — used later (experiment E9) to show the pipeline generalizes beyond
syscalls. We used the **preprocessed** distribution (no need to parse the 1.5 GB raw log):

- `Event_traces.csv`: block → sequence of log-event IDs (E1…E32);
- `anomaly_label.csv`: block → `Normal` / `Anomaly` (**the** label file; a "Success" column in
  `Event_traces.csv` is a job-status label and was correctly ignored);
- **Subsample:** 50,000 normal blocks (seeded sample) + **all 16,838 anomalies** = 66,838 blocks;
- traces are **short** (median 19 events, max 284), 29 distinct event ids;
- **88% of blocks are exact duplicates** (59,152 repeat copies) — log data is massively
  repetitive, so train-side deduplication matters even more here.

### 2.3 Where the data lives

```
data/raw/                     ← raw downloads (never committed to git)
  ├── ADFA-LD.zip             ← extracted to adfa-ld/ADFA-LD/
  ├── syscall_32.tbl          ← authoritative i386 syscall name table (Linux source)
  └── ADFA-LD+Syscall+List.txt← mirror's header — WRONG platform, kept only as evidence
data/processed/
  ├── adfa_traces.pkl         ← 5,951 parsed traces (DataFrame)
  ├── hdfs_traces.pkl         ← 66,838 parsed blocks (DataFrame)
  └── splits/seed_{0..4}.json ← the frozen splits (trace_id lists)
```

---

## 3. The splitting protocol (the anti-leakage backbone)

**Why this is the most important code in the project.** If information from the test set
influences anything — the vocabulary, the scaler, the threshold, the model — then the reported
performance is a lie. Three rules, all enforced *by construction* in code:

1. **Fit on train only.** Vocabulary, UNK, IDF weights, n-gram selection, scalers, SVD, models.
2. **Tune on validation only.** Hyperparameters and thresholds; the test set is touched once
   per final model, at the very end (Phase 12).
3. **Deduplicate train only.** Val/test duplicates are kept and reported (per the plan).

**The pooled protocol** (all normal traces from both folders are pooled first):

| Split | Normal | Attack | Purpose |
|---|---|---|---|
| Train (60%) | ~2,000 *unique* (from 3,123 after removing ~1,100 dupes) | **0** | fit everything |
| Validation (20%) | 1,041 | 223 (30%) | tuning + thresholds |
| Test (20%) | 1,041 | 523 (70%) | final reporting |

Attacks are split **30% val / 70% test, stratified by attack type**, so every type appears in
both. Verified for every seed: no trace in two splits, zero attacks in train, all six types
present in val and test. Everything is **deterministic**: splits are keyed by `trace_id` and a
seeded RNG, saved as `data/processed/splits/seed_{0..4}.json` — the same file on every machine.

**Special helpers already built** (used in later phases):

- `official_split()` — train on `Training_Data_Master`, test on `Validation_Data_Master` +
  attacks (to compare fairly with numbers published by other papers);
- `make_split_loto(df, seed, type)` — **E8 unseen-attack**: one attack type moved entirely to
  test, never seen during tuning (tests generalization to novel attacks);
- `few_label_pool(df, split, frac)` — **E10 few-label**: reveals 1/5/10% of validation attacks
  (+ matching normals) as labeled data; test stays untouched;
- strict mode `drop_val_test_dupes_of_train` — a sensitivity switch that also removes
  val/test traces duplicating train (default off, per the plan).

Experiments repeat over **5 seeds (0–4)**; the report shows mean ± std.

---

## 4. Preprocessing: from raw traces to learning-ready matrices

**Cleaning.** Parse files as integer lists (already verified: 0 corrupted, 0 empty).

**Vocabulary & UNK.** The vocabulary (set of syscall IDs) is fit **on train normal traces
only** (169 of the dataset's 175 IDs survive into a train slice). Any ID not in the vocabulary
is mapped to a reserved **UNK** token. The per-trace **UNK ratio** (fraction of tokens that
were unseen in train) is kept as a feature — it fires in 7 validation and 12 test traces
(small but real, matching the Phase-2 finding that only 1 dataset-level ID is attack-exclusive).

**Representation A — "bag of syscalls" (frequency profile).**
Each trace becomes a vector: *for every syscall, what fraction of the trace was it?*
`rel_freq(s) = count(s in T) / len(T)`, over all vocabulary IDs + one UNK column, plus three
scalar extras: `log1p(length)`, `n_distinct` (how many *different* syscalls), `unk_ratio`.
→ 173 features. Captures *how much* of each behavior, ignores order.
**A_idf** multiplies each column by an **IDF weight** fit on train
(`idf = log((1+N)/(1+df)) + 1`): syscalls that appear in nearly every trace (read, open, …)
are down-weighted, rare syscalls gain importance — because the data has a steep
Zipf-like head (see §5).

**Representation B — n-grams (local order).**
Attacks differ from normal behavior in *which syscall follows which* (e.g., an exploit's
`open→write→…` dance). B counts **contiguous pairs (B2) or triples (B3)** of syscalls, keeps
the **top-1000 n-grams by train frequency** (deterministic tie-breaking), and normalizes by
trace length → 1,000 features each. Sparse (94–95% zeros).

**Representation C — raw sequences.**
The UNK-mapped integer sequences themselves, consumed by the **Markov/n-gram model** (Phase 8)
and optionally the HMM. No vectorization — order is everything here.

**Scaling & reduction (fit on train only).**
- `MaxAbsScaler` (default, sparse-safe): divides each column by its max absolute value → every
  feature lives in [−1, 1] **without destroying sparsity**. `StandardScaler(with_mean=False)`
  is the ablation alternative.
- `VarianceReducer`: `TruncatedSVD` (PCA for sparse matrices) fit on train, keeping the
  smallest number of components that reach a **variance target (90/95/99%)** — an ablation
  switch for the distance-based models.

Everything is wrapped in **scikit-learn `Pipeline` objects** (`src/features.py`), so the exact
same fitted object that produced the experiment matrices is what Phase 12 will serialize with
joblib for the web app — no duplicated logic, no train/test drift.

**Verified:** shapes match the split files on every seed, no NaN/Inf anywhere, A builds in
0.7 s, B in ~3.5 s. Matrices are cached (`data/processed/features_*.npz` + `.meta.json`) so
notebooks and experiments load instantly.

---

## 5. The illustrations — what each one is, how it works, and what ours showed

All figures live in `reports/figures/` (200 dpi, `before_*` / `after_*` naming), generated by
`src/eda.py` and `src/eda_after.py`, and reproduced inside the notebooks.

### 5.1 "Before" figures (Phase 2 — the data as it arrives)

**① Class balance — bar chart** (`before_class_balance.png`)
*What/how:* bars = number of traces per class, and per attack type. *Ours:* 5,205 normal vs
746 attack (**7:1 imbalance**) — the reason we will **never report accuracy** (a model that
always says "normal" scores 87% accuracy and is useless); we report PR-AUC and recall at fixed
false-positive rate instead.

![class balance](figures/before_class_balance.png)

**② Trace length — log-scale histogram + box plot** (`before_length_dist.png`)
*What/how:* a histogram of how many calls each trace has; the x-axis is **logarithmic** because
lengths span 75–4,494 (a linear axis would crush everything into one bar). The box plot
compresses each distribution to median/quartiles. *Ours:* normal median 343 vs attack 290,
distributions overlap heavily → length is only an auxiliary feature. The spike at ≈343 is the
duplicate cluster (see ⑥).

![length](figures/before_length_dist.png)

**③ Top-20 syscalls — bar chart** (`before_top_syscalls.png`)
*What/how:* total occurrence count of each syscall across all traces, mapped to real names via
the i386 table. *Ours:* `read` dominates (389,696 occurrences), then `open, poll, close,
stat64, mmap2, clock_gettime, write, fstat64, futex, socketcall…` — a textbook web/database
server profile, and final proof of the 32-bit platform.

![top syscalls](figures/before_top_syscalls.png)

**④ Rank–frequency (Zipf) plot — log–log line** (`before_zipf.png`)
*What/how:* syscalls sorted by frequency (rank 1 = most frequent), both axes logarithmic. A
straight-ish line means a **power law**: few syscalls do almost all the work. *Ours:* a steep
head — the justification for IDF-style down-weighting in representation A.

![zipf](figures/before_zipf.png)

**⑤ Normal vs. attack-type frequency heatmap** (`before_freq_heatmap.png`)
*What/how:* a **matrix heatmap**: rows = classes (normal + 6 attack types), columns = the top-30
syscalls, cell color = mean relative frequency of that syscall in that class (log color scale,
since frequencies span orders of magnitude). *Ours:* clear per-type fingerprints — `futex`
almost vanishes in Meterpreter/Java_Meterpreter; `exit_group`/`waitpid` vanish in
Adduser/Java_Meterpreter; Java_Meterpreter over-uses `gettimeofday`. This is the figure that
motivates frequency features and the per-attack-type evaluation.

![heatmap](figures/before_freq_heatmap.png)

**⑥ Syscalls unseen in normal data — bar chart** (`before_unseen_syscalls.png`)
*What/how:* per attack type, how many syscall IDs appear *only* in that type's traces and never
in any normal trace. *Ours:* exactly **1** — `rt_sigreturn` (Java_Meterpreter), consistent with
SROP-style payloads. Honest conclusion: the UNK feature is weak here.

![unseen](figures/before_unseen_syscalls.png)

**⑦ Duplicates — overlay bar chart** (`before_duplicates.png`)
*What/how:* total traces vs unique traces per class. *Ours:* 5,205 total vs **3,122 unique**
normals (40% duplicates), 746 vs 732 attacks.

![duplicates](figures/before_duplicates.png)

**⑧ Example traces — line plots** (`before_example_traces.png`)
*What/how:* one normal and one attack trace plotted as *syscall ID vs position* — the raw
shape of a trace. *Ours:* the normal trace shows a clean periodic read/wait loop; the Web_Shell
trace is spikier and lower-diversity. Visually: attacks differ in **local structure**, not raw
IDs → the argument for n-grams and the Markov model.

![examples](figures/before_example_traces.png)

### 5.2 "After" figures (Phase 5 — evidence that preprocessing choices work)

**⑨ Before/after scaling — small-multiples histograms** (`after_scaling_effect.png`)
*What/how:* for four features (`read`, `futex`, `log1p_len`, `unk_ratio`), the raw distribution
and the MaxAbs-scaled one, side by side. *Ours:* shapes identical, only the x-axis rescales —
MaxAbs changes range, never shape. (Also: `unk_ratio` ≈ 0 on train *by construction* — the
feature only becomes informative on val/test, a concrete illustration of train-only fitting.)

![scaling](figures/after_scaling_effect.png)

**⑩ Sparsity — grouped bar chart** (`after_sparsity.png`)
*What/how:* percentage of zeros in each feature matrix per representation and split. *Ours:*
A ≈ 87–89%, B2/B3 ≈ 94–95%, stable across splits → sparse-friendly scalers (MaxAbs) and
sparse-aware SVD are the right tools.

![sparsity](figures/after_sparsity.png)

**⑪ PCA explained-variance curve** (`after_pca_variance.png`)
*What/how:* fit PCA (TruncatedSVD) on the train matrix and plot cumulative explained variance
vs number of components — *how much information do the first k directions keep?* *Ours:*
representation A reaches 95% variance with only **84/173** components; B2 needs **331/1000** →
n-gram space is highly redundant, so SVD before distance-based models (OCSVM/LOF/kNN) is
justified (and will be ablated in E3).

![pca variance](figures/after_pca_variance.png)

**⑫ 2D projections — PCA / t-SNE / UMAP scatter** (`after_projection_class.png`,
`after_projection_attacktype.png`)
*What/how:* the 173-dimensional feature space squashed to 2D for human eyes, three ways:
- **PCA** keeps the directions of maximum *global* variance (linear, fast, faithful to large-scale structure);
- **t-SNE** optimizes local neighborhoods (points that are close in high-D stay close in 2D) — reveals cluster structure, axes are meaningless;
- **UMAP** similar goal, faster and usually better at preserving global layout.
  (t-SNE/UMAP run on a 30-component PCA pre-reduction — standard practice — with fixed seeds.)
*Ours:* separation is **real but partial**: Hydra_SSH forms the most distinct clusters,
Meterpreter/Java_Meterpreter form small islands, while Adduser, Web_Shell and Hydra_FTP embed
inside normal regions. Expectation to carry into Phase 7: good-but-not-perfect AUC, and
per-attack-type analysis (E8) is essential.

![projections attacktype](figures/after_projection_attacktype.png)

**⑬ Nearest-neighbor distances — overlaid histograms** (`after_nn_distances.png`)
*What/how:* in the SVD-95% reduced space, for every test trace compute the distance to its
1st (and 5th) nearest **train-normal** trace; plot the distributions for test normals vs test
attacks. This is a *preview of the kNN-distance anomaly detector* before building it. *Ours:*
median 1-NN distance **0.061 (normal) vs 0.345 (attack) — a 5.7× gap** — but both histograms
overlap near zero, so distance/density detectors will work and **threshold choice (E6) decides
the false-alarm rate**.

![nn distances](figures/after_nn_distances.png)

**⑭ Transition-probability heatmap** (`after_transition_heatmap.png`)
*What/how:* the **order-1 Markov matrix** estimated on train-normal traces: rows = current
syscall, columns = next syscall, cell = `P(next | current)` estimated from transition counts
(top-15 syscalls). *Ours:* strongly **diagonal/loop structure** — `ioctl→ioctl` = 1.0,
`write→write`, `futex→futex`, `access→open`, `stat64→open`, `fstat64→write`, `poll→poll` —
normal behavior is a web of deterministic little loops. The Phase-8 Markov model scores new
traces by how badly they violate exactly these probabilities.

![transitions](figures/after_transition_heatmap.png)

---

## 6. Consolidated findings (the "observations" list)

1. **Class imbalance ≈ 7:1** → report PR-AUC + recall at fixed FPR, never accuracy.
2. **Length distributions overlap** → length is an auxiliary feature only.
3. **40% of normals are exact duplicates** → dedupe train before splitting (done).
4. **Vocabulary is small and closed** (175 ids) → frequency features are cheap and complete.
5. **Only 1 attack-exclusive syscall** (`rt_sigreturn`, Java_Meterpreter) → UNK feature weak.
6. **Attack types have distinct frequency fingerprints** → per-type evaluation possible and needed.
7. **Steep Zipf head** → IDF down-weighting justified.
8. **Syscall ids follow the 32-bit i386 table** (verified; mirror's list was the wrong platform).
9. **MaxAbs preserves shape; sparsity stable** across representations and splits.
10. **PCA compresses hard** (A: 84/173 for 95%) → SVD ablation (E3) justified.
11. **Separation real but partial** in 2D → expect strong-but-not-perfect AUC; E8 critical.
12. **5.7× median 1-NN distance gap** but overlap near zero → thresholds (E6) decide FPR.
13. **Normal behavior = deterministic loops** → Markov model (Phase 8) has structure to exploit.

---

## 7. Cheat sheet of verified numbers

| Quantity | Value |
|---|---|
| ADFA-LD traces | 5,951 = 5,205 normal + 746 attack |
| Attack types | Adduser 91 · Hydra_FTP 162 · Hydra_SSH 176 · Java_Meterpreter 124 · Meterpreter 75 · Web_Shell 118 |
| Lengths | 75–4,494; median normal 343, attack 290 |
| Vocabulary | 175 ids (174 in normals); platform = 32-bit i386 |
| Attack-only syscall | `rt_sigreturn` (173), Java_Meterpreter only |
| Duplicates | normal 2,083 repeat copies (3,122 unique); attack 14 (732 unique) |
| Split (each of 5 seeds) | train ~2,000 unique normal / val 1,041+223 / test 1,041+523 |
| Features | A & A_idf 173 · B2 & B3 1,000 · C sequences |
| Train UNK coverage | 169/175 ids in train; UNK fires in 7 val + 12 test traces |
| PCA (95% var) | A: 84 components · B2: 331 components |
| Median 1-NN dist (SVD-95) | normal 0.061 · attack 0.345 |
| HDFS subsample | 66,838 blocks (50k normal + all 16,838 anomalies); median 19 events; 88% dupes |

---

## 8. Reproducibility

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.data adfa     # parse ADFA-LD -> data/processed/adfa_traces.pkl
python -m src.data hdfs     # parse HDFS subsample -> data/processed/hdfs_traces.pkl
python -m src.data splits   # build seed_0..4.json + reports/split_sizes.md
jupyter nbconvert --to notebook --execute notebooks/01_eda_before.ipynb
jupyter nbconvert --to notebook --execute notebooks/02_preprocessing.ipynb
```

Environment: Python 3.12.3 · numpy 2.5.4 · pandas 3.1.1 · scikit-learn 1.9.1 · scipy 1.18.1 ·
matplotlib 3.11.2 · seaborn 0.13.2 · umap-learn 0.5.12 · streamlit 1.67.0 · hmmlearn 0.3.3
(unpinned until the first full pipeline run; versions recorded in `reports/results.csv` config later).

Git history: `74179c5` Phase 0 → `dc0de62` Phase 1 (ADFA-LD) → `9793b65` Phase 2 →
`9f59996` Phase 3 + HDFS → `3ed286c` Phase 4 → `7aa50a1` Phase 5.

---

## 9. What comes next

| Phase | Deliverable |
|---|---|
| 6 | Evaluation framework: metrics (ROC/PR-AUC, recall@FPR), threshold strategies, `run_experiment()` → `reports/results.csv` |
| 7 | First leaderboard: Isolation Forest, OCSVM, LOF, kNN, PCA-reconstruction, GMM (E1–E3) |
| 8 | Markov / n-gram sequence models (E4–E5) |
| 9–11 | Ablations & thresholds (E6–E8), semi-supervised E10, HDFS generalization E9 |
| 12–14 | Model selection + single test pass, explainability, Streamlit app |
| 15–17 | Report, slides, demo, submission |
