# TraceGuard

**Anomaly detection in system-call traces with classical ML.**
TraceGuard learns what *normal* software behavior looks like from syscall sequences, then flags traces that deviate from it: one-class models trained on normal data only, unsupervised baselines, a sequence-aware n-gram/Markov model, and a few-label semi-supervised setup (self-training / label spreading). The best model is served in a web app that scores a user-provided trace with an anomaly score, a verdict, and its most suspicious segments.

- ML Mini Project — ESI-SBA (Dr. N. Dif)
- Scope decision: **classical ML only**, no deep learning, CPU-only.
- Working documents: [`SentiCode_mini_project_plan.md`](SentiCode_mini_project_plan.md) (full plan) and [`SentiCode_project_phases.md`](SentiCode_project_phases.md) (phase-by-phase checklist, phases 0–17).

## Repository structure

```
TraceGuard/
├── README.md
├── requirements.txt
├── data/               # raw/ (never committed), processed/, splits/, demo_samples/
├── notebooks/          # numbered, each runs top-to-bottom
├── src/                # data.py, features.py, models.py, scoring.py, metrics.py
├── models/             # saved pipelines + config.json (binaries not committed)
├── app/                # app.py (Streamlit)
├── reports/            # figures/, results.csv, report.pdf, slides.pptx
└── docs/               # drafts (e.g., email to Dr. Dif)
```

## Setup (each team member)

```bash
# 1. Clone the repo (after the GitHub remote is added)
git clone <repo-url> && cd TraceGuard

# 2. Create the shared environment (Python 3.10+)
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Sanity check
python -c "import sklearn; print(sklearn.__version__)"

# 5. Notebooks
jupyter notebook
```

## Conventions (agreed, Phase 0)

- **Random seeds:** `[0, 1, 2, 3, 4]` — every repeated experiment reports mean ± std across these 5 seeds.
- **Results:** all experiments append one row per run to `reports/results.csv` (`src/` logging function, never edited by hand). Report plots/tables are generated from it.
- **Model convention (Phase 6):** every model = `fit(X, tokens)` + `score(X, tokens) -> scores` with **higher = more anomalous**; register in `MODEL_REGISTRY` (`src/scoring.py`) and it runs via `run_experiment(config)` automatically. Framework self-test: `python -m src.scoring` (random scorer must give ROC-AUC ≈ 0.5).
- **Thresholds:** always chosen on validation — `val_q95` (default), `val_q99`, `val_best_f1`, or `train_q95`; test is evaluated once per final model in Phase 12.
- **Notebook naming:** numbered by phase order — `01_eda_before.ipynb`, `02_preprocessing.ipynb`, `03_oneclass_models.ipynb`, `04_sequence_models.ipynb`, `05_semi_supervised.ipynb`, `06_evaluation_selection.ipynb`, `07_hdfs_generalization.ipynb`.
- **Branches:** `main` stays runnable; work per member in `team-<letter>/<topic>`; merge via PR after another member runs it; never rebase shared history.
- **Leakage rules (non-negotiable, from the plan):**
  1. Fit vocabularies, scalers, SVD/PCA, and models on **train only**.
  2. Tune hyperparameters and thresholds on **validation only**; touch the test set once per final model.
  3. Report PR-AUC and recall at fixed FPR, never accuracy alone.
  4. Keep representation/model/threshold choices in config, not in code.
- **Data:** raw datasets live in `data/raw/` and are never committed; source URL + license go in `data/README.md`.

## Team split (owners A/B/C/D per the plan)

| Owner | Responsibility |
|---|---|
| A | Data loading, EDA (before/after), splitting protocol, HDFS preprocessing |
| B | Feature engineering (freq/n-gram), one-class models (IF, OCSVM, LOF, kNN, PCA, GMM), ablations |
| C | Sequence models (Markov/HMM), semi-supervised experiments, data-size & unseen-attack studies |
| D | Evaluation framework, report assembly, slides, Moodle submission |

Everyone contributes to app integration and the final presentation. Weekly sync: 15–20 min.

## App (later phases)

```bash
streamlit run app/app.py
```
