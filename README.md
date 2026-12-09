# TraceGuard

**Anomaly detection in system-call traces with classical ML.**
TraceGuard learns what *normal* software behavior looks like from syscall
sequences, then flags traces that deviate from it. The best model — an order-8
Markov chain with interpolated smoothing — is served in a web app that scores a
user-provided trace, shows the decision against a movable threshold, and explains
which transitions look unusual.

- ML Mini Project — ESI-SBA (Dr. N. Dif)
- **Team:** Aymen Guerrouf · Bouziane Taha Yassine · Yahiaoui Abdelhadi · Derradji Chiheb Eddine · Zehraoui Abdel Malek
- Scope: **classical ML only**, no deep learning, CPU-only
- Repository: <https://github.com/Aymen-Guerrouf/TraceGuard-final>
- Final report: [`reports/TraceGuard_Report.pdf`](reports/TraceGuard_Report.pdf) (36 pages)
- Live app: <https://traceguard-final-z3su4pcffbbhyj3rgyiwdf.streamlit.app/>
- App source: `app/streamlit_app.py`

![TraceGuard app — analyzing a held-out normal trace](docs/app_home.png)

## Deliverables

| Deliverable | Path |
|---|---|
| Final report (36 pages, figures 1–18, formula appendix) | `reports/TraceGuard_Report.pdf` |
| Editable report source | `reports/TraceGuard_Report.html` |
| 20-slide presentation (self-contained HTML + PDF) | `presentation/TraceGuard_Presentation.html`, `presentation/TraceGuard_Presentation.pdf` |
| Streamlit demo app | `app/streamlit_app.py` |
| Shared app backend (scoring, parsing, batch, validation) | `app/core.py` |
| Frozen champion bundle (Markov) | `models/final_pipeline.joblib` |
| Frozen runner-up bundle (kNN) | `models/runnerup_pipeline.joblib` |
| Frozen configuration + metrics | `models/final_config.json` |
| Demo traces (one normal + each attack type) | `data/demo_samples/` |
| 20-trace reproducibility test | `reports/app_consistency.csv` |
| Validation summary + latency | `reports/app_validation.json` |
| Improvement cycle (before/after, 5 seeds) | `reports/improvement_cycle.csv`, `reports/improvement_summary.md` |
| Full experiment log (759 rows: 756 + 3 official-split sanity) | `reports/results.csv` |
| Official-split sanity check | `reports/official_sanity.py`, `reports/official_sanity.csv` |
| Technical companion — data, preprocessing, algorithms, experiments, defence Q&A | `docs/TraceGuard_Complete_Guide.md` |

## Quick start

```bash
git clone https://github.com/Aymen-Guerrouf/TraceGuard-final.git
cd TraceGuard-final

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

streamlit run app/streamlit_app.py
```

Open <http://localhost:8501>. The two frozen bundles are committed, so no
training step is needed to run the app.

For notebooks and the full experiment pipeline, install the extra packages:

```bash
pip install -r requirements-dev.txt
jupyter notebook
```

## What the app does

### Analyze a trace

Three input paths:

- **Demo trace** — one held-out normal trace and one held-out trace per attack
  type (Adduser, Hydra FTP, Hydra SSH, Java Meterpreter, Meterpreter, Web shell).
  The true label and the frozen score are shown next to the picker.
- **Paste** — syscall ids separated by spaces, commas or newlines.
- **Upload** — a `.txt` trace.

Input validation rejects empty input, non-integers and negative ids; it warns on
traces shorter than 10 syscalls and on ids never seen in training (scored with
smoothing). Outputs:

- anomaly score (mean surprisal), verdict, trace length and request latency;
- a threshold slider (the score never moves, only the decision line);
- a per-transition surprisal plot with the training q95 line and the top
  suspicious segments shaded;
- the top surprising transitions, with syscall names;
- an optional **champion vs runner-up** comparison (the two scores use different
  scales, so compare verdicts, not raw values);
- a JSON download of the full result.

### Batch scoring

Upload a CSV with `trace_id` and `trace` columns, or several `.txt` traces. A
template CSV containing the seven demo traces is available in the app. Results
include score, verdict, runner-up score (optional), top transition and latency,
and can be downloaded as CSV.

### Validation

The **Validation** tab scores 10 held-out normals and 10 held-out attacks (all
six attack types represented) through the app path and compares them with the
frozen bundle path. The 20 traces and their reference scores are stored in
`reports/app_consistency_cases.json`, so the check runs on the deployed app
without shipping the full ADFA pickle.

Latest result (2026-12-05):

| Check | Result |
|---|---|
| Max absolute score difference (app vs frozen bundle) | **0.0** |
| Verdict agreement at the frozen threshold | **20/20** |
| Coverage | 10 normal + 10 attack, 6/6 attack types |
| Median scoring latency | **2.16 ms** per trace (351 syscalls, 50 runs) |
| p95 latency | **3.18 ms** |

These 20 traces test reproducibility, not recall: the sample is fixed and small,
so the detection counts on it are not an estimate of test performance. See the
model card below for the held-out test metrics.

## Deployment

### Streamlit Community Cloud (free path)

1. Push this repository to GitHub (public, or private with the Streamlit GitHub
   app authorized).
2. Open <https://share.streamlit.io>, choose **Create app**, select the repo and
   branch `main`, and set the main file to `app/streamlit_app.py`.
3. Deploy. `requirements.txt` is already minimal and pinned to the environment
   that froze the bundles.

**Live app:** <https://traceguard-final-z3su4pcffbbhyj3rgyiwdf.streamlit.app>

### Hugging Face Spaces (Docker staging included)

`deploy/hf_space/` contains a Docker Space configuration and
`deploy/build_space.sh` stages the minimal upload (29 files, 8.8 MB):

```bash
./deploy/build_space.sh
hf repos create <user>/TraceGuard --repo-type space --sdk docker --public
hf upload <user>/TraceGuard /tmp/traceguard_space --repo-type space
```

As of November 2026, Hugging Face requires a PRO subscription to host Docker or
Gradio Spaces on free CPU; the static SDK cannot run the model. The staging is
kept so the Space can be created immediately on a PRO account.

### Local fallback

The app is fully functional offline:

```bash
streamlit run app/streamlit_app.py
# or, without the UI entry point:
python -m app.make_validation     # rebuild the 20-trace check + latency
python -m src.explain demo        # CLI: TP/FN/FP explanations
```

## Model card

Champion and runner-up are selected on validation only; the test set is touched
once. Full metrics: `models/final_config.json`, `reports/results.csv`.

| | Champion — Markov | Runner-up — kNN |
|---|---|---|
| Representation | raw UNK-mapped sequences (C) | relative frequencies + SVD 95% (A) |
| Hyperparameters | order 8, α=1.0, interpolated smoothing, mean aggregation | k=1, cosine distance |
| Threshold | 3.3841 (`val_q95`) | 0.04843 (`val_q95`) |
| Test PR-AUC (seed 0) | 0.776 | 0.717 |
| Test ROC-AUC (seed 0) | 0.879 | 0.862 |
| Precision / recall | 0.801 / 0.392 | 0.755 / 0.354 |
| FPR | 4.90% | 5.76% |
| Bundle size | 28.6 MB | 1.5 MB |

Across seeds 0–4, the improved champion's headline test result is PR-AUC
**0.767 ± 0.022** and ROC-AUC **0.877 ± 0.009**, with precision **0.804**, recall
**0.363 ± 0.028** and FPR **4.5%** at the frozen threshold. The ranking improved;
the fixed q95 operating point gives up about 0.8 points of recall.

## Improvement cycle (Phase 14)

We re-tuned the three strongest detectors on validation only, seeds 0–4, then
opened the test set once after freezing both configs. The full log is in
[`reports/improvement_cycle.csv`](reports/improvement_cycle.csv); the readable
table is [`reports/improvement_summary.md`](reports/improvement_summary.md).

| Model | Change | Validation PR-AUC (mean ± SD) | Test PR-AUC (mean seeds 0–4) | Served? |
|---|---|---|---|---|
| **Markov** | order 5→8, α 0.01→1.0, interpolation | 0.576 ± 0.021 → **0.595 ± 0.028** (+0.019, 5/5 seeds) | 0.754 → **0.767** (+0.013, 5/5 seeds) | **Yes** |
| kNN | SVD 95%→96% | 0.558 ± 0.031 → **0.562 ± 0.030** (+0.004, 5/5) | 0.735 → 0.734 (−0.0002, 3/5) | No — kept baseline |
| PCA | normalised reconstruction residual | 0.521 ± 0.021 → **0.534 ± 0.021** (+0.013, 4/5) | 0.719 → 0.717 (−0.002, 1/5) | Study only |

The honest read: only Markov's gain transferred to the untouched test set. kNN
was already at its ceiling (k=1 cosine is hard to beat), and PCA's residual
whitening improved validation ranking but not test ranking. We did not re-tune on
test to manufacture a win. The refrozen champion is the order-8 interpolated
model; the runner-up stays on its original, test-validated kNN config.

The accuracy is not free: the champion bundle grows from 7.1 MB to 28.6 MB and
median inference from 0.96 ms to 2.16 ms. An order-6 interpolated model is a
smaller fallback (12 MB) that still gains about +0.014 validation PR-AUC.

## How scoring works

The champion learns `P(next syscall | previous 8 syscalls)` from **normal
training traces only**, with hierarchical interpolation: an order-8 estimate is
mixed with order-7 … order-1 and the unigram prior, so a rare full context is
pulled toward shorter, better-estimated contexts instead of falling back to a
flat distribution. Every transition in a new trace gets a surprisal `−log P`; the
trace score is the mean surprisal over all transitions. The threshold is the 95th
percentile of validation-normal scores, which targets a 5% false-positive rate by
construction.

The runner-up turns a trace into a relative-frequency vector over the training
vocabulary (plus an UNK column), scales it, reduces it with SVD to 95% variance,
and scores the cosine distance to its nearest normal training trace.

The app calls `src/explain.py`, which calls the frozen `src/models.py` scorer —
there is no second implementation of the model in the UI.

## Reproducing the reported results

```bash
# Data (raw ADFA-LD is not committed; see data/README.md for sources)
python -m src.data all

# Full experiment log (writes reports/results.csv, 756 experiment rows)
python -m src.phase12

# Official-split sanity check (appends 3 rows, seed -1)
PYTHONPATH=. python reports/official_sanity.py

# Improvement cycle (validation-only selection, then one test pass)
PYTHONPATH=. python -m src.improvement bench   # writes the before/after log
PYTHONPATH=. python -m src.improvement save    # refreezes the served bundles

# App artefacts
python -m app.make_demo_samples
python -m app.make_validation

# Report PDF (Chrome headless)
google-chrome --headless --disable-gpu --no-pdf-header-footer \
  --print-to-pdf=reports/TraceGuard_Report.pdf \
  file://$PWD/reports/TraceGuard_Report.html
```

Splits are frozen in `data/processed/splits/seed_{0..4}.json`; all fitting,
scaling, SVD and threshold selection happen on train/validation only. Raw data
lives in `data/raw/` and is never committed.

## Repository layout

```
TraceGuard-final/
├── app/                  # Streamlit UI, shared backend, demo/validation builders
├── src/                  # data, features, models, scoring, explainability, phases
├── models/               # frozen serving bundles + final_config.json
├── data/                 # demo_samples/, syscall names, splits (raw data ignored)
├── reports/              # 36-page report, figures, results.csv, app validation, improvement log
├── presentation/         # self-contained 20-slide HTML deck + PDF
├── deploy/               # Hugging Face Space staging + Dockerfile
├── docs/                 # app screenshot
├── notebooks/            # numbered analysis notebooks
└── requirements*.txt
```

The historical working documents are kept at
[`SentiCode_mini_project_plan.md`](SentiCode_mini_project_plan.md) and
[`SentiCode_project_phases.md`](SentiCode_project_phases.md).

For a code-oriented guide to the app and experiment pipelines, see the
[TraceGuard project map](docs/PROJECT_MAP.md).

More detailed guides:

- [App architecture and request flow](docs/APP_ARCHITECTURE.md)
- [Data and experiment workflow](docs/EXPERIMENT_WORKFLOW.md)

## Team & links

- **Aymen Guerrouf**
- **Bouziane Taha Yassine**
- **Yahiaoui Abdelhadi**
- **Derradji Chiheb Eddine**
- **Zehraoui Abdel Malek**

- Live app: <https://traceguard-final-z3su4pcffbbhyj3rgyiwdf.streamlit.app/>
- Repository: <https://github.com/Aymen-Guerrouf/TraceGuard-final>

## Limits

- ADFA-LD is a simulated lab dataset; absolute scores will shift on real hosts.
- At the frozen threshold the test recall is about 36% with a 4.5% false-positive
  rate: TraceGuard is a triage signal, not an autonomous blocklist.
- Mean aggregation dilutes localized attacks in very long traces (the report
  shows this on the longest false negatives).
- Very short traces (<10 syscalls) are unstable, and unseen syscall ids are
  smoothed rather than treated as automatically malicious.
- The kNN runner-up is a second opinion on a different scale; it is not a
  calibrated probability.

## Data and citation

ADFA-LD (UNSW Canberra): 5,205 normal and 746 attack traces, six attack
families. Sources, license notes and verification are in
[`data/README.md`](data/README.md). If you use this project, cite Creech & Hu
(2013; 2013) as listed there.
