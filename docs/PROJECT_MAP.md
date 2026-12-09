# TraceGuard project map

This guide is a code-navigation aid. It describes how the existing pieces fit
together; it does not change how the project runs. For the project overview,
setup, model results, and reproducibility commands, start with the
[root README](../README.md). For the full technical explanation, see the
[complete project guide](TraceGuard_Complete_Guide.md).
For focused guides, see [app architecture](APP_ARCHITECTURE.md) and
[experiment workflow](EXPERIMENT_WORKFLOW.md).

## The project in one view

TraceGuard learns patterns in normal system-call traces and assigns an anomaly
score to a new trace. The repository has two related paths:

1. **Using the demo app:** a trace is parsed and validated, scored by a frozen
   model bundle, then displayed with a verdict and explanation.
2. **Reproducing the research:** data is loaded and split, features and models
   are evaluated, and experiment results and figures are written to `reports/`.

The app uses the already-frozen bundles in `models/`; it does not train a model
when it starts.

## Where to look

| If you want to understand... | Start here | What it contains |
|---|---|---|
| The user interface | [`app/streamlit_app.py`](../app/streamlit_app.py) | Streamlit pages and rendering for trace analysis, batch scoring, and validation |
| The app's shared operations | [`app/core.py`](../app/core.py) | Input parsing, scoring calls, batch helpers, demo traces, and consistency checks |
| How a trace gets explained | [`src/explain.py`](../src/explain.py) | Loads a model bundle and produces scores, suspicious segments, and readable syscall names |
| How traces become model inputs | [`src/features.py`](../src/features.py) | Training-fitted representations, scaling, and dimensionality reduction |
| Available detectors | [`src/models.py`](../src/models.py) | Scoring interfaces and model implementations, including Markov and kNN |
| Data loading and evaluation splits | [`src/data.py`](../src/data.py) | Dataset parsing, duplicate-aware splits, and split checks |
| Experiment execution and logging | [`src/scoring.py`](../src/scoring.py) | Shared experiment runner, parameter selection, and result logging |
| Model evaluation | [`src/metrics.py`](../src/metrics.py) | Metrics and threshold-selection helpers |
| Frozen app models | [`models/`](../models/) | Serialized champion and runner-up bundles plus their configuration |
| Dataset sources and terms | [`data/README.md`](../data/README.md) | Dataset provenance, verification notes, and citation information |
| Project results and presentation | [`reports/`](../reports/) and [`presentation/`](../presentation/) | Experiment outputs, report, figures, and presentation |

## App scoring path

```text
app/streamlit_app.py
        │ collects input and renders results
        ▼
app/core.py
        │ parses tokens and calls the explanation layer
        ▼
src/explain.py
        │ loads and applies the frozen model bundle
        ▼
models/final_pipeline.joblib
        │
        └── score, threshold decision, and transition-level explanation
```

`app/core.py` is the shared boundary between the UI and scoring functions. This
keeps the Streamlit page focused on presentation and lets validation use the
same app-side path. The champion bundle and its settings are stored under
`models/`; `models/final_config.json` records the selected configuration and
metrics.

## Research and experiment path

```text
data/raw/ (local dataset files; not committed)
        ▼
src/data.py ──► data/processed/ (generated caches and frozen split descriptions)
        ▼
src/features.py ──► training, validation, and test feature sets
        ▼
src/models.py + src/scoring.py + src/metrics.py
        ▼
src/phase7.py … src/phase12.py and src/improvement.py
        ├──► reports/results.csv and other report artefacts
        └──► models/ (selected serving bundles)
```

The numbered `src/phase*.py` modules are experiment stages, not separate app
entry points. The visualization modules (for example `src/leaderboard.py` and
`src/finalviz.py`) create figures from experiment results. The notebooks under
`notebooks/` provide a guided, interactive view of the analysis.

## Experiment stages

The stage numbers reflect the project's original workflow. They are useful
navigation labels; the served app does not run these stages.

| Stage | Code | Purpose |
|---|---|---|
| 1-3 | [`src/data.py`](../src/data.py) | Load traces, prepare datasets, and create checked train/validation/test splits |
| 2, 5 | [`src/eda.py`](../src/eda.py), [`src/eda_after.py`](../src/eda_after.py) | Explore the original traces and the transformed feature data |
| 4 | [`src/features.py`](../src/features.py) | Build input representations and fit preprocessing on training data |
| 6 | [`src/scoring.py`](../src/scoring.py), [`src/metrics.py`](../src/metrics.py) | Run shared experiments, select thresholds, and calculate evaluation metrics |
| 7 | [`src/phase7.py`](../src/phase7.py) | Compare one-class detectors and feature configurations |
| 8 | [`src/phase8.py`](../src/phase8.py) | Study sequence models, including Markov models |
| 9 | [`src/phase9.py`](../src/phase9.py) | Study thresholds, training-set size, and held-out attack types |
| 10 | [`src/phase10.py`](../src/phase10.py) | Evaluate few-label semi-supervised approaches |
| 11 | [`src/phase11.py`](../src/phase11.py) | Test generalization on HDFS log-event sequences |
| 12 | [`src/phase12.py`](../src/phase12.py) | Apply the selection rubric, run the final test, and save selected bundles |
| 13 | [`src/explain.py`](../src/explain.py) | Explain individual predictions and suspicious sequence segments |
| 14 | [`src/improvement.py`](../src/improvement.py) | Re-tune selected models using the documented improvement cycle |

Related visualization modules have names such as `leaderboard.py`, `seqviz.py`,
and `finalviz.py`. They generate plots and summaries for experiment results;
they are not required to score a trace in the app.

## Important terms

- **Trace:** an ordered sequence of integer system-call ids (or, for HDFS,
  integer log-event ids).
- **Representation:** the form in which a trace is presented to a model.
  Some models use sequence order directly; others use vectors such as syscall
  frequencies or n-gram counts.
- **Train / validation / test:** training data fits model components;
  validation data supports model and threshold selection; test data measures
  the selected approach. The experiment workflow is designed to avoid fitting
  preprocessing on validation or test data.
- **Score:** a continuous measure of how unusual a trace is. A score is not
  itself a probability.
- **Threshold and verdict:** the threshold turns a score into a normal/alert
  decision. Changing the app's threshold changes the verdict, not the trace's
  underlying score.
- **Frozen bundle:** a saved, fitted model artifact used for inference. The
  app loads these bundles instead of repeating model training.

## Following one prediction

For a single pasted or uploaded trace, the code path can be read in this order:

1. The UI in `app/streamlit_app.py` gathers the input and asks the backend to
   analyze it.
2. `app/core.py` parses the text into integer tokens and reports invalid input
   as a user-facing parse error.
3. `src/explain.py` applies the loaded model bundle and prepares a structured
   result containing a score, verdict, and explanation details.
4. The UI renders the result, including plots and syscall names. Batch scoring
   reuses the backend rather than defining a separate model.

For validation of this path, `app/make_validation.py` builds validation
artefacts, while the app's Validation tab compares app-side results with
reference bundle scores. Those artefacts are under `reports/`.

Raw datasets are not included in the repository. Consult `data/README.md` for
sources and setup context before running the full research pipeline. The demo
app can be run with the committed model bundles and sample traces.

## A suggested reading order

1. Read the root README for setup and a concise project overview.
2. Trace the app path through `app/streamlit_app.py`, `app/core.py`, and
   `src/explain.py`.
3. Read `src/models.py` for detector behavior, then `src/features.py` for the
   vector representations used by the non-sequence detectors.
4. Read `src/data.py` and `src/scoring.py` to understand how experiments are
   prepared and evaluated.
5. Use the complete project guide and `reports/` artefacts for the methodology,
   results, and limitations.
