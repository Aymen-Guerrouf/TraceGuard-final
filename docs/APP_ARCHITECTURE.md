# TraceGuard app architecture

This note follows one input through the demo application. It documents the
existing structure; it does not introduce or change application behavior.
For setup and an overview of the available app features, see the
[root README](../README.md).

## Main components

| Component | Responsibility |
|---|---|
| [`app/streamlit_app.py`](../app/streamlit_app.py) | Streamlit entry point, input controls, and rendering |
| [`app/core.py`](../app/core.py) | Shared parsing, analysis, batch, demo, and validation functions |
| [`src/explain.py`](../src/explain.py) | Loads the selected bundle and builds structured score explanations |
| [`models/final_pipeline.joblib`](../models/final_pipeline.joblib) | Frozen champion bundle used for the primary score |
| [`models/runnerup_pipeline.joblib`](../models/runnerup_pipeline.joblib) | Frozen kNN bundle used for the optional comparison |
| [`models/final_config.json`](../models/final_config.json) | Selected model configuration and recorded metrics |
| [`data/syscall_names_i386.json`](../data/syscall_names_i386.json) | Tracked syscall-id-to-name mapping used in explanations |

## Request path

```text
Browser input
    │ demo / pasted text / uploaded trace / batch file
    ▼
app/streamlit_app.py
    │ sends analysis requests to shared app functions
    ▼
app/core.py
    │ parses and validates input, loads bundles on demand
    ▼
src/explain.py
    │ scores tokens and assembles explanation details
    ▼
Structured result
    │ score, threshold decision, transitions, suspicious segments
    ▼
app/streamlit_app.py
      renders summary, plots, tables, and downloads
```

The UI and backend are deliberately separate: page code displays values, while
shared operations live in `app/core.py`. The explanation layer is shared with
the command-line tools, so the app does not define a separate copy of the
scoring algorithm.

## Inputs and outputs

- **Demo trace:** selected from the manifest and sample traces under
  `data/demo_samples/`.
- **Pasted or uploaded trace:** parsed as integer syscall ids. Invalid input is
  reported as a parse error; short traces and unseen syscall ids can produce
  warnings.
- **Batch input:** either a CSV with `trace_id` and `trace` columns or multiple
  text traces. The backend returns a row of results for each trace.

An analysis result contains a continuous anomaly score and a verdict based on a
threshold. It also contains explanation data used by the UI, including
transition surprisal and suspicious segments. The optional runner-up score is
on a different scale, so its raw value should not be compared directly with the
champion score.

## Model loading and validation

The app loads frozen bundles from `models/`; it does not need the raw research
dataset or a training run to score its committed demo examples. The shared
backend caches the bundles after loading them in a process.

The Validation tab checks reproducibility against stored reference cases.
`app/make_validation.py` builds validation artefacts, and the outputs are stored
in `reports/`. This check tests that the app and bundle paths agree; it is not
a replacement for evaluating detection performance on a test set.

## Where to start when exploring

1. Read the page setup and tab structure in `app/streamlit_app.py`.
2. Follow its analysis calls into `app/core.py`.
3. Follow the explanation call into `src/explain.py`.
4. Inspect the bundle configuration in `models/final_config.json` and the
   model implementations in `src/models.py`.
