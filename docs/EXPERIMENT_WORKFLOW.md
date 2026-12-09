# TraceGuard experiment workflow

This guide explains how the research-side code and artefacts relate. It is
separate from the demo app: the app loads frozen model bundles, while this
workflow prepares data and evaluates models. For dataset sources and
verification details, see [`data/README.md`](../data/README.md).

## Workflow at a glance

```text
Raw dataset files
    ▼
src/data.py
  parse traces, assign labels, create reproducible splits
    ▼
src/features.py
  build representations and fit preprocessing on training data
    ▼
src/models.py + src/scoring.py + src/metrics.py
  fit detectors, choose thresholds, calculate metrics
    ▼
src/phase*.py
  run experiment groups and model-selection steps
    ├──► reports/  experiment logs, tables, and figures
    └──► models/   selected frozen bundles for app inference
```

## Main stages

1. **Prepare the data.** `src/data.py` reads the trace datasets, creates the
   common trace table, removes duplicate sequences from training where
   required, and writes split descriptions.
2. **Prepare model inputs.** `src/features.py` creates representations such as
   syscall-frequency vectors, n-gram vectors, or sequences. Vocabulary,
   scaling, and dimensionality reduction are fitted using training data.
3. **Run experiments.** `src/scoring.py` provides shared experiment and result
   logging helpers. `src/models.py` contains detectors, and `src/metrics.py`
   evaluates scores and threshold strategies.
4. **Compare and select.** The stage modules under `src/phase*.py` run the
   model and ablation experiments. `src/phase12.py` applies the documented
   selection process and saves selected bundles. `src/improvement.py` contains
   the later improvement cycle.
5. **Use the selected models.** The app loads bundles from `models/` and
   scores new traces without rerunning the research workflow.

## Train, validation, and test roles

- **Training** data fits model parameters and preprocessing components.
- **Validation** data supports model comparison and threshold selection.
- **Test** data is used to report the selected model's final evaluation.

Keep these roles distinct when adding experiments. In particular, do not fit a
vocabulary, scaler, reducer, or model using validation or test rows. The
project's split and feature helpers are designed to preserve this separation.

## Useful commands

Run these from the repository root, after installing the dependencies listed
in the README:

```bash
# Build the local data caches and split artefacts
python -m src.data all

# Run the full experiment pipeline documented by the project
python -m src.phase12

# Run the later model-improvement cycle
python -m src.improvement bench
python -m src.improvement save
```

The raw ADFA-LD dataset is not committed. Read `data/README.md` for source,
folder-layout, and terms information before preparing it locally. Some
experiment stages write or update files under `reports/` and `models/`; review
the command's documentation and output before rerunning a stage.

## Artefact locations

| Location | Role |
|---|---|
| `data/raw/` | Local source data; not committed |
| `data/processed/` | Generated caches, metadata, and split descriptions |
| `reports/results.csv` | Logged experiment results |
| `reports/figures/` | Plots generated from analyses and experiments |
| `models/` | Frozen selected bundles and model configuration |
| `notebooks/` | Interactive analysis notebooks |

The `reports/` folder also contains published project reports and validation
artefacts. Not every file there is a transient experiment output.
