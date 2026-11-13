# src/config.py
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_ADFA = ROOT / "data" / "raw" / "ADFA-LD"
PROCESSED = ROOT / "data" / "processed"
SPLITS_DIR = PROCESSED / "splits"
FIGURES = ROOT / "reports" / "figures"
RESULTS_CSV = ROOT / "reports" / "results.csv"

SEEDS = [0, 1, 2, 3, 4]

RESULTS_COLUMNS = [
    "exp_id", "dataset", "seed", "model", "representation", "preprocessing",
    "hyperparams_json", "threshold_strategy", "roc_auc", "pr_auc", "precision",
    "recall", "f1", "fpr", "recall_at_1fpr", "recall_at_5fpr",
    "train_time_s", "infer_ms_per_trace", "notes",
]