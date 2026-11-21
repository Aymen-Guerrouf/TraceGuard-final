import pandas as pd

from src.config import SEEDS
from src.experiment import run_experiment
from src.results import load_results

BASELINES = [
    ("random", "A", {}, "baseline; direction fixed in advance"),
    ("length", "A", {}, "baseline; direction fixed in advance"),
    ("neg_n_distinct", "A", {}, "baseline; direction chosen after EDA"),
    ("unseen_ngram_ratio", "B2", {"top_k": 1000, "add_unseen_ratio": True},
     "baseline; direction fixed in advance"),
]


def _mean_std(frame, column, digits):
    mean = frame[column].mean()
    std = frame[column].std(ddof=1)
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def main():
    rows = []
    for model, representation, rep_opts, notes in BASELINES:
        for seed in SEEDS:
            rows.extend(run_experiment({
                "exp_id": "E0",
                "dataset": "adfa",
                "seed": seed,
                "representation": representation,
                "rep_opts": rep_opts,
                "model": model,
                "model_params": {},
                "notes": notes,
            }, final=False))

    logged = load_results().tail(len(rows))
    logged = logged[logged["exp_id"] == "E0"]
    selected = logged[
        (logged["eval_set"] == "val")
        & (logged["threshold_strategy"] == "pct99")
    ]

    print("E0 baseline summary (validation, pct99)")
    print("mean ± std over seeds")
    print(
        f"{'model':18s} {'view':6s} {'roc_auc':>18s} {'pr_auc':>18s} "
        f"{'recall@1%FPR':>18s} {'recall@5%FPR':>18s} "
        f"{'prevalence':>18s} {'n_pos':>13s} {'n_neg':>13s}"
    )
    for model, _, _, _ in BASELINES:
        for view in ("full", "novel"):
            frame = selected[(selected["model"] == model) & (selected["view"] == view)]
            assert len(frame) == len(SEEDS)
            print(
                f"{model:18s} {view:6s} "
                f"{_mean_std(frame, 'roc_auc', 4):>18s} "
                f"{_mean_std(frame, 'pr_auc', 4):>18s} "
                f"{_mean_std(frame, 'recall_at_1fpr', 4):>18s} "
                f"{_mean_std(frame, 'recall_at_5fpr', 4):>18s} "
                f"{_mean_std(frame, 'prevalence', 4):>18s} "
                f"{_mean_std(frame, 'n_pos', 1):>13s} "
                f"{_mean_std(frame, 'n_neg', 1):>13s}"
            )


if __name__ == "__main__":
    main()
