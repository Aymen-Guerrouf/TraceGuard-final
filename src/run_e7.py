"""Run the E7 estimator training-size learning curve for the top two E1 models."""

from itertools import product
from statistics import mean, stdev

from threadpoolctl import threadpool_limits

from src.config import RESULTS_CSV, SEEDS
from src.report_e1 import checked_rows, seed_rows
from src.run_e1 import ValidationFeatures, pending_configs, per_type_path, timed_run
from src.run_e6 import top_e1_configs
from src.size_ablation import TRAIN_FRACTIONS, size_builder


def e7_config(config, fraction):
    return dict(config, exp_id="E7", rep_opts=dict(config["rep_opts"], train_fraction=fraction),
                notes="Only scorer training rows subsampled; preprocessing and novel mask use full train")


def render_e7(rows, configs):
    lines = ["# E7 — Training-size learning curve", "",
             "Vocabulary, scaler, and feature-pipeline SVD were fitted on full train. Only the anomaly "
             "scorer was fitted on fewer rows; the reconstruction scorer's own decomposition was refitted "
             "on those rows as part of the model. Validation and its novel mask were fixed.", "",
             f"Novel validation, mean ± sample SD over seeds {SEEDS}; pct99 rows used once per run.", "",
             "| Model / representation | Training fraction | PR-AUC | Recall@1% FPR | Recall@5% FPR |",
             "|:---|---:|---:|---:|---:|"]
    changes = []
    for cfg in configs:
        name = f"{cfg['model']} / {cfg['representation']}"
        ap = {}
        for fraction in TRAIN_FRACTIONS:
            sample = seed_rows(rows, e7_config(cfg, fraction), "novel")
            ap[fraction] = [row["pr_auc"] for row in sample]
            stats = []
            for metric in ("pr_auc", "recall_at_1fpr", "recall_at_5fpr"):
                values = [row[metric] for row in sample]
                stats.append(f"{mean(values):.4f} ± {stdev(values):.4f}")
            lines.append(f"| {name} | {fraction:.0%} | " + " | ".join(stats) + " |")
        delta = mean(b - a for a, b in zip(ap[0.50], ap[1.0]))
        direction = "was still rising" if delta > 0 else "did not rise"
        changes.append(f"- {name}: mean PR-AUC {direction} from 50% to 100% (paired mean change {delta:+.4f}).")
    return "\n".join([*lines, "", *changes, "", "These are descriptive validation trends; a statistical "
                      "plateau or benefit beyond the observed training sizes is not verified."])


def main():
    configs = top_e1_configs(n=2)
    planned = [dict(e7_config(cfg, fraction), seed=seed)
               for seed, cfg, fraction in product(SEEDS, configs, TRAIN_FRACTIONS)]
    pending = pending_configs(planned, RESULTS_CSV, exp_id="E7")
    print(f"E7 planned={len(planned)} complete={len(planned) - len(pending)} pending={len(pending)}", flush=True)
    features = size_builder(ValidationFeatures())
    with threadpool_limits(limits=1):
        for cfg in pending:
            elapsed = timed_run(cfg, features, RESULTS_CSV, per_type_path(cfg))
            print(f"E7 {cfg['model']}/{cfg['representation']} seed={cfg['seed']} runtime_s={elapsed:.3f}", flush=True)
    print(render_e7(checked_rows(exp_ids=("E7",)), configs))


if __name__ == "__main__":
    main()
