"""Run the optional Phase 8 HMM sweep (distinct from the E8 attack-type study)."""

from itertools import product

from threadpoolctl import threadpool_limits

from src.config import SEEDS
from src.report_e1 import checked_rows
from src.run_e4 import execute_sweep, mean_sd, metric_sample, sequence_config
from src.run_e5 import METRICS


EXP_ID = "E8_hmm_optional"
HMM_SEEDS = SEEDS[:3]
HIDDEN_STATES = (5, 10, 20)
N_ITER = 10
PRIOR = 1.01


def hmm_configs(seeds=HMM_SEEDS):
    for seed, states in product(seeds, HIDDEN_STATES):
        yield dict(sequence_config(EXP_ID, seed, n_components=states, n_iter=N_ITER, prior=PRIOR),
                   model="categorical_hmm", notes="Optional HMM; fixed EM cap; negative log-likelihood per symbol")


def main():
    print(f"Optional Phase 8 HMM · seeds={HMM_SEEDS}; EM cap={N_ITER}; prior={PRIOR:g}", flush=True)
    with threadpool_limits(limits=1):
        execute_sweep(list(hmm_configs()), EXP_ID)
    rows = checked_rows(exp_ids=(EXP_ID,))
    print("Validation only · pct99 rows · mean ± sample SD; no held-out performance measured.")
    columns = " | ".join(label for _, label in METRICS)
    print(f"| View | Hidden states | {columns} |")
    print("|:---|---:|---:|---:|---:|---:|")
    for view, config in product(("novel", "full"), hmm_configs(HMM_SEEDS[:1])):
        values = [mean_sd(metric_sample(rows, config, view, metric, HMM_SEEDS)) for metric, _ in METRICS]
        print(f"| {view} | {config['model_params']['n_components']} | " + " | ".join(values) + " |")


if __name__ == "__main__":
    main()
