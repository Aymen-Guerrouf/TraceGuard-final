"""Build the reproducibility artefacts for the deployed app.

Run:  python -m app.make_validation

Outputs
-------
reports/app_consistency_cases.json   20 held-out traces + frozen reference scores
reports/app_consistency.csv          app score vs reference score, per trace
reports/app_latency.json             warm latency for a typical trace
reports/app_validation.json          summary used by the app's Validation tab
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np

from app.core import (
    CASES_PATH,
    REPORTS_DIR,
    VALIDATION_PATH,
    build_validation_cases,
    measure_latency,
    run_consistency,
    validation_summary,
)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    cases = build_validation_cases()
    payload = {
        "created_utc": stamp,
        "protocol": {
            "dataset": "ADFA-LD",
            "split": "seed 0, held-out test only",
            "n_normal": 10,
            "n_attack": 10,
            "attack_coverage": "at least one trace per attack type",
            "comparison": "app scoring path vs direct frozen-bundle scoring path",
        },
        "cases": cases,
    }
    CASES_PATH.write_text(json.dumps(payload, indent=2) + "\n")

    df = run_consistency(cases)
    csv_path = REPORTS_DIR / "app_consistency.csv"
    df.to_csv(csv_path, index=False)

    latency = measure_latency(n_runs=50)
    (REPORTS_DIR / "app_latency.json").write_text(json.dumps(latency, indent=2) + "\n")

    summary = validation_summary(df, latency)
    summary.update(
        {
            "created_utc": stamp,
            "max_abs_diff_tolerance": 1e-9,
            "passed": bool(summary["max_abs_diff"] is not None and summary["max_abs_diff"] < 1e-9),
            "latency_runs": latency["n_runs"],
        }
    )
    VALIDATION_PATH.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"consistency: {len(df)} traces, max |app - reference| = {summary['max_abs_diff']:.3e}, "
          f"verdicts match = {summary['all_verdicts_match']}")
    print(f"coverage: {summary['n_normal']} normal + {summary['n_attack']} attack "
          f"({', '.join(summary['attack_types'])})")
    print(f"detected attacks: {summary['detected_attacks']}/10 · false alarms: {summary['false_alarms']}/10")
    print(f"latency: median {latency['median_ms']:.2f} ms · p95 {latency['p95_ms']:.2f} ms "
          f"for {latency['n_tokens']} syscalls ({latency['n_runs']} runs)")
    print(f"wrote {CASES_PATH.name}, {csv_path.name}, app_latency.json, {VALIDATION_PATH.name}")


if __name__ == "__main__":
    main()
