"""Build the demo traces shipped with the app.

Run:  python -m app.make_demo_samples

Writes one normal trace and one trace per attack type to data/demo_samples/,
plus manifest.json with the true label, ADFA trace id and frozen model score.
Traces are held-out test traces from the seed-0 split. Where possible the demo
picks attacks the champion detects, so the default demo shows both behaviours.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from app.core import ROOT, champion_bundle, default_threshold, parse_trace_text

DEMO_DIR = ROOT / "data" / "demo_samples"

DESCRIPTIONS = {
    "normal": "Everyday system behavior: a normal ADFA-LD validation trace.",
    "Adduser": "Adds a new user account, then changes credentials and permissions.",
    "Hydra_FTP": "Hydra FTP brute force: many login attempts against the FTP service.",
    "Hydra_SSH": "Hydra SSH brute force: repeated SSH authentication attempts.",
    "Java_Meterpreter": "Java Meterpreter payload: process injection and remote control activity.",
    "Meterpreter": "Meterpreter payload: post-exploitation shell and file activity.",
    "Web_Shell": "Web shell: remote command execution through a web server.",
}


def _fmt(tokens: list[int]) -> str:
    lines = [" ".join(str(t) for t in tokens[i : i + 20]) for i in range(0, len(tokens), 20)]
    return "\n".join(lines) + "\n"


def _median_pick(df: pd.DataFrame) -> pd.Series:
    lens = df["length"].to_numpy()
    order = np.argsort(lens)
    return df.iloc[int(order[len(order) // 2])]


def main() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_pickle(ROOT / "data" / "processed" / "adfa_traces.pkl")
    split = json.loads((ROOT / "data" / "processed" / "splits" / "seed_0.json").read_text())
    test = df[df["trace_id"].isin(split["test"])].copy()

    bundle = champion_bundle()
    threshold = default_threshold()
    test["score"] = [float(bundle["model"].score(None, [list(t)])[0]) for t in test["tokens"]]
    test["detected"] = test["score"] >= threshold

    manifest = []

    # one ordinary normal trace (median length among undetected normals)
    normals = test[(test["label"] == 0) & (~test["detected"])]
    if normals.empty:
        normals = test[test["label"] == 0]
    row = _median_pick(normals)
    manifest.append(
        {
            "id": "normal",
            "file": "normal.txt",
            "label": "Normal",
            "true_label": "normal",
            "attack_type": "normal",
            "trace_id": row["trace_id"],
            "n_tokens": int(row["length"]),
            "score": round(float(row["score"]), 6),
            "verdict": "attack" if row["score"] >= threshold else "normal",
            "description": DESCRIPTIONS["normal"],
        }
    )

    # one trace per attack type, preferring detected traces near the median length
    for attack_type in sorted(t for t in test["attack_type"].unique() if t != "normal"):
        subset = test[(test["attack_type"] == attack_type) & test["detected"]]
        if subset.empty:
            subset = test[test["attack_type"] == attack_type]
        row = _median_pick(subset)
        fname = f"{attack_type.lower().replace(' ', '_')}.txt"
        manifest.append(
            {
                "id": attack_type.lower(),
                "file": fname,
                "label": attack_type.replace("_", " "),
                "true_label": "attack",
                "attack_type": attack_type,
                "trace_id": row["trace_id"],
                "n_tokens": int(row["length"]),
                "score": round(float(row["score"]), 6),
                "verdict": "attack" if row["score"] >= threshold else "normal",
                "description": DESCRIPTIONS.get(attack_type, attack_type),
            }
        )

    for item in manifest:
        row = test[test["trace_id"] == item["trace_id"]].iloc[0]
        text = _fmt([int(t) for t in row["tokens"]])
        (DEMO_DIR / item["file"]).write_text(text)
        parse_trace_text(text, source=item["file"])   # sanity check

    (DEMO_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(manifest)} demo traces to {DEMO_DIR}")
    for item in manifest:
        print(f"  {item['file']:<22} {item['true_label']:<6} {item['n_tokens']:>4} tokens  "
              f"score {item['score']:.3f}  verdict {item['verdict']}")


if __name__ == "__main__":
    main()
