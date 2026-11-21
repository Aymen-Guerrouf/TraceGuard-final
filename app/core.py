"""Shared backend for the TraceGuard demo app.

Everything the UI needs lives here, so the Streamlit page contains no scoring
logic of its own:

  parse_trace_text(text)          -> ParsedTrace (validated token ids)
  analyze_tokens(tokens)          -> champion explanation (+ runner-up)
  series_frame(result)            -> per-transition DataFrame for the chart
  batch_score(items)              -> batch results DataFrame
  run_consistency(cases)          -> app-vs-reference equality check
  measure_latency(tokens)         -> timing summary

The champion (Markov) and runner-up (kNN) bundles are loaded once and reused.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.explain import explain_trace, load_bundle, syscall_names  # noqa: E402

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
DEMO_DIR = ROOT / "data" / "demo_samples"
CASES_PATH = REPORTS_DIR / "app_consistency_cases.json"
VALIDATION_PATH = REPORTS_DIR / "app_validation.json"

MAX_TOKENS = 50_000          # hard safety cap for pasted input
SHORT_TRACE = 10             # below this, scores are unstable (matches explain.py)
DEFAULT_TOP_SEGMENTS = 3
DEFAULT_TOP_FEATURES = 5


class TraceParseError(ValueError):
    """User-facing input error with a readable message."""


@dataclass
class ParsedTrace:
    tokens: list[int]
    warnings: list[str] = field(default_factory=list)
    unknown_ids: list[int] = field(default_factory=list)
    source: str = "input"

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)


# --------------------------------------------------------------------------- #
# model loading (once per process)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def champion_bundle() -> dict:
    return load_bundle(str(MODELS_DIR / "final_pipeline.joblib"))


@lru_cache(maxsize=1)
def runner_bundle() -> dict:
    return load_bundle(str(MODELS_DIR / "runnerup_pipeline.joblib"))


@lru_cache(maxsize=1)
def model_config() -> dict:
    path = MODELS_DIR / "final_config.json"
    return json.loads(path.read_text()) if path.exists() else {}


@lru_cache(maxsize=1)
def names() -> dict[int, str]:
    return syscall_names()


def syscall_name(tok: int) -> str:
    return names().get(int(tok), f"syscall_{tok}")


@lru_cache(maxsize=1)
def known_tokens() -> frozenset[int]:
    return frozenset(champion_bundle().get("explain", {}).get("known_tokens", []))


def default_threshold() -> float:
    return float(champion_bundle()["threshold"])


def threshold_source() -> str:
    return str(champion_bundle().get("threshold_strategy", "validation q95"))


# --------------------------------------------------------------------------- #
# parsing + validation
# --------------------------------------------------------------------------- #
_TOKEN_SPLIT = re.compile(r"[\s,;]+")


def parse_trace_text(text: str, source: str = "input") -> ParsedTrace:
    """Parse whitespace/comma-separated syscall ids.

    Rejects empty input, non-integers, negative ids and absurdly long traces.
    Warns on very short traces and syscalls never seen in training.
    """
    if text is None or not str(text).strip():
        raise TraceParseError("The trace is empty. Provide syscall ids separated by spaces, commas or newlines.")

    # allow trailing comments like "# note" on a line, and a leading CSV header
    cleaned_lines = []
    for line in str(text).splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            cleaned_lines.append(line)
    if not cleaned_lines:
        raise TraceParseError("The trace is empty after removing comments.")

    raw = " ".join(cleaned_lines)
    if raw.lower().startswith("trace_id") or raw.lower().startswith("syscalls"):
        # tolerate a copied CSV header
        raw = " ".join(cleaned_lines[1:])

    parts = [p for p in _TOKEN_SPLIT.split(raw.strip()) if p]
    if not parts:
        raise TraceParseError("No syscall ids found in the input.")

    tokens: list[int] = []
    for i, part in enumerate(parts, 1):
        try:
            tok = int(part)
        except ValueError:
            raise TraceParseError(
                f"'{part}' at position {i} is not an integer syscall id. "
                "Use only whole numbers separated by spaces, commas or newlines."
            ) from None
        if tok < 0:
            raise TraceParseError(f"Negative syscall id {tok} at position {i}; ids must be >= 0.")
        tokens.append(tok)

    if len(tokens) > MAX_TOKENS:
        raise TraceParseError(f"Trace has {len(tokens):,} syscalls; the safety limit is {MAX_TOKENS:,}.")

    warnings: list[str] = []
    if len(tokens) < SHORT_TRACE:
        warnings.append(
            f"Very short trace ({len(tokens)} syscalls): scores are unstable below {SHORT_TRACE} syscalls."
        )

    known = known_tokens()
    unknown = sorted({t for t in tokens if known and t not in known})
    if unknown:
        warnings.append(
            f"{len(unknown)} syscall id(s) were never seen in training and are scored with smoothing/UNK: "
            + ", ".join(str(t) for t in unknown[:10])
            + ("…" if len(unknown) > 10 else "")
        )

    return ParsedTrace(tokens=tokens, warnings=warnings, unknown_ids=unknown, source=source)


def parse_trace_file(path: str | Path) -> ParsedTrace:
    p = Path(path)
    try:
        text = p.read_text(errors="replace")
    except OSError as exc:
        raise TraceParseError(f"Could not read {p.name}: {exc}") from exc
    return parse_trace_text(text, source=str(p))


# --------------------------------------------------------------------------- #
# scoring + explanation
# --------------------------------------------------------------------------- #
def _apply_threshold(result: dict, threshold: float | None) -> dict:
    if threshold is None:
        return result
    out = dict(result)
    out["threshold"] = float(threshold)
    out["verdict"] = "attack" if out["score"] >= float(threshold) else "normal"
    out["threshold_override"] = True
    return out


def analyze_tokens(
    tokens: list[int],
    *,
    threshold: float | None = None,
    compare: bool = False,
    top_segments: int = DEFAULT_TOP_SEGMENTS,
    top_features: int = DEFAULT_TOP_FEATURES,
    source: str = "input",
) -> dict:
    """Score one trace with the champion and (optionally) the runner-up."""
    if not tokens:
        raise TraceParseError("The trace is empty.")

    t0 = time.perf_counter()
    champ = explain_trace(
        tokens, bundle=champion_bundle(), top_segments=top_segments, top_features=top_features
    )
    champ_ms = (time.perf_counter() - t0) * 1000.0
    champ = _apply_threshold(champ, threshold)
    champ["meta"]["latency_ms"] = round(champ_ms, 3)
    champ["meta"]["source"] = source

    out = {"champion": champ, "runner": None, "tokens": list(tokens), "warnings": []}

    known = known_tokens()
    if known:
        unknown = sorted({t for t in tokens if t not in known})
        if unknown:
            out["warnings"].append(
                f"{len(unknown)} syscall id(s) were never seen in training: "
                + ", ".join(str(t) for t in unknown[:10])
                + ("…" if len(unknown) > 10 else "")
            )
    if len(tokens) < SHORT_TRACE:
        out["warnings"].append(
            f"Very short trace ({len(tokens)} syscalls): scores are unstable below {SHORT_TRACE} syscalls."
        )

    if compare:
        t0 = time.perf_counter()
        run = explain_trace(
            tokens, bundle=runner_bundle(), top_segments=0, top_features=min(5, top_features)
        )
        run_ms = (time.perf_counter() - t0) * 1000.0
        run["meta"]["latency_ms"] = round(run_ms, 3)
        out["runner"] = run

    return out


def series_frame(result: dict) -> pd.DataFrame:
    """Per-transition table for the champion chart."""
    champ = result["champion"]
    series = champ.get("series") or {}
    z = series.get("surprisal") or []
    tokens = result["tokens"]
    q95 = float(series.get("q95") or champ.get("transition_q95") or 0.0)

    seg_of: dict[int, int] = {}
    for rank, seg in enumerate(champ.get("top_segments", []), 1):
        for pos in range(int(seg["start"]), int(seg["end"]) + 1):
            seg_of[pos] = rank

    rows = []
    for i, (tok, s) in enumerate(zip(tokens, z)):
        rows.append(
            {
                "position": i + 1,
                "token": int(tok),
                "syscall": syscall_name(int(tok)),
                "surprisal": float(s),
                "above_q95": bool(float(s) >= q95),
                "segment": seg_of.get(i),
            }
        )
    df = pd.DataFrame(rows)
    df.attrs["q95"] = q95
    return df


# --------------------------------------------------------------------------- #
# batch scoring
# --------------------------------------------------------------------------- #
def batch_score(
    items: list[tuple[str, str]],
    *,
    threshold: float | None = None,
    compare: bool = False,
    progress=None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Score ``(trace_id, text)`` pairs. Returns (results, errors)."""
    rows, errors = [], []
    total = max(1, len(items))
    for i, (trace_id, text) in enumerate(items, 1):
        try:
            parsed = parse_trace_text(text, source=trace_id)
            res = analyze_tokens(
                parsed.tokens, threshold=threshold, compare=compare, source=trace_id
            )
            champ = res["champion"]
            top = champ.get("top_features") or []
            rows.append(
                {
                    "trace_id": trace_id,
                    "n_tokens": len(parsed.tokens),
                    "score": round(float(champ["score"]), 6),
                    "threshold": round(float(champ["threshold"]), 6),
                    "verdict": champ["verdict"],
                    "runner_score": round(float(res["runner"]["score"]), 6) if res["runner"] else None,
                    "runner_verdict": res["runner"]["verdict"] if res["runner"] else None,
                    "top_feature": top[0].get("transition") or top[0].get("name") if top else None,
                    "latency_ms": champ["meta"].get("latency_ms"),
                    "warnings": "; ".join(res["warnings"]),
                }
            )
        except TraceParseError as exc:
            errors.append({"trace_id": trace_id, "error": str(exc)})
        if progress is not None:
            progress(i / total)
    return pd.DataFrame(rows), errors


def read_batch_csv(data) -> list[tuple[str, str]]:
    """Read a CSV upload with a trace text column and optional id column.

    Accepted trace columns: trace, syscalls, tokens, trace_text, sequence.
    Accepted id columns: trace_id, id, name. Falls back to the first column.
    """
    try:
        df = pd.read_csv(data)
    except Exception as exc:  # noqa: BLE001 - surfaced to the user
        raise TraceParseError(f"Could not read CSV: {exc}") from exc
    if df.empty:
        raise TraceParseError("The CSV has no rows.")

    lower = {str(c).strip().lower(): c for c in df.columns}
    trace_col = next(
        (lower[k] for k in ("trace", "syscalls", "tokens", "trace_text", "sequence") if k in lower),
        None,
    )
    id_col = next((lower[k] for k in ("trace_id", "id", "name") if k in lower), None)
    if trace_col is None:
        if len(df.columns) >= 2:
            id_col, trace_col = df.columns[0], df.columns[1]
        else:
            trace_col = df.columns[0]

    items: list[tuple[str, str]] = []
    for i, row in df.iterrows():
        text = row[trace_col]
        if pd.isna(text):
            text = ""
        ident = str(row[id_col]) if id_col is not None else f"row_{i + 1}"
        items.append((ident, str(text)))
    return items


def demo_manifest() -> list[dict]:
    path = DEMO_DIR / "manifest.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def demo_trace(item: dict) -> str:
    return (DEMO_DIR / item["file"]).read_text()


# --------------------------------------------------------------------------- #
# consistency + latency validation
# --------------------------------------------------------------------------- #
def _reference_champion(tokens: list[int]) -> float:
    return float(champion_bundle()["model"].score(None, [list(tokens)])[0])


def _reference_runner(tokens: list[int]) -> float:
    b = runner_bundle()
    x = b["pipeline"].transform([list(tokens)])
    return float(b["model"].score(x, None)[0])


def build_validation_cases(n_normal: int = 10, n_attack: int = 10, seed: int = 0) -> list[dict]:
    """Pick held-out traces: n_normal normals + n_attack attacks, all 6 types covered."""
    df = pd.read_pickle(ROOT / "data" / "processed" / "adfa_traces.pkl")
    split = json.loads((ROOT / "data" / "processed" / "splits" / f"seed_{seed}.json").read_text())
    test = df[df["trace_id"].isin(split["test"])].copy()
    rng = np.random.RandomState(1000 + seed)

    normal_ids = sorted(test.loc[test["label"] == 0, "trace_id"].tolist())
    attack = test[test["label"] == 1]
    attacks_by_type = {t: sorted(g["trace_id"].tolist()) for t, g in attack.groupby("attack_type")}

    picked_attacks: list[str] = []
    for t in sorted(attacks_by_type):
        cand = [x for x in attacks_by_type[t] if x not in picked_attacks]
        if cand and len(picked_attacks) < n_attack:
            picked_attacks.append(str(rng.choice(cand)))
    remaining = sorted(set(attack["trace_id"]) - set(picked_attacks))
    if len(picked_attacks) < n_attack and remaining:
        extra = rng.choice(remaining, size=min(n_attack - len(picked_attacks), len(remaining)), replace=False)
        picked_attacks.extend(str(x) for x in extra)

    picked_normals = [str(x) for x in rng.choice(normal_ids, size=n_normal, replace=False)]

    meta = df.set_index("trace_id")
    cases = []
    for tid in picked_normals + picked_attacks:
        row = meta.loc[tid]
        toks = [int(t) for t in row["tokens"]]
        cases.append(
            {
                "trace_id": tid,
                "true_label": "attack" if int(row["label"]) == 1 else "normal",
                "attack_type": str(row["attack_type"]),
                "n_tokens": len(toks),
                "tokens": toks,
                "reference_score": _reference_champion(toks),
                "reference_verdict": "attack"
                if _reference_champion(toks) >= default_threshold()
                else "normal",
                "reference_runner_score": _reference_runner(toks),
                "reference_runner_verdict": "attack"
                if _reference_runner(toks) >= float(runner_bundle()["threshold"])
                else "normal",
            }
        )
    return cases


def run_consistency(cases: list[dict], threshold: float | None = None) -> pd.DataFrame:
    """Score every case through the app path and compare with the reference."""
    rows = []
    for case in cases:
        toks = [int(t) for t in case["tokens"]]
        res = analyze_tokens(toks, threshold=threshold, compare=True, source=case["trace_id"])
        champ, runner = res["champion"], res["runner"]
        rows.append(
            {
                "trace_id": case["trace_id"],
                "true_label": case["true_label"],
                "attack_type": case["attack_type"],
                "n_tokens": len(toks),
                "app_score": float(champ["score"]),
                "reference_score": float(case["reference_score"]),
                "abs_diff": abs(float(champ["score"]) - float(case["reference_score"])),
                "app_verdict": champ["verdict"],
                "reference_verdict": case["reference_verdict"],
                "match": champ["verdict"] == case["reference_verdict"],
                "app_runner_score": float(runner["score"]) if runner else np.nan,
                "reference_runner_score": float(case.get("reference_runner_score", np.nan)),
                "latency_ms": float(champ["meta"].get("latency_ms", np.nan)),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["runner_abs_diff"] = (df["app_runner_score"] - df["reference_runner_score"]).abs()
    return df


def load_validation_cases() -> list[dict]:
    if not CASES_PATH.exists():
        raise FileNotFoundError(
            "Validation cases are missing. Run `python -m app.make_validation` in the repository."
        )
    return json.loads(CASES_PATH.read_text())["cases"]


def measure_latency(
    tokens: list[int] | None = None, n_runs: int = 30, compare: bool = False
) -> dict:
    """Median/mean/p95 wall time for one typical trace, after a warm-up."""
    if tokens is None:
        tokens = typical_tokens()
    analyze_tokens(tokens, compare=compare)                     # warm-up
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        analyze_tokens(tokens, compare=compare)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times)
    return {
        "n_tokens": len(tokens),
        "n_runs": n_runs,
        "compare_mode": compare,
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
        "traces_per_second": round(float(1000.0 / max(np.median(arr), 1e-9)), 1),
    }


def typical_tokens() -> list[int]:
    """A median-length held-out normal trace, for latency measurement."""
    try:
        cases = load_validation_cases()
        normals = [c for c in cases if c["true_label"] == "normal"]
        if normals:
            lens = [c["n_tokens"] for c in normals]
            pick = normals[int(np.argsort(lens)[len(lens) // 2])]
            return [int(t) for t in pick["tokens"]]
    except FileNotFoundError:
        pass
    manifest = demo_manifest()
    normal = next((m for m in manifest if m.get("true_label") == "normal"), None)
    if normal:
        return parse_trace_file(DEMO_DIR / normal["file"]).tokens
    raise FileNotFoundError("No validation cases or demo normal trace available.")


def validation_summary(df: pd.DataFrame, latency: dict | None = None) -> dict:
    out = {
        "n_cases": int(len(df)),
        "n_normal": int((df["true_label"] == "normal").sum()) if len(df) else 0,
        "n_attack": int((df["true_label"] == "attack").sum()) if len(df) else 0,
        "attack_types": sorted(df.loc[df["true_label"] == "attack", "attack_type"].unique().tolist())
        if len(df)
        else [],
        "max_abs_diff": float(df["abs_diff"].max()) if len(df) else None,
        "verdict_matches": int(df["match"].sum()) if len(df) else 0,
        "all_verdicts_match": bool(df["match"].all()) if len(df) else False,
        "detected_attacks": int(((df["true_label"] == "attack") & (df["app_verdict"] == "attack")).sum())
        if len(df)
        else 0,
        "false_alarms": int(((df["true_label"] == "normal") & (df["app_verdict"] == "attack")).sum())
        if len(df)
        else 0,
        "max_runner_abs_diff": float(df["runner_abs_diff"].max())
        if len(df) and "runner_abs_diff" in df
        else None,
        "latency": latency,
    }
    return out
