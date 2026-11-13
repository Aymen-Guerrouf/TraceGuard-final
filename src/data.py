"""Data loading for TraceGuard (Phase 1: data acquisition).

Functions
---------
- load_trace(path)               -> list[int]           : parse one trace file
- load_adfa(root=None)           -> DataFrame           : one call, all ADFA-LD traces
- load_hdfs(...)                 -> DataFrame           : (Phase 1, second dataset)
- sanity_report(df)              -> None                : prints counts, empties, duplicates
- build_adfa_pickle()            -> None                : parse once, cache to data/processed/

DataFrame columns (both datasets):
    trace_id      unique, stable id (relative path / block id)
    tokens        list[int] (syscall ids or log event ids)
    length        len(tokens)
    label         0 = normal, 1 = attack
    attack_type   "normal" or the attack vector name (Adduser, Hydra_FTP, ...)
    source_folder which master folder the trace came from

Usage:
    python -m src.data          # builds data/processed/adfa_traces.pkl
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ADFA_DEFAULT_ROOT = PROJECT_ROOT / "data" / "raw" / "adfa-ld" / "ADFA-LD"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Folder -> label. Train and Validation folders hold normal traces only.
ADFA_SUBFOLDERS = {
    "Training_Data_Master": 0,
    "Validation_Data_Master": 0,
    "Attack_Data_Master": 1,
}

# Attack subfolders are named like "Hydra_FTP_1" ... "Web_Shell_10";
# the attack type is the folder name without the trailing _<number>.
_ATTACK_INDEX_RE = re.compile(r"_\d+$")


def load_trace(path: str | Path) -> list[int]:
    """Parse one ADFA-LD trace file: space-separated integers on one line."""
    with open(path) as f:
        return [int(x) for x in f.read().split()]


def load_adfa(root: str | Path | None = None) -> pd.DataFrame:
    """Load all ADFA-LD traces into the standard DataFrame.

    Empty or corrupted files are skipped and reported on stderr
    (dropping them is a later preprocessing decision, made with numbers).
    """
    root = Path(root) if root is not None else ADFA_DEFAULT_ROOT
    rows: list[dict] = []
    corrupted: list[tuple[str, str]] = []

    for sub, label in ADFA_SUBFOLDERS.items():
        folder = root / sub
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            try:
                tokens = load_trace(path)
            except (ValueError, UnicodeDecodeError) as exc:
                corrupted.append((rel, str(exc)))
                continue
            attack_type = _ATTACK_INDEX_RE.sub("", path.parent.name) if label == 1 else "normal"
            rows.append(
                {
                    "trace_id": rel,
                    "tokens": tokens,
                    "length": len(tokens),
                    "label": label,
                    "attack_type": attack_type,
                    "source_folder": sub,
                }
            )

    for rel, msg in corrupted:
        print(f"[load_adfa] corrupted, skipped: {rel} ({msg})", file=sys.stderr)

    df = pd.DataFrame(rows, columns=["trace_id", "tokens", "length", "label", "attack_type", "source_folder"])
    if corrupted:
        df.attrs["corrupted_files"] = corrupted
    return df


def sanity_report(df: pd.DataFrame) -> dict:
    """Phase 1 sanity checks: counts, empty traces, duplicate traces."""
    report: dict = {}

    counts = df.groupby(["source_folder", "label"]).size().to_dict()
    report["counts_by_source"] = counts
    print("-- traces per source folder --")
    for (src, lab), n in sorted(counts.items()):
        print(f"  {src:<24} label={lab}  n={n}")

    print("\n-- attack traces per attack type --")
    att = df[df.label == 1].groupby("attack_type").size().sort_index()
    for name, n in att.items():
        print(f"  {name:<18} n={n}")
    report["counts_by_attack_type"] = att.to_dict()

    n_empty = int((df.length == 0).sum())
    report["empty_traces"] = n_empty
    print(f"\nempty traces: {n_empty}")

    dup = df.assign(key=df.tokens.apply(lambda t: tuple(t))).groupby("label").key.apply(
        lambda s: s.duplicated(keep=False).sum()
    )
    report["duplicate_traces_by_label"] = dup.to_dict()
    print("\ntraces that appear more than once (exact duplicates, incl. first copy):")
    for lab, n in dup.items():
        print(f"  label={lab}  n={n}")

    bad_tokens = df.tokens.apply(lambda t: any(not isinstance(x, int) for x in t)).sum()
    report["traces_with_non_integer_tokens"] = int(bad_tokens)
    print(f"\ntraces with non-integer tokens: {bad_tokens}")

    vocab_normal = set().union(*df[df.label == 0].tokens) if len(df) else set()
    report["vocabulary_size_normal"] = len(vocab_normal)
    print(f"\nvocabulary size (distinct syscalls in normal traces): {len(vocab_normal)}")

    return report


def build_adfa_pickle(root: str | Path | None = None, out: str | Path | None = None) -> Path:
    """Parse ADFA-LD once and cache it so notebooks start fast."""
    df = load_adfa(root)
    report = sanity_report(df)
    df.attrs["sanity_report"] = report

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(out) if out is not None else PROCESSED_DIR / "adfa_traces.pkl"
    df.to_pickle(out)
    print(f"\nsaved {len(df)} traces -> {out}")
    return out


if __name__ == "__main__":
    build_adfa_pickle()
