"""Data loading + splitting for TraceGuard (Phases 1 and 3).

Loading
-------
- load_trace(path)               -> list[int]           : parse one trace file
- load_adfa(root=None)           -> DataFrame           : one call, all ADFA-LD traces
- build_adfa_pickle()            -> None                : parse once, cache to data/processed/

DataFrame columns (both datasets):
    trace_id      unique, stable id (relative path / block id)
    tokens        list[int] (syscall ids or log event ids)
    length        len(tokens)
    label         0 = normal, 1 = attack
    attack_type   "normal" or the attack vector name (Adduser, Hydra_FTP, ...)
    source_folder which master folder the trace came from

Splitting (Phase 3) — the single leak-free protocol everyone must use
---------------------------------------------------------------------
- make_split(df, seed)          : pooled 60/20/20 normals (train/val/test),
                                  attacks 30% val / 70% test stratified by type,
                                  train deduplicated (train only!), no attacks in train.
- make_split_loto(df, seed, t)  : E8 — attack type t moved entirely to test.
- official_split(df)            : train on Training_Data_Master, test on
                                  Validation_Data_Master + attacks (published-baseline comparison).
- few_label_pool(df, split, f)  : E10 — reveal `f` of validation attacks (plus matching
                                  normals) as labeled data; test stays untouched.
- check_split(df, split)        : unit checks + printed size table.
- build_split_files()           : writes data/processed/splits/seed_{k}.json (seeds 0-4)
                                  and reports/split_sizes.md.

Determinism: splits are keyed by `trace_id` (machine-independent strings) and a
np.random.RandomState(seed) — stable across machines for a fixed numpy version.

Usage:
    python -m src.data adfa     # build data/processed/adfa_traces.pkl
    python -m src.data splits   # build seed files + split size table
    python -m src.data all
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ADFA_DEFAULT_ROOT = PROJECT_ROOT / "data" / "raw" / "adfa-ld" / "ADFA-LD"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
REPORTS_DIR = PROJECT_ROOT / "reports"
SEEDS = [0, 1, 2, 3, 4]

# Folder -> label. Train and Validation folders hold normal traces only.
ADFA_SUBFOLDERS = {
    "Training_Data_Master": 0,
    "Validation_Data_Master": 0,
    "Attack_Data_Master": 1,
}

# Attack subfolders are named like "Hydra_FTP_1" ... "Web_Shell_10";
# the attack type is the folder name without the trailing _<number>.
_ATTACK_INDEX_RE = re.compile(r"_\d+$")


# =========================================================================== #
# Phase 1 — loading
# =========================================================================== #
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


# =========================================================================== #
# Phase 1 — second dataset: HDFS (Loghub), preprocessed event traces
# =========================================================================== #
HDFS_DEFAULT_DIR = Path.home() / ".cache/kagglehub/datasets/tamaniwilliams/hdfs-v1-loghub-dataset-archive/versions/1"


def _parse_event_ids(features: str) -> list[int]:
    """'[E5,E22,E5,...]' -> [5, 22, 5, ...] (event ids E<index> -> int index)."""
    return [int(e.strip()[1:]) for e in features.strip("[]").split(",") if e.strip()]


def load_hdfs(
    archive_dir: str | Path | None = None,
    max_normals: int | None = 50000,
    seed: int = 0,
) -> pd.DataFrame:
    """Load the preprocessed HDFS event traces into the standard DataFrame.

    Uses `Event_traces.csv` (BlockId -> EventId sequence) joined with
    `anomaly_label.csv` (BlockId -> Normal/Anomaly). The `Label` column inside
    Event_traces.csv ("Success") is NOT the anomaly label and is ignored.

    max_normals: subsample cap for normal blocks (None = all ~558k); all
    anomalies are always kept. seed makes the subsample reproducible.
    """
    d = Path(archive_dir) if archive_dir is not None else HDFS_DEFAULT_DIR

    traces = pd.read_csv(d / "Event_traces.csv", usecols=["BlockId", "Features"])
    labels = pd.read_csv(d / "anomaly_label.csv").set_index("BlockId").Label

    df = pd.DataFrame(
        {
            "trace_id": traces.BlockId,
            "tokens": traces.Features.map(_parse_event_ids),
        }
    )
    df["length"] = df.tokens.apply(len)
    df["label"] = df.trace_id.map(labels).map({"Normal": 0, "Anomaly": 1}).astype("Int64")
    df["attack_type"] = np.where(df.label == 1, "anomaly", "normal")
    df["source_folder"] = "HDFS"
    df = df.dropna(subset=["label"]).reset_index(drop=True)
    df["label"] = df.label.astype(int)

    if max_normals is not None:
        norm_idx = df.index[df.label == 0].to_numpy()
        rng = np.random.RandomState(seed)
        keep_norm = rng.choice(norm_idx, size=min(max_normals, len(norm_idx)), replace=False)
        df = df.loc[np.union1d(keep_norm, df.index[df.label == 1])].reset_index(drop=True)

    return df[["trace_id", "tokens", "length", "label", "attack_type", "source_folder"]]


def build_hdfs_pickle(archive_dir: str | Path | None = None, out: str | Path | None = None) -> Path:
    """Load + subsample HDFS once and cache it (data/processed/hdfs_traces.pkl)."""
    df = load_hdfs(archive_dir)
    counts = df.label.value_counts().to_dict()
    print(f"HDFS subsample: {len(df)} blocks | normal={counts.get(0, 0)} anomaly={counts.get(1, 0)}")
    print(f"length stats: min={df.length.min()} median={int(df.length.median())} max={df.length.max()}")
    dup = int(df.tokens.apply(tuple).duplicated().sum())
    print(f"exact duplicate blocks (repeat copies): {dup}")
    print(f"distinct event ids: {len(set().union(*df.tokens))}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(out) if out is not None else PROCESSED_DIR / "hdfs_traces.pkl"
    df.to_pickle(out)
    print(f"saved -> {out}")
    return out


# =========================================================================== #
# Phase 3 — splitting protocol
# =========================================================================== #
def _dedupe_ids(df: pd.DataFrame, ids: list[str]) -> tuple[list[str], int]:
    """Keep the first occurrence of each exact token sequence among `ids`."""
    if not ids:
        return [], 0
    sub = df.set_index("trace_id").loc[ids]
    keys = sub.tokens.apply(tuple)
    keep_mask = ~keys.duplicated(keep="first").to_numpy()
    kept = list(sub.index[keep_mask])
    return kept, len(ids) - len(kept)


def _split_normals(df: pd.DataFrame, seed: int) -> tuple[list[str], list[str], list[str]]:
    """Pool ALL normal traces; 60% train / 20% val / 20% test (seeded, stable)."""
    rng = np.random.RandomState(seed)
    ids = df[df.label == 0].trace_id.to_numpy().copy()
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(0.60 * n))
    n_val = int(round(0.20 * n))
    return list(ids[:n_train]), list(ids[n_train:n_train + n_val]), list(ids[n_train + n_val:])


def _split_attacks(df: pd.DataFrame, seed: int, heldout: str | None = None) -> tuple[list[str], list[str]]:
    """Attacks: 30% val / 70% test, stratified by attack type.

    If `heldout` is given (E8), that type goes 100% to test and never to val.
    """
    rng = np.random.RandomState(seed)
    val_ids: list[str] = []
    test_ids: list[str] = []
    attack = df[df.label == 1]
    for at in sorted(attack.attack_type.unique()):
        ids = attack[attack.attack_type == at].trace_id.to_numpy().copy()
        rng.shuffle(ids)
        if heldout is not None and at == heldout:
            test_ids.extend(ids)
            continue
        k = int(round(0.30 * len(ids)))
        k = max(1, min(k, len(ids) - 1))  # guarantee both sides are non-empty
        val_ids.extend(ids[:k])
        test_ids.extend(ids[k:])
    return val_ids, test_ids


def make_split(
    df: pd.DataFrame,
    seed: int,
    dedupe_train: bool = True,
    drop_val_test_dupes_of_train: bool = False,
) -> dict:
    """The standard leak-free split.

    - Pool all normal traces -> 60% train / 20% val / 20% test.
    - Deduplicate train only (log how many removed).
    - Attacks: 30% val / 70% test, stratified by attack type. Train has NO attacks.
    - drop_val_test_dupes_of_train: optional strict mode (sensitivity check) that
      also removes val/test normal traces whose exact sequence already exists in
      train. Default False, per the plan ("keep duplicates in test unchanged").
    """
    train_ids, val_ids, test_ids = _split_normals(df, seed)
    removed = 0
    if dedupe_train:
        train_ids, removed = _dedupe_ids(df, train_ids)

    if drop_val_test_dupes_of_train:
        train_keys = set(df.set_index("trace_id").loc[train_ids].tokens.apply(tuple))
        kept_val, kept_test = [], []
        for tid in val_ids:
            if tuple(df.set_index("trace_id").loc[tid].tokens) not in train_keys:
                kept_val.append(tid)
        for tid in test_ids:
            if tuple(df.set_index("trace_id").loc[tid].tokens) not in train_keys:
                kept_test.append(tid)
        val_ids, test_ids = kept_val, kept_test

    val_att, test_att = _split_attacks(df, seed)

    split = {
        "seed": seed,
        "train": sorted(train_ids),
        "val": sorted(val_ids + val_att),
        "test": sorted(test_ids + test_att),
        "train_duplicates_removed": removed,
    }
    return split


def make_split_loto(df: pd.DataFrame, seed: int, heldout_type: str) -> dict:
    """E8 — leave-one-attack-type-out: `heldout_type` appears ONLY in test."""
    split = make_split(df, seed)
    heldout_ids = set(df[(df.label == 1) & (df.attack_type == heldout_type)].trace_id)
    split["val"] = sorted(tid for tid in split["val"] if tid not in heldout_ids)
    split["test"] = sorted(set(split["test"]) | heldout_ids)
    split["heldout_attack_type"] = heldout_type
    return split


def official_split(df: pd.DataFrame, dedupe_train: bool = True) -> dict:
    """Dataset's own protocol (for comparison with published numbers).

    train = Training_Data_Master (normal); val = [] (none — thresholds must then
    be chosen from train-normal scores); test = Validation_Data_Master + attacks.
    """
    train_ids = list(df[df.source_folder == "Training_Data_Master"].trace_id)
    removed = 0
    if dedupe_train:
        train_ids, removed = _dedupe_ids(df, train_ids)
    return {
        "seed": -1,
        "train": sorted(train_ids),
        "val": [],
        "test": sorted(df[df.source_folder == "Validation_Data_Master"].trace_id)
        + sorted(df[df.label == 1].trace_id),
        "train_duplicates_removed": removed,
    }


def few_label_pool(df: pd.DataFrame, split: dict, labeled_frac: float, seed: int = 0) -> dict:
    """E10 — reveal a fraction of VALIDATION attacks as labeled data (test untouched).

    Returns trace_id lists: `labeled_attacks` (frac of val attacks) and
    `labeled_normals` (same count sampled from val normals).
    """
    rng = np.random.RandomState(seed)
    val_ids = set(split["val"])
    val_att = sorted(df[(df.label == 1) & (df.trace_id.isin(val_ids))].trace_id)
    val_norm = sorted(df[(df.label == 0) & (df.trace_id.isin(val_ids))].trace_id)

    n_lab = int(round(labeled_frac * len(val_att)))
    lab_att = sorted(rng.choice(val_att, size=n_lab, replace=False).tolist())
    lab_norm = sorted(rng.choice(val_norm, size=min(n_lab, len(val_norm)), replace=False).tolist())
    return {"labeled_frac": labeled_frac, "seed": seed,
            "labeled_attacks": lab_att, "labeled_normals": lab_norm}


def subsample_train_ids(train_ids: list[str], frac: float, seed: int) -> list[str]:
    """E7 — deterministic, NESTED subsample of the train ids.

    One shuffle per seed (rng seed+917), then a prefix: 10% ⊂ 25% ⊂ 50% ⊂ 100%,
    so the learning curve is monotone in data by construction, not by sampling luck.
    """
    if frac >= 1.0:
        return list(train_ids)
    rng = np.random.RandomState(seed + 917)
    ids = np.array(train_ids, dtype=object).copy()
    rng.shuffle(ids)
    k = max(1, int(round(len(ids) * frac)))
    return sorted(ids[:k].tolist())


def check_split(df: pd.DataFrame, split: dict, name: str = "") -> None:
    """Unit checks + printed size table. Raises AssertionError on violation."""
    tid = df.set_index("trace_id")
    train, val, test = split["train"], split["val"], split["test"]

    assert len(set(train) & set(val)) == 0 and len(set(train) & set(test)) == 0 \
        and len(set(val) & set(test)) == 0, f"{name}: a trace_id appears in two splits"
    assert set(train) | set(val) | set(test) <= set(df.trace_id), f"{name}: unknown trace_id"

    lab_train = tid.loc[train].label
    assert (lab_train == 0).all(), f"{name}: train contains attacks!"

    val_att_types = set(tid.loc[val].attack_type) - {"normal"}
    test_att_types = set(tid.loc[test].attack_type) - {"normal"}
    all_types = set(df[df.label == 1].attack_type)
    missing = all_types - (val_att_types | test_att_types)
    assert not missing, f"{name}: attack types missing from val+test: {missing}"

    sizes = {"train": len(train), "val": len(val), "test": len(test)}
    lab = {
        "train": {"normal": int((lab_train == 0).sum()), "attack": 0},
        "val": tid.loc[val].label.value_counts().to_dict(),
        "test": tid.loc[test].label.value_counts().to_dict(),
    }
    print(f"[check_split{' ' + name if name else ''}] sizes: {sizes} "
          f"| train dupes removed: {split.get('train_duplicates_removed', 0)}")
    for s in ("train", "val", "test"):
        print(f"    {s:<5} normal={lab[s].get(0, lab[s].get('normal', 0)):>5}  "
              f"attack={lab[s].get(1, lab[s].get('attack', 0)):>4}")


def build_split_files(df: pd.DataFrame | None = None, seeds: list[int] | None = None) -> None:
    """Generate seed_{k}.json for seeds 0-4 + reports/split_sizes.md."""
    df = pd.read_pickle(PROCESSED_DIR / "adfa_traces.pkl") if df is None else df
    seeds = SEEDS if seeds is None else seeds
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # determinism self-test: same split twice -> identical
    again = make_split(df, 0)
    assert again == make_split(df, 0), "make_split is not deterministic"

    rows = []
    for seed in seeds:
        split = make_split(df, seed)
        check_split(df, split, name=f"seed={seed}")
        out = SPLITS_DIR / f"seed_{seed}.json"
        out.write_text(json.dumps(split, indent=1))
        n_tr, n_va, n_te = len(split["train"]), len(split["val"]), len(split["test"])
        tid = df.set_index("trace_id")
        a_tr = int((tid.loc[split["train"]].label == 1).sum())
        a_va = int((tid.loc[split["val"]].label == 1).sum())
        a_te = int((tid.loc[split["test"]].label == 1).sum())
        rows.append((seed, n_tr - a_tr, n_va - a_va, n_te - a_te, a_va, a_te, split["train_duplicates_removed"]))
        print(f"  wrote {out}\n")

    lines = [
        "# Split sizes (pooled protocol, per seed)",
        "",
        "| seed | train normal | val normal | test normal | val attack | test attack | train dupes removed |",
        "|---|---|---|---|---|---|---|",
    ]
    for seed, ntr, nva, nte, ava, ate, dup in rows:
        lines.append(f"| {seed} | {ntr} | {nva} | {nte} | {ava} | {ate} | {dup} |")
    lines += [
        "",
        "Protocol: all normals pooled 60/20/20 (train/val/test, dedupe train only);",
        "attacks 30% val / 70% test stratified by type; no attacks in train.",
        "Files: `data/processed/splits/seed_{k}.json` (trace_id lists).",
    ]
    (REPORTS_DIR / "split_sizes.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {REPORTS_DIR / 'split_sizes.md'}")


def get_frames(df: pd.DataFrame, split: dict) -> dict[str, pd.DataFrame]:
    """Convenience: split dict -> {'train': df, 'val': df, 'test': df}."""
    tid = df.set_index("trace_id")
    return {s: tid.loc[split[s]].reset_index() for s in ("train", "val", "test") if split[s]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TraceGuard data utilities")
    parser.add_argument("task", nargs="?", default="all", choices=["adfa", "hdfs", "splits", "all"])
    args = parser.parse_args()
    if args.task in ("adfa", "all"):
        build_adfa_pickle()
    if args.task in ("hdfs", "all"):
        build_hdfs_pickle()
    if args.task in ("splits", "all"):
        build_split_files()
