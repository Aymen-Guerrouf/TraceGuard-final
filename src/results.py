import csv
from pathlib import Path

import pandas as pd

from src.config import RESULTS_COLUMNS, RESULTS_CSV, RESULTS_PER_TYPE_CSV

PER_TYPE_COLUMNS = [
    "exp_id", "dataset", "seed", "model", "representation", "eval_set",
    "view", "threshold_strategy", "attack_type", "n", "recall",
]

RESULT_KEY_FIELDS = (
    "exp_id", "dataset", "seed", "model", "representation", "preprocessing",
    "hyperparams_json", "eval_set", "view", "threshold_strategy",
)
PER_TYPE_KEY_FIELDS = (
    "exp_id", "dataset", "seed", "model", "representation", "eval_set",
    "view", "threshold_strategy", "attack_type",
)


class DuplicateResultError(ValueError):
    """Raised when a result row key already exists."""


def _key(row, fields):
    return tuple("" if row.get(field) is None else str(row.get(field)) for field in fields)


def _read_existing(path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write(path, rows, columns, overwrite):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    mode = "w" if overwrite else "a"
    write_header = overwrite or not exists
    with path.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def _duplicate_keys(rows, existing_keys, key_fields, overwrite):
    seen = set()
    duplicates = []
    for row in rows:
        key = _key(row, key_fields)
        if key in seen or (not overwrite and key in existing_keys):
            if key not in duplicates:
                duplicates.append(key)
        seen.add(key)
    return duplicates


def _format_keys(keys, key_fields):
    return "; ".join(
        "{" + ", ".join(f"{field}={value}" for field, value in zip(key_fields, key)) + "}"
        for key in keys[:5]
    )


def _append_rows(rows, path, columns, key_fields, overwrite=False):
    rows = list(rows)
    allowed = set(columns)
    for row in rows:
        unknown = set(row) - allowed
        if unknown:
            raise KeyError(f"unknown result columns: {sorted(unknown)}")
    path = Path(path)
    existing = _read_existing(path)
    existing_keys = {_key(row, key_fields) for row in existing}
    duplicates = _duplicate_keys(rows, existing_keys, key_fields, overwrite)
    if duplicates:
        raise DuplicateResultError(
            f"duplicate result keys: {_format_keys(duplicates, key_fields)}"
        )
    if overwrite:
        new_keys = {_key(row, key_fields) for row in rows}
        kept = [row for row in existing if _key(row, key_fields) not in new_keys]
        _write(path, kept + rows, columns, overwrite=True)
    else:
        _write(path, rows, columns, overwrite=False)


def log_rows(rows, path=RESULTS_CSV, overwrite=False):
    """Append experiment rows to the main results CSV using RESULTS_COLUMNS order."""
    _append_rows(rows, path, RESULTS_COLUMNS, RESULT_KEY_FIELDS, overwrite=overwrite)


def log_per_type(rows, path=RESULTS_PER_TYPE_CSV, overwrite=False):
    """Append per-attack-type recall rows to the per-type results CSV."""
    _append_rows(rows, path, PER_TYPE_COLUMNS, PER_TYPE_KEY_FIELDS, overwrite=overwrite)


def load_results(path=RESULTS_CSV):
    """Load a results CSV, returning an empty frame with the expected columns if absent."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=RESULTS_COLUMNS)
    return pd.read_csv(path)
