import json, hashlib
import numpy as np
import pandas as pd
from src.config import PROCESSED, SPLITS_DIR, SEEDS

TRAIN_FRAC, VAL_FRAC = 0.6, 0.2      # of normal traces; test gets the rest
ATTACK_VAL_FRAC = 0.3                # of each attack type; test gets the rest
PARTS = ("train_raw", "train", "val", "test")


def df_hash(df):
    """Fingerprint of row order, so stored indices can't silently point at the wrong rows."""
    return hashlib.md5("\n".join(df.trace_id).encode()).hexdigest()


def make_split(df, seed):
    """Positional indices into df. train_raw = before dedup, train = after dedup."""
    assert {"key", "ambiguous"} <= set(df.columns), "re-run `python -m src.data`"
    rng = np.random.RandomState(seed)     # legacy RandomState: frozen stream across numpy versions

    # normal traces: 60 / 20 / 20
    normal = rng.permutation(np.where(df.label.values == 0)[0])
    n_tr = int(round(TRAIN_FRAC * len(normal)))
    n_va = int(round(VAL_FRAC * len(normal)))
    tr_raw, rest = normal[:n_tr], normal[n_tr:]
    va_n, te_n = rest[:n_va], rest[n_va:]

    # attacks: 30 / 70, stratified by attack type
    va_a, te_a = [], []
    for atype in sorted(df.loc[df.label == 1, "attack_type"].unique()):
        idx = np.where((df.label.values == 1) & (df.attack_type.values == atype))[0]
        idx = rng.permutation(idx)
        k = int(np.floor(ATTACK_VAL_FRAC * len(idx) + 0.5))
        va_a.append(idx[:k]); te_a.append(idx[k:])

    # dedup train only (val/test keep their duplicates)
    keep = ~df.key.iloc[tr_raw].duplicated().values
    return {
        "seed": seed,
        "df_hash": df_hash(df),
        "train_raw": np.sort(tr_raw),
        "train": np.sort(tr_raw[keep]),
        "val": np.sort(np.concatenate([va_n] + va_a)),
        "test": np.sort(np.concatenate([te_n] + te_a)),
    }


def save_splits(df, seeds=SEEDS):
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        sp = make_split(df, s)
        out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in sp.items()}
        (SPLITS_DIR / f"seed_{s}.json").write_text(json.dumps(out))


def load_split(df, seed):
    sp = json.loads((SPLITS_DIR / f"seed_{seed}.json").read_text())
    assert sp["df_hash"] == df_hash(df), "row order differs from when the split was made"
    for k in PARTS:
        sp[k] = np.array(sp[k], dtype=int)
    return sp


def check_split(df, sp):
    sets = {k: set(sp[k]) for k in PARTS}
    for a, b in [("train_raw", "val"), ("train_raw", "test"), ("val", "test")]:
        assert not sets[a] & sets[b], f"overlap between {a} and {b}"
    assert sets["train"] <= sets["train_raw"]
    assert (df.label.values[sp["train_raw"]] == 0).all(), "attack in train"
    assert not df.key.iloc[sp["train"]].duplicated().any(), "duplicates left in train"
    all_types = set(df.loc[df.label == 1, "attack_type"])
    for part in ("val", "test"):
        assert all_types <= set(df.attack_type.values[sp[part]]), f"missing attack type in {part}"


def split_summary(df, sp):
    t = pd.DataFrame({n: df.attack_type.iloc[sp[n]].value_counts() for n in PARTS}).fillna(0).astype(int)
    t.loc["TOTAL"] = t.sum()
    t.loc["ambiguous"] = [int(df.ambiguous.values[sp[n]].sum()) for n in PARTS]
    return t


def seen_in_train(df, sp, part):
    """True where a val/test trace has an exact copy in train. Use ~mask for the 'novel traces only' view."""
    train_keys = set(df.key.iloc[sp["train"]])
    return df.key.iloc[sp[part]].isin(train_keys).values


def official_split(df):
    """Dataset's own protocol, sanity check only (no validation part)."""
    tr = np.where(df.source_folder.values == "Training_Data_Master")[0]
    tr = tr[~df.key.iloc[tr].duplicated().values]
    te = np.where(df.source_folder.values != "Training_Data_Master")[0]
    return {"train": tr, "test": te}


def loo_split(df, sp, held_out):
    """E8: attacks of `held_out` type leave validation and move to test, so tuning never sees them."""
    val = sp["val"]
    m = df.attack_type.values[val] == held_out
    return {**sp, "val": val[~m], "test": np.sort(np.concatenate([sp["test"], val[m]]))}


def few_label_split(df, sp, frac, seed):
    """E10: reveal `frac` of validation attacks AND of validation normals as labeled.
    Nested across fractions (1% inside 5% inside 10%). Ambiguous traces are never revealed."""
    rng = np.random.RandomState(1000 + seed)
    val = sp["val"]
    ok, lab = ~df.ambiguous.values[val], df.label.values[val]
    labeled = []
    for cls in (1, 0):
        pool = rng.permutation(val[ok & (lab == cls)])
        labeled.append(pool[: max(1, int(round(frac * (lab == cls).sum())))])
    labeled = np.sort(np.concatenate(labeled))
    return {"labeled": labeled, "unlabeled_val": np.setdiff1d(val, labeled)}


if __name__ == "__main__":
    df = pd.read_pickle(PROCESSED / "adfa_traces.pkl")
    save_splits(df)
    for s in SEEDS:
        check_split(df, load_split(df, s))
    a, b = make_split(df, 0), make_split(df, 0)
    assert all(np.array_equal(a[k], b[k]) for k in PARTS)
    print("all checks passed for seeds", SEEDS)

    sp = load_split(df, 0)
    print(split_summary(df, sp))
    print("removed by train dedup:", len(sp["train_raw"]) - len(sp["train"]))
    for part in ("val", "test"):
        m = seen_in_train(df, sp, part)
        lab = df.label.values[sp[part]]
        print(f"{part}: normal with exact copy in train {m[lab == 0].sum()}/{(lab == 0).sum()}, "
              f"attacks {m[lab == 1].sum()}/{(lab == 1).sum()}")
    for f in (0.01, 0.05, 0.10):
        fl = few_label_split(df, sp, f, 0)
        lab = df.label.values[fl["labeled"]]
        print(f"few-label {f:.0%}: {(lab == 1).sum()} attacks + {(lab == 0).sum()} normals labeled")