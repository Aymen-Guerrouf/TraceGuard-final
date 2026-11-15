# src/data.py
import re
import pandas as pd
from src.config import RAW_ADFA, PROCESSED


def load_trace(path):
    with open(path) as f:
        return [int(x) for x in f.read().split()]


def load_adfa(root=RAW_ADFA):
    rows = []
    for folder in ["Training_Data_Master", "Validation_Data_Master", "Attack_Data_Master"]:
        base = root / folder
        for path in sorted(base.rglob("*.txt")):
            toks = load_trace(path)
            if len(toks) == 0:
                continue                                    # drop empty traces
            if folder == "Attack_Data_Master":
                atype = re.sub(r"_\d+$", "", path.parent.name)   # Adduser_3 -> Adduser
                label = 1
            else:
                atype, label = "normal", 0
            rows.append(dict(
                trace_id=path.relative_to(root).as_posix(),
                tokens=toks,
                length=len(toks),
                label=label,
                attack_type=atype,
                source_folder=folder,
            ))
    df = pd.DataFrame(rows)
    assert df.label.isin([0, 1]).all()
    df["key"] = df.tokens.map(tuple)
    shared = set(df.loc[df.label == 0, "key"]) & set(df.loc[df.label == 1, "key"])
    df["ambiguous"] = df.key.isin(shared) 
    return df


if __name__ == "__main__":
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df = load_adfa()
    df.to_pickle(PROCESSED / "adfa_traces.pkl")
    print(df.groupby("source_folder").size())
    print(df.attack_type.value_counts())
    print(df.groupby("label").ambiguous.sum()) 