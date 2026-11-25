"""Train/validation-only representation C for the experiment runner."""

import numpy as np
import pandas as pd

from src.config import PROCESSED
from src.features import Vocabulary
from src.splits import load_split, seen_in_train


def build_sequence_features(rep, seed):
    """Use the stored split and encode only train and validation traces."""
    if rep != "C":
        raise ValueError("build_sequence_features only supports representation C")

    df = pd.read_pickle(PROCESSED / "adfa_traces.pkl")
    split = load_split(df, seed)
    train = df.iloc[split["train"]]
    val = df.iloc[split["val"]]
    if not train["label"].eq(0).all():
        raise ValueError(f"seed {seed}: training contains non-normal traces")

    train_tokens = train["tokens"].tolist()
    vocab = Vocabulary().fit(train_tokens)

    def encode(token_lists):
        return [np.asarray(vocab.transform_trace(tokens), dtype=int) for tokens in token_lists]

    return {
        "X_train": encode(train_tokens),
        "X_val": encode(val["tokens"].tolist()),
        "feature_names": np.asarray(vocab.tokens_),
        "y_val": val["label"].to_numpy(),
        "attack_type_val": val["attack_type"].to_numpy(),
        "seen_in_train_val": seen_in_train(df, split, "val"),
        "ambiguous_val": val["ambiguous"].to_numpy(),
        "transformer": vocab,
    }
