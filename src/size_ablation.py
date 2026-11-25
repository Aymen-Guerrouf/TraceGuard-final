"""E7: vary only the number of rows supplied to the anomaly scorer."""

import numpy as np


TRAIN_FRACTIONS = (0.10, 0.25, 0.50, 1.0)


def subsample_train(X_train, train_fraction, seed):
    """Select nested subsets without replacement; keep original row order."""
    if not 0 < train_fraction <= 1 or not X_train.shape[0]:
        raise ValueError("expected nonempty training data and a fraction in (0, 1]")
    if train_fraction == 1:
        return X_train
    n_rows = X_train.shape[0]
    count = max(1, int(n_rows * train_fraction))
    indices = np.sort(np.random.default_rng(seed).permutation(n_rows)[:count])
    return X_train[indices]


def size_builder(base_builder):
    """Remove the E7-only option before building features; replace only X_train."""
    def build(rep, seed, *, train_fraction, **rep_opts):
        full = base_builder(rep, seed, **rep_opts)
        subset = subsample_train(full["X_train"], train_fraction, seed)
        print(f"E7 train rows: {subset.shape[0]}/{full['X_train'].shape[0]} "
              f"(rep={rep}, seed={seed}, fraction={train_fraction:g})", flush=True)
        return dict(full, X_train=subset)

    return build


def _self_test():
    from unittest.mock import patch

    from scipy.sparse import csr_matrix
    from sklearn.pipeline import Pipeline
    from threadpoolctl import threadpool_limits

    from src.config import SEEDS
    from src.run_e1 import ValidationFeatures

    seed = SEEDS[0]
    dense = np.arange(100).reshape(-1, 1)
    sparse = csr_matrix(dense)
    prior = set()
    for fraction in TRAIN_FRACTIONS:
        sample = subsample_train(dense, fraction, seed)
        assert len(sample) == int(len(dense) * fraction)
        assert np.array_equal(sample, subsample_train(dense, fraction, seed))
        assert np.array_equal(sample, subsample_train(sparse, fraction, seed).toarray())
        selected = set(sample[:, 0])
        assert len(selected) == len(sample) and prior <= selected
        prior = selected
    assert subsample_train(sparse, 1.0, seed) is sparse
    print("PASS: deterministic nested subsets without replacement for dense and sparse matrices")

    fits = []
    original_fit = Pipeline.fit

    def audit_fit(self, X, *args, **kwargs):
        fits.append(len(X))
        return original_fit(self, X, *args, **kwargs)

    base = ValidationFeatures()
    build = size_builder(base)
    options = dict(scaler="maxabs", top_k=1000, reduction="svd", variance=0.95)
    with patch.object(Pipeline, "fit", audit_fit), threadpool_limits(limits=1):
        full = build("AB2", seed, train_fraction=1.0, **options)
        small = build("AB2", seed, train_fraction=0.10, **options)
    assert fits == [full["X_train"].shape[0]]
    assert small["X_train"].shape == (int(fits[0] * 0.10), full["X_train"].shape[1])
    assert all(small[key] is full[key] for key in full if key != "X_train")
    print("PASS: vocabulary, scaler and SVD fitted once on full train; validation and its novel mask unchanged")


if __name__ == "__main__":
    _self_test()
