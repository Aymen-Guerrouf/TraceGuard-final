import numpy as np
from sklearn.ensemble import IsolationForest


def _n_rows(X):
    return int(X.shape[0]) if hasattr(X, "shape") else len(X)


class RandomScorer:
    def __init__(self, seed):
        self.seed = seed

    def fit(self, X):
        return self

    def score(self, X):
        return np.random.RandomState(self.seed).uniform(size=_n_rows(X))


class ColumnScorer:
    def __init__(self, feature_name, sign, feature_names):
        self.feature_name = feature_name
        self.sign = sign
        self.feature_names = list(feature_names)
        self.index = self.feature_names.index(feature_name)

    def fit(self, X):
        return self

    def score(self, X):
        column = X[:, self.index]
        if hasattr(column, "toarray"):
            column = column.toarray()
        return self.sign * np.asarray(column, dtype=float).ravel()


class SklearnScorer:
    def __init__(self, estimator, method, sign=-1):
        self.estimator = estimator
        self.method = method
        self.sign = sign

    def fit(self, X):
        self.estimator.fit(X)
        return self

    def score(self, X):
        values = getattr(self.estimator, self.method)(X)
        return self.sign * np.asarray(values, dtype=float).ravel()


MODEL_REGISTRY = {
    "random": lambda seed, feature_names, **params: RandomScorer(seed),
    "length": lambda seed, feature_names, **params: ColumnScorer("log_length", 1, feature_names),
    "neg_n_distinct": lambda seed, feature_names, **params: ColumnScorer("n_distinct", -1, feature_names),
    "unseen_ngram_ratio": lambda seed, feature_names, **params: ColumnScorer("unseen_ngram_ratio", 1, feature_names),
    "iforest": lambda seed, feature_names, **params: SklearnScorer(
        IsolationForest(random_state=seed, **params), "score_samples"
    ),
}
