import time
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM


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
        self.n_fit_rows_ = _n_rows(X)
        self.estimator.fit(X)
        return self

    def score(self, X):
        values = getattr(self.estimator, self.method)(X)
        return self.sign * np.asarray(values, dtype=float).ravel()


class KNNDistanceScorer:
    """Mean distance to the k nearest training rows."""

    def __init__(self, k=5, metric="euclidean", **kwargs):
        if kwargs:
            raise TypeError(f"unexpected parameters: {sorted(kwargs)}")
        self.k = int(k)
        self.metric = metric

    def fit(self, X):
        if self.k < 1 or self.k > _n_rows(X):
            raise ValueError("k must be between 1 and the number of training rows")
        self.n_fit_rows_ = _n_rows(X)
        self.neighbors_ = NearestNeighbors(n_neighbors=self.k, metric=self.metric)
        self.neighbors_.fit(X)
        return self

    def score(self, X):
        distances, _ = self.neighbors_.kneighbors(X, n_neighbors=self.k)
        return np.asarray(distances.mean(axis=1), dtype=float).ravel()


class PCAReconstructionScorer:
    """Reconstruction error using PCA for dense and TruncatedSVD for sparse data."""

    def __init__(self, variance=0.95, max_components=500, seed=0):
        if not 0 < variance <= 1:
            raise ValueError("variance must be in (0, 1]")
        if max_components < 1:
            raise ValueError("max_components must be positive")
        self.variance = float(variance)
        self.max_components = int(max_components)
        self.seed = int(seed)

    def fit(self, X):
        n_rows, n_features = X.shape
        self.n_fit_rows_ = _n_rows(X)
        if sparse.issparse(X):
            max_k = min(self.max_components, n_rows - 1, n_features - 1)
            if max_k < 1:
                raise ValueError("sparse PCA reconstruction requires at least 2 rows and features")
            self.reducer_ = TruncatedSVD(n_components=max_k, random_state=self.seed)
        else:
            max_k = min(n_rows, n_features)
            self.reducer_ = PCA(n_components=max_k, svd_solver="full", random_state=self.seed)

        self.reducer_.fit(X)
        cumulative = np.cumsum(self.reducer_.explained_variance_ratio_)
        reached = np.flatnonzero(cumulative >= self.variance)
        self.n_components_ = int(reached[0] + 1) if reached.size else len(cumulative)
        self.variance_reached_ = float(cumulative[self.n_components_ - 1])
        if not reached.size:
            warnings.warn(
                f"pca_recon: variance target {self.variance:g} not reached "
                f"(cap {max_k} components, reached {self.variance_reached_:.4f})",
                RuntimeWarning,
            )
        return self

    def score(self, X):
        components = self.reducer_.components_[:self.n_components_]
        reduced = np.asarray(self.reducer_.transform(X))[:, :self.n_components_]
        if isinstance(self.reducer_, PCA):
            reconstruction = reduced @ components + self.reducer_.mean_
        else:
            reconstruction = reduced @ components
        original = X.toarray() if sparse.issparse(X) else np.asarray(X)
        return np.einsum("ij,ij->i", original - reconstruction, original - reconstruction)


def _markov_factory(seed, feature_names, **params):
    from src.models import MarkovScorer

    # Representation C lists known training symbols only; reserve one more for UNK.
    return MarkovScorer(vocab_size=len(feature_names) + 1, **params)


def _hmm_factory(seed, feature_names, **params):
    from src.models import CategoricalHMMScorer

    return CategoricalHMMScorer(vocab_size=len(feature_names) + 1, random_state=seed, **params)


MODEL_REGISTRY = {
    "categorical_hmm": _hmm_factory,
    "markov": _markov_factory,
    "random": lambda seed, feature_names, **params: RandomScorer(seed),
    "length": lambda seed, feature_names, **params: ColumnScorer("log_length", 1, feature_names),
    "neg_n_distinct": lambda seed, feature_names, **params: ColumnScorer("n_distinct", -1, feature_names),
    "unseen_ngram_ratio": lambda seed, feature_names, **params: ColumnScorer("unseen_ngram_ratio", 1, feature_names),
    "iforest": lambda seed, feature_names, **params: SklearnScorer(
        IsolationForest(random_state=seed, **params), "score_samples"
    ),
    "ocsvm": lambda seed, feature_names, **params: SklearnScorer(
        OneClassSVM(kernel="rbf", **params), "decision_function", sign=-1
    ),
    "lof": lambda seed, feature_names, **params: SklearnScorer(
        LocalOutlierFactor(novelty=True, **params), "score_samples", sign=-1
    ),
    "gmm": lambda seed, feature_names, **params: SklearnScorer(
        GaussianMixture(random_state=seed, **params), "score_samples", sign=-1
    ),
    "knn_dist": lambda seed, feature_names, **params: KNNDistanceScorer(**params),
    "pca_recon": lambda seed, feature_names, **params: PCAReconstructionScorer(
        seed=seed, **params
    ),
}


def _self_test():
    import sys

    from src.config import SEEDS

    seed = SEEDS[0]
    rng = np.random.RandomState(seed)
    X_train = rng.normal(size=(160, 4))
    X_check = np.vstack([X_train[:12], np.full((1, 4), 12.0)])
    smoke_params = {
        "iforest": {"n_estimators": 100, "max_samples": "auto"},
        "ocsvm": {"nu": 0.05, "gamma": "scale"},
        "lof": {"n_neighbors": 20, "metric": "euclidean"},
        "gmm": {"n_components": 2, "covariance_type": "diag"},
        "knn_dist": {"k": 5, "metric": "euclidean"},
        "pca_recon": {"variance": 0.95},
    }

    for name, params in smoke_params.items():
        first = MODEL_REGISTRY[name](seed, [], **params).fit(X_train)
        first_scores = np.asarray(first.score(X_check), dtype=float)
        second = MODEL_REGISTRY[name](seed, [], **params).fit(X_train)
        second_scores = np.asarray(second.score(X_check), dtype=float)
        assert first_scores.ndim == 1 and first_scores.size == X_check.shape[0], name
        assert np.allclose(first_scores, second_scores), f"{name}: scores vary for same seed"
        train_scores = np.asarray(first.score(X_train), dtype=float)
        assert first_scores[-1] > np.median(train_scores), f"{name}: outlier not above train median"
        assert first.n_fit_rows_ == X_train.shape[0], name

    assert MODEL_REGISTRY["lof"](seed, []).estimator.novelty is True
    print("scorer self-tests passed: dimensions, direction, determinism, train-only fit, LOF novelty")

    from src.experiment import run_experiment

    experiment_module = sys.modules["src.experiment"]
    original_build_features = experiment_module.build_features
    try:
        # The runner's final=False path must score validation only.
        class ScoreAudit:
            def __init__(self):
                self.fit_rows = None
                self.score_rows = []

            def fit(self, X):
                self.fit_rows = _n_rows(X)
                return self

            def score(self, X):
                self.score_rows.append(_n_rows(X))
                return np.zeros(_n_rows(X))

        audit = ScoreAudit()
        audit_factory = lambda seed, feature_names, **params: audit
        MODEL_REGISTRY["_self_test_audit"] = audit_factory
        experiment_module.MODEL_REGISTRY["_self_test_audit"] = audit_factory
        with TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            audit_features = {
                "X_train": np.zeros((7, 2)), "X_val": np.zeros((5, 2)),
                "X_test": np.zeros((3, 2)), "y_val": np.array([0, 0, 0, 1, 1]),
                "y_test": np.array([0, 1, 0]),
                "attack_type_val": np.array(["normal", "normal", "normal", "attack", "attack"]),
                "attack_type_test": np.array(["normal", "attack", "normal"]),
                "ambiguous_val": np.zeros(5, dtype=bool),
                "ambiguous_test": np.zeros(3, dtype=bool),
                "seen_in_train_val": np.zeros(5, dtype=bool),
                "seen_in_train_test": np.zeros(3, dtype=bool),
                "feature_names": ["x", "y"],
            }
            experiment_module.build_features = lambda rep, seed, **opts: audit_features
            run_experiment(
                {"exp_id": "scoring_self_test", "seed": seed, "representation": "A",
                 "model": "_self_test_audit"},
                final=False, results_path=tmp / "results.csv", per_type_path=tmp / "per_type.csv",
            )
            assert audit.fit_rows == 7 and audit.score_rows == [5]
            print("run_experiment audit passed: fit rows=7; scored validation rows=5; test not scored")
            experiment_module.build_features = original_build_features

            # Real-data smoke runs: build_features / run_experiment own preprocessing and logging.
            for model, params in smoke_params.items():
                rep_opts = {"scaler": "standard"}
                if model in {"ocsvm", "lof", "knn_dist", "gmm"}:
                    rep_opts.update(reduction="svd", variance=0.95)
                config = {
                    "exp_id": "PHASE7_SMOKE", "dataset": "adfa", "seed": seed,
                    "representation": "A", "rep_opts": rep_opts,
                    "model": model, "model_params": params,
                    "notes": "Phase 7 seed-0 smoke; final=False; train/validation only",
                }
                started = time.perf_counter()
                rows = run_experiment(
                    config, final=False,
                    results_path=tmp / f"{model}_results.csv",
                    per_type_path=tmp / f"{model}_per_type.csv",
                )
                elapsed = time.perf_counter() - started
                novel_val = next(
                    row for row in rows
                    if row["eval_set"] == "val" and row["view"] == "novel"
                    and row["threshold_strategy"] == "pct99"
                )
                print(f"smoke {model}: runtime_s={elapsed:.3f}; novel-val ROC-AUC={novel_val['roc_auc']:.6f}")
    finally:
        experiment_module.build_features = original_build_features
        MODEL_REGISTRY.pop("_self_test_audit", None)
        experiment_module.MODEL_REGISTRY.pop("_self_test_audit", None)


if __name__ == "__main__":
    _self_test()
