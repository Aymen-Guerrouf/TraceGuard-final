"""Model zoo for TraceGuard — every detector follows the Phase-6 convention.

    model.fit(X, tokens=None)   -> self      (fit on TRAIN NORMAL data only)
    model.score(X, tokens=None) -> np.ndarray (higher = more anomalous)

`X` is the feature matrix from src.features.build_features; `tokens` carries raw
sequences for models that want them (trivial scorers; Markov in Phase 8).

All hyperparameters are plain JSON-serializable values so they round-trip through
run_experiment -> reports/results.csv (hyperparams_json column).

Models (plan §7.2-7.3)
----------------------
  iforest   Isolation Forest            (-score_samples)          A, B2
  ocsvm     One-Class SVM, RBF         (-decision_function)      A/B2 + SVD
  lof       Local Outlier Factor       (-score_samples)          A/B2 + SVD
  knn       kNN distance               (mean dist to k NN)       A/B2 + SVD
  pca_recon PCA reconstruction error   (||x - x̂||²)              A, B2
  gmm       Gaussian Mixture           (-log-likelihood)         A/B2 + SVD
  random / length / n_distinct         trivial scorers (framework sanity)

Sign flips: sklearn's outlier models return "higher = more normal", so scores
are negated to match our convention.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM

__all__ = [
    "BaseScorer", "RandomScorer", "LengthScorer", "NDistinctScorer", "SklearnScorer",
    "IForestScorer", "OCSVMScorer", "LOFScorer", "KNNScorer", "PCAReconScorer",
    "GMMScorer", "MODEL_REGISTRY", "make_model",
]


def _n_rows(X) -> int:
    """Row count of a dense array, sparse matrix or list."""
    return X.shape[0] if hasattr(X, "shape") else len(X)


def _dense(X) -> np.ndarray:
    return X.toarray() if sp.issparse(X) else np.asarray(X, dtype=float)


# =========================================================================== #
# base contract + trivial scorers (framework sanity, Phase 6)
# =========================================================================== #
class BaseScorer:
    """Minimal contract: fit on train normals, score anything (higher = weirder)."""

    name = "base"

    def fit(self, X, tokens=None, **kw):
        return self

    def score(self, X, tokens=None, **kw):
        raise NotImplementedError


class RandomScorer(BaseScorer):
    """Uniform random scores. Framework sanity: ROC-AUC must come out ~0.5."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.rng_ = np.random.RandomState(seed)

    def score(self, X, tokens=None, **kw):
        return self.rng_.uniform(size=_n_rows(X))


class LengthScorer(BaseScorer):
    """score = trace length (raw call count). Trivial 'more happening = weirder'."""

    name = "length"

    def score(self, X, tokens=None, **kw):
        return np.asarray([len(t) for t in tokens], dtype=float)


class NDistinctScorer(BaseScorer):
    """score = -number of distinct syscalls (attacks were lower-diversity in EDA)."""

    name = "n_distinct"

    def score(self, X, tokens=None, **kw):
        return np.asarray([-len(set(t)) for t in tokens], dtype=float)


class SklearnScorer(BaseScorer):
    """Generic adapter for sklearn outlier estimators (native score is
    'higher = MORE normal', hence the sign flip):

        SklearnScorer(lambda: IsolationForest(...), method="score_samples")
    """

    name = "sklearn"

    def __init__(self, factory, method: str = "decision_function"):
        self.factory = factory
        self.method = method
        self.name = f"sklearn:{type(factory()).__name__}"

    def fit(self, X, tokens=None, **kw):
        self.est_ = self.factory()
        self.est_.fit(X)
        return self

    def score(self, X, tokens=None, **kw):
        return -np.asarray(getattr(self.est_, self.method)(X), dtype=float)


# =========================================================================== #
# one-class detectors (Phase 7)
# =========================================================================== #
class IForestScorer(BaseScorer):
    """Isolation Forest. Score = -score_samples (higher = more isolated).

    contamination is irrelevant here (affects only the internal decision
    offset, not score_samples ranking) — thresholds are chosen separately.
    """

    name = "iforest"

    def __init__(self, n_estimators: int = 100, max_samples="auto", random_state: int = 0):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X, tokens=None, **kw):
        self.est_ = IsolationForest(
            n_estimators=self.n_estimators, max_samples=self.max_samples,
            contamination="auto", random_state=self.random_state, n_jobs=-1,
        ).fit(X)
        return self

    def score(self, X, tokens=None, **kw):
        return -np.asarray(self.est_.score_samples(X), dtype=float)


class OCSVMScorer(BaseScorer):
    """One-Class SVM, RBF kernel. Score = -decision_function (outside boundary = high).

    Fit on SVD-reduced features (curse of dimensionality); nu = upper bound on
    the fraction of training outliers allowed.
    """

    name = "ocsvm"

    def __init__(self, nu: float = 0.05, gamma="scale", tol: float = 1e-3, cache_size: int = 200):
        self.nu = nu
        self.gamma = gamma
        self.tol = tol
        self.cache_size = cache_size

    def fit(self, X, tokens=None, **kw):
        self.est_ = OneClassSVM(kernel="rbf", nu=self.nu, gamma=self.gamma,
                                tol=self.tol, cache_size=self.cache_size).fit(_dense(X))
        return self

    def score(self, X, tokens=None, **kw):
        return -np.asarray(self.est_.decision_function(_dense(X)), dtype=float)


class LOFScorer(BaseScorer):
    """Local Outlier Factor in novelty mode (score unseen data vs train normals).

    Score = -score_samples (higher LOF ratio = more outlying). Local density
    detector: flags traces whose neighborhood density differs from their
    neighbors'.
    """

    name = "lof"

    def __init__(self, n_neighbors: int = 20, metric: str = "euclidean"):
        self.n_neighbors = n_neighbors
        self.metric = metric

    def fit(self, X, tokens=None, **kw):
        self.est_ = LocalOutlierFactor(
            n_neighbors=self.n_neighbors, metric=self.metric,
            novelty=True, n_jobs=-1).fit(X)
        return self

    def score(self, X, tokens=None, **kw):
        return -np.asarray(self.est_.score_samples(X), dtype=float)


class KNNScorer(BaseScorer):
    """kNN distance score: mean distance to the k nearest TRAIN-NORMAL traces."""

    name = "knn"

    def __init__(self, k: int = 5, metric: str = "euclidean"):
        self.k = k
        self.metric = metric

    def fit(self, X, tokens=None, **kw):
        self.nn_ = NearestNeighbors(n_neighbors=self.k, metric=self.metric).fit(X)
        return self

    def score(self, X, tokens=None, **kw):
        d, _ = self.nn_.kneighbors(X)
        return d.mean(axis=1)


class PCAReconScorer(BaseScorer):
    """PCA reconstruction error: fit full PCA on train normals, keep components
    up to an explained-variance target (plan grid: 90/95/99%), score = ||x - x̂||².
    `max_components=None` keeps the full rank so the variance target is exact.
    """

    name = "pca_recon"

    def __init__(self, var_target: float = 0.95, max_components: int | None = None,
                 random_state: int = 0):
        self.var_target = var_target
        self.max_components = max_components
        self.random_state = random_state

    def fit(self, X, tokens=None, **kw):
        Xd = _dense(X)
        cap = Xd.shape[1] if self.max_components is None else self.max_components
        k = int(min(cap, Xd.shape[1], Xd.shape[0]))
        pca = PCA(n_components=k, svd_solver="full", random_state=self.random_state).fit(Xd)
        cum = np.cumsum(pca.explained_variance_ratio_)
        self.k_ = max(1, int(np.searchsorted(cum, self.var_target) + 1))
        self.mean_ = pca.mean_
        self.components_ = pca.components_  # (k, d); we use only the first k_
        return self

    def score(self, X, tokens=None, **kw):
        Xd = _dense(X)
        Xc = Xd - self.mean_
        W = self.components_[: self.k_]
        Xr = (Xc @ W.T) @ W + self.mean_
        return ((Xd - Xr) ** 2).sum(axis=1)


class GMMScorer(BaseScorer):
    """Gaussian Mixture on (SVD-reduced) features. Score = -log-likelihood:
    traces improbable under the fitted normal density score high.
    """

    name = "gmm"

    def __init__(self, n_components: int = 4, covariance_type: str = "diag",
                 reg_covar: float = 1e-5, random_state: int = 0):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.reg_covar = reg_covar
        self.random_state = random_state

    def fit(self, X, tokens=None, **kw):
        self.gmm_ = GaussianMixture(
            n_components=self.n_components, covariance_type=self.covariance_type,
            reg_covar=self.reg_covar, random_state=self.random_state,
            max_iter=200).fit(_dense(X))
        return self

    def score(self, X, tokens=None, **kw):
        return -np.asarray(self.gmm_.score_samples(_dense(X)), dtype=float)


# =========================================================================== #
# registry — new models plug in here and immediately work with run_experiment
# =========================================================================== #
MODEL_REGISTRY: dict[str, callable] = {
    "random": lambda p: RandomScorer(**p),
    "length": lambda p: LengthScorer(),
    "n_distinct": lambda p: NDistinctScorer(),
    "sklearn": lambda p: SklearnScorer(**p),
    "iforest": lambda p: IForestScorer(**p),
    "ocsvm": lambda p: OCSVMScorer(**p),
    "lof": lambda p: LOFScorer(**p),
    "knn": lambda p: KNNScorer(**p),
    "pca_recon": lambda p: PCAReconScorer(**p),
    "gmm": lambda p: GMMScorer(**p),
}


def make_model(name: str, params: dict | None = None):
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model {name!r}; registered: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](params or {})
