"""Sequence scorers for integer traces encoded by the training vocabulary."""

import math
from collections import Counter
from numbers import Integral

import numpy as np

from src.features import transition_pairs


class MarkovScorer:
    """Deterministic add-alpha Markov model over IDs 0..vocab_size-1 (including UNK).

    Traces with fewer than order+1 tokens contribute no counts, even for backoff,
    and score 0.0: shortness alone is not evidence of anomalous transitions.
    """

    def __init__(self, vocab_size, order=2, alpha=0.1, backoff=False, aggregation="mean",
                 top_k=None, probability_threshold=None):
        if not isinstance(order, Integral) or order < 1:
            raise ValueError("order must be a positive integer")
        if not isinstance(vocab_size, Integral) or vocab_size < 1:
            raise ValueError("vocab_size must include UNK and be positive")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        if aggregation not in {"mean", "max", "top_k_mean", "fraction_below"}:
            raise ValueError(f"unknown aggregation: {aggregation}")
        if aggregation == "top_k_mean" and (not isinstance(top_k, Integral) or top_k < 1):
            raise ValueError("top_k must be a positive integer for top_k_mean")
        if aggregation == "fraction_below" and (
                probability_threshold is None or not 0 < probability_threshold < 1):
            raise ValueError("probability_threshold must be in (0, 1) for fraction_below")
        self.order = order
        self.vocab_size = vocab_size
        self.alpha = alpha
        self.backoff = backoff
        self.aggregation = aggregation
        self.top_k = top_k
        self._surprisal_cutoff = (-math.log(probability_threshold)
                                  if aggregation == "fraction_below" else None)

    def fit(self, X_train):
        orders = range(1, self.order + 1) if self.backoff else (self.order,)
        self.context_counts_ = {k: Counter() for k in orders}
        self.transition_counts_ = {k: Counter() for k in orders}
        for trace in X_train:
            if len(trace) <= self.order:
                continue
            for k in orders:
                pairs = transition_pairs(trace, k)
                self.transition_counts_[k].update(pairs)
                self.context_counts_[k].update(context for context, _ in pairs)
        return self

    def _surprisal(self, context, token):
        while True:
            k = len(context)
            total = self.context_counts_[k][context]
            if total or not self.backoff or k == 1:
                count = self.transition_counts_[k][context, token]
                return math.log(total + self.alpha * self.vocab_size) - math.log(count + self.alpha)
            context = context[1:]

    def transition_scores(self, trace):
        """Return one -log P per target token, starting at index `order`."""
        return np.fromiter((self._surprisal(context, token)
                            for context, token in transition_pairs(trace, self.order)), dtype=float)

    def score(self, X):
        return np.fromiter((self._aggregate(self.transition_scores(trace)) for trace in X), dtype=float)

    def _aggregate(self, scores):
        if not scores.size:
            return 0.0
        if self.aggregation == "max":
            return scores.max()
        if self.aggregation == "top_k_mean" and scores.size > self.top_k:
            return np.partition(scores, scores.size - self.top_k)[-self.top_k:].mean()
        if self.aggregation == "fraction_below":
            return np.mean(scores > self._surprisal_cutoff)
        return scores.mean()


class CategoricalHMMScorer:
    """Score encoded traces by negative HMM log-likelihood per symbol."""

    def __init__(self, vocab_size, random_state, n_components, n_iter=10, prior=1.01):
        from hmmlearn.hmm import CategoricalHMM

        # A prior above 1 keeps unseen symbols (including UNK) scoreable.
        self.estimator = CategoricalHMM(
            n_components=n_components, n_features=vocab_size, random_state=random_state,
            n_iter=n_iter, implementation="scaling", startprob_prior=prior,
            transmat_prior=prior, emissionprob_prior=prior,
        )
        self.random_state = random_state

    def fit(self, X_train):
        traces = [np.asarray(trace, dtype=int) for trace in X_train if len(trace)]
        if not traces:
            raise ValueError("HMM requires at least one nonempty training trace")
        lengths = [len(trace) for trace in traces]
        self.estimator.fit(np.concatenate(traces).reshape(-1, 1), lengths=lengths)
        monitor = self.estimator.monitor_
        history = monitor.history
        delta = history[-1] - history[-2] if len(history) >= 2 else float("nan")
        print(f"HMM seed={self.random_state} states={self.estimator.n_components} "
              f"iterations={monitor.iter}/{self.estimator.n_iter} train_loglik_delta={delta:.6f} "
              f"tol={monitor.tol:g} below_tol={0 <= delta < monitor.tol}", flush=True)
        return self

    def score(self, X):
        scores = np.fromiter((
            -self.estimator.score(np.asarray(trace, dtype=int).reshape(-1, 1)) / len(trace)
            if len(trace) else 0.0 for trace in X
        ), dtype=float)
        if not np.isfinite(scores).all():
            raise ValueError("HMM produced a non-finite trace score")
        return scores


def benchmark_lines():
    """Read the published novel validation AUCs without rounding them again."""
    from src.config import ROOT

    sources = (
        ("docs/FINDINGS.md", ("unseen_ngram_ratio", "novel"), 2, 3, "E0 unseen_ngram_ratio/B2"),
        ("reports/phase7_e1_leaderboard.md", ("E1", "pca_recon", "B2"), 4, 5, "E1 pca_recon/B2"),
    )
    for path, prefix, roc_col, pr_col, name in sources:
        for line_number, line in enumerate((ROOT / path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.startswith("|"):
                continue
            cells = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
            if tuple(cells[:len(prefix)]) == prefix:
                yield (f"{path}:{line_number} | {name} | ROC-AUC {cells[roc_col]} "
                       f"| PR-AUC {cells[pr_col]}")
                break
        else:
            raise ValueError(f"benchmark row not found in {path}: {name}")


def _self_test():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from time import perf_counter
    from unittest.mock import patch

    from src.config import SEEDS
    from src.experiment import run_experiment
    from src.features import Vocabulary
    from src.scoring import MODEL_REGISTRY
    from src.seq_features import build_sequence_features

    seed = SEEDS[0]
    raw = [[10, 20, 10, 20, 10], [20, 10, 20, 10, 20], [10, 10]]
    vocab = Vocabulary().fit(raw)
    train = [vocab.transform_trace(trace) for trace in raw]
    anomalous = vocab.transform_trace([90, 91, 92, 93])
    check = [train[0], train[-1], anomalous, []]
    params = dict(order=2, alpha=0.1, backoff=False, aggregation="mean")
    factory = MODEL_REGISTRY["markov"]
    scorer = factory(seed, vocab.tokens_, **params).fit(train)
    scores = scorer.score(check)
    assert scores.shape == (len(check),) and np.isfinite(scores).all()
    assert scores[2] > np.median(scorer.score(train))
    assert scores[1] == scores[3] == 0.0 and scorer.transition_scores(train[-1]).size == 0
    assert np.array_equal(scores, factory(seed, vocab.tokens_, **params).fit(train).score(check))
    assert np.allclose(scorer.transition_scores(anomalous), math.log(len(vocab) + 1))
    assert sum(scorer.context_counts_[2].values()) == 6
    backoff = factory(seed, vocab.tokens_, **dict(params, backoff=True)).fit(train)
    a, b = train[0][:2]
    assert backoff.context_counts_[1][(a,)] == 4
    assert math.isclose(backoff.transition_scores([a, a, b])[0], -math.log(4.1 / 4.3))
    print("PASS: one finite score per trace, anomaly direction, determinism, smoothing, backoff, short-trace policy")

    sample = -np.log([0.1, 0.001, 0.01])
    for opts, expected in (
        (dict(aggregation="max"), sample.max()),
        (dict(aggregation="top_k_mean", top_k=2), np.sort(sample)[-2:].mean()),
        (dict(aggregation="top_k_mean", top_k=5), sample.mean()),
        (dict(aggregation="fraction_below", probability_threshold=0.01), 1 / 3),
    ):
        model = MarkovScorer(vocab_size=3, **opts)
        assert np.isclose(model._aggregate(sample), expected)
        assert model.score([[1]])[0] == 0.0
    print("PASS: max, top-k mean (including fewer than k transitions), strict probability cutoff, short traces")

    fitted = []
    built = []

    def build(rep, seed):
        features = build_sequence_features(rep, seed)
        built.append(features)
        return features

    def audit_factory(seed, feature_names, **params):
        model = factory(seed, feature_names, **params)
        original_fit = model.fit

        def fit(X_train):
            fitted.append(X_train)
            return original_fit(X_train)

        model.fit = fit
        return model

    with TemporaryDirectory() as tmp, patch.dict(MODEL_REGISTRY, {"markov": audit_factory}):
        path = Path(tmp)
        start = perf_counter()
        rows = run_experiment(
            dict(exp_id="MARKOV_SMOKE", seed=seed, model="markov", representation="C", model_params=params),
            final=False, feature_builder=build, results_path=path / "results.csv",
            per_type_path=path / "results_per_type.csv",
        )
        elapsed = perf_counter() - start
    assert len(built) == len(fitted) == 1 and fitted[0] is built[0]["X_train"]
    assert len(rows) == 6 and all(row["eval_set"] == "val" for row in rows)
    print("PASS: run_experiment called fit exactly once with X_train and logged only validation rows to temporary CSVs")
    novel = next(row for row in rows if row["view"] == "novel" and row["threshold_strategy"] == "pct99")
    print("Novel validation benchmarks (mean ± SD over seeds 0–4):")
    for line in benchmark_lines():
        print(line)
    print(f"Markov/C smoke | seed={seed} order=2 alpha=0.1 backoff=off aggregation=mean | "
          f"runtime_s={elapsed:.3f} | ROC-AUC {novel['roc_auc']:.6f} | PR-AUC {novel['pr_auc']:.6f}")


if __name__ == "__main__":
    _self_test()
