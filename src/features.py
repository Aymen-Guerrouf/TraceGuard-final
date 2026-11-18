# src/features.py
import json
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler

from src.config import PROCESSED
from src.splits import load_split, seen_in_train

UNK = 0


def transition_pairs(seq, k):
    """(previous k ids, next id) for every i >= k. Short traces give an empty list."""
    return [(tuple(int(x) for x in seq[i - k:i]), int(seq[i])) for i in range(k, len(seq))]


class Vocabulary:
    """Syscall -> id mapping. Id 0 is reserved for UNK (unseen tokens)."""

    def fit(self, token_lists):
        tokens = sorted({t for toks in token_lists for t in toks})
        self.tokens_ = tokens
        self.token_to_id_ = {t: i + 1 for i, t in enumerate(tokens)}
        return self

    def transform_trace(self, tokens):
        return [self.token_to_id_.get(t, UNK) for t in tokens]

    def __len__(self):
        return len(self.tokens_)


class FrequencyVectorizer(BaseEstimator, TransformerMixin):
    """Representation A: relative syscall frequencies + shape features.

    X is a list of token lists. Output columns are
    [relative frequency of each vocab syscall] + [log(length), n_distinct, UNK ratio].
    UNK is excluded from the frequency columns, so frequency columns plus the
    UNK ratio sum to 1 for every non-empty trace.
    Everything (vocabulary, optional IDF) is fitted on the given X only.
    """

    def __init__(self, idf=False):
        self.idf = idf

    def fit(self, X, y=None):
        self.vocabulary_ = Vocabulary().fit(X)
        n = len(self.vocabulary_)
        if self.idf:
            df = np.zeros(n, dtype=float)
            for toks in X:
                for i in set(self.vocabulary_.transform_trace(toks)):
                    if i != UNK:
                        df[i - 1] += 1.0
            self.idf_ = np.log((1.0 + len(X)) / (1.0 + df)) + 1.0
        else:
            self.idf_ = None
        self.feature_names_ = np.array(
            [f"syscall_{t}" for t in self.vocabulary_.tokens_]
            + ["log_length", "n_distinct", "unk_ratio"]
        )
        return self

    def transform(self, X):
        X = list(X)
        n = len(self.vocabulary_)
        out = np.zeros((len(X), n + 3), dtype=float)
        for r, toks in enumerate(X):
            length = len(toks)
            denom = length if length > 0 else 1
            ids = self.vocabulary_.transform_trace(toks)
            counts = np.zeros(n, dtype=float)
            unk = 0
            for i in ids:
                if i == UNK:
                    unk += 1
                else:
                    counts[i - 1] += 1.0
            freq = counts / denom
            if self.idf_ is not None:
                freq = freq * self.idf_
            out[r, :n] = freq
            out[r, n] = np.log(denom) if length > 0 else 0.0
            out[r, n + 1] = float(len(set(ids)))
            out[r, n + 2] = unk / denom
        return out


class NgramVectorizer(BaseEstimator, TransformerMixin):
    """Representation B: top-K contiguous n-gram counts, optionally length-normalized.

    X is a list of token lists. N-grams are built on syscall ids (unseen -> UNK=0)
    inside a single trace only. N-grams containing UNK or outside the top-K are
    never counted. Everything (vocabulary, n-gram selection) is fitted on X only.
    """

    def __init__(self, n=2, top_k=1000, normalize=True, add_unseen_ratio=False):
        self.n = n
        self.top_k = top_k
        self.normalize = normalize
        self.add_unseen_ratio = add_unseen_ratio

    def fit(self, X, y=None):
        self.vocabulary_ = Vocabulary().fit(X)
        counts = Counter()
        for toks in X:
            ids = self.vocabulary_.transform_trace(toks)
            k = self.n
            counts.update(tuple(ids[i:i + k]) for i in range(len(ids) - k + 1))
        self._all_grams = set(counts)
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        self.ngrams_ = [gram for gram, _ in ranked[:self.top_k]]
        names = list(self.ngrams_)
        if self.add_unseen_ratio:
            names.append("unseen_ngram_ratio")
        self.feature_names_ = names
        self._col = {gram: j for j, gram in enumerate(self.ngrams_)}
        return self

    def transform(self, X):
        X = list(X)
        k = self.n
        ncols = self.top_k + (1 if self.add_unseen_ratio else 0)
        indptr, indices, data = [0], [], []
        for toks in X:
            ids = self.vocabulary_.transform_trace(toks)
            total = len(ids) - k + 1
            if total > 0:
                denom = total if self.normalize else 1
                counts = {}
                for i in range(total):
                    j = self._col.get(tuple(ids[i:i + k]))
                    if j is not None:
                        counts[j] = counts.get(j, 0) + 1
                for j in sorted(counts):
                    indices.append(j)
                    data.append(counts[j] / denom)
                if self.add_unseen_ratio:
                    unseen = sum(1 for i in range(total)
                                 if tuple(ids[i:i + k]) not in self._all_grams)
                    if unseen:
                        indices.append(self.top_k)
                        data.append(unseen / total)
            indptr.append(len(indices))
        return sparse.csr_matrix(
            (np.asarray(data, dtype=float),
             np.asarray(indices, dtype=np.int64),
             np.asarray(indptr, dtype=np.int64)),
            shape=(len(X), ncols),
        )

    def coverage(self, X_tokens):
        """Average per-trace share of n-grams that are among the selected top-K."""
        k = self.n
        shares = []
        for toks in X_tokens:
            ids = self.vocabulary_.transform_trace(toks)
            total = len(ids) - k + 1
            if total <= 0:
                shares.append(0.0)
                continue
            hit = sum(1 for i in range(total) if tuple(ids[i:i + k]) in self._col)
            shares.append(hit / total)
        return float(np.mean(shares)) if shares else 0.0


class HStackVectorizer(BaseEstimator, TransformerMixin):
    """[A columns | B columns] as one CSR matrix, both fitted on the same traces."""

    def __init__(self, n=2, top_k=1000, normalize=True, idf=False, add_unseen_ratio=False):
        self.n = n
        self.top_k = top_k
        self.normalize = normalize
        self.idf = idf
        self.add_unseen_ratio = add_unseen_ratio

    def fit(self, X, y=None):
        self.freq_ = FrequencyVectorizer(idf=self.idf).fit(X)
        self.ngram_ = NgramVectorizer(
            n=self.n, top_k=self.top_k, normalize=self.normalize,
            add_unseen_ratio=self.add_unseen_ratio,
        ).fit(X)
        self.feature_names_ = list(self.freq_.feature_names_) + list(self.ngram_.feature_names_)
        return self

    def transform(self, X):
        A = sparse.csr_matrix(self.freq_.transform(X))
        B = self.ngram_.transform(X)
        return sparse.hstack([A, B], format="csr")


class VarianceTargetReducer(BaseEstimator, TransformerMixin):
    """SVD/PCA keeping the smallest number of components that reaches `variance`."""

    def __init__(self, kind="svd", variance=0.95, random_state=0, max_components=500,
                 name=None):
        self.kind = kind
        self.variance = variance
        self.random_state = random_state
        self.max_components = max_components
        self.name = name

    def _make(self, n):
        if self.kind == "svd":
            return TruncatedSVD(n_components=n, random_state=self.random_state)
        if self.kind == "pca":
            return PCA(n_components=n, random_state=self.random_state)
        raise ValueError(f"unknown reducer kind {self.kind!r} (use 'svd' or 'pca')")

    def fit(self, X, y=None):
        if self.kind == "pca" and sparse.issparse(X):
            raise ValueError("PCA reduction needs a dense matrix; use reduction='svd' for sparse features")
        n_features = X.shape[1]
        max_k = max(1, min(n_features - 1, self.max_components))
        self._model = self._make(max_k).fit(X)
        cum = np.cumsum(self._model.explained_variance_ratio_)
        k = int(np.searchsorted(cum, self.variance, side="left")) + 1
        self.n_components_ = int(min(max(k, 1), max_k))
        self.n_samples_ = int(X.shape[0])
        self.cumulative_variance_ = float(cum[self.n_components_ - 1])
        self.explained_variance_reached_ = self.cumulative_variance_
        if cum[-1] + 1e-12 < self.variance:
            warnings.warn(
                f"{self.name or 'reducer'}: variance target {self.variance} not reached "
                f"(cap {max_k} components, reached {cum[-1]:.6f})")
        return self

    def transform(self, X):
        # Keep the first n_components_ columns of the fitted (capped) decomposition,
        # so cumulative_variance_ is the variance actually retained.
        return self._model.transform(X)[:, :self.n_components_]


def make_pipeline(rep, scaler="none", reduction="none", variance=0.95,
                  top_k=1000, add_unseen_ratio=False, seed=0, max_components=500):
    """Pipeline over raw token lists: vectorizer -> VarianceThreshold -> scaler -> reducer."""
    if rep == "A":
        vectorizer = FrequencyVectorizer()
        is_sparse = False
    elif rep in ("B2", "B3"):
        vectorizer = NgramVectorizer(n=2 if rep == "B2" else 3, top_k=top_k,
                                     add_unseen_ratio=add_unseen_ratio)
        is_sparse = True
    elif rep in ("AB2", "AB3"):
        vectorizer = HStackVectorizer(n=2 if rep == "AB2" else 3, top_k=top_k,
                                      add_unseen_ratio=add_unseen_ratio)
        is_sparse = True
    else:
        raise NotImplementedError(
            f"representation {rep!r} is not supported by make_pipeline (A, B2, B3, AB2, AB3)")

    steps = [("vectorizer", vectorizer), ("variance", VarianceThreshold(0.0))]
    if scaler == "standard":
        steps.append(("scaler", StandardScaler(with_mean=not is_sparse)))
    elif scaler == "maxabs":
        steps.append(("scaler", MaxAbsScaler()))
    elif scaler != "none":
        raise ValueError(f"unknown scaler {scaler!r} (none, standard, maxabs)")

    if reduction == "svd":
        steps.append(("reduction", VarianceTargetReducer(
            kind="svd", variance=variance, random_state=seed,
            max_components=max_components, name=rep)))
    elif reduction == "pca":
        if is_sparse:
            raise ValueError(
                f"PCA reduction needs dense input, but {rep} is sparse; use reduction='svd'")
        steps.append(("reduction", VarianceTargetReducer(
            kind="pca", variance=variance, random_state=seed,
            max_components=max_components, name=rep)))
    elif reduction != "none":
        raise ValueError(f"unknown reduction {reduction!r} (none, svd, pca)")
    return Pipeline(steps)


def _pipeline_feature_names(pipe, n_out, reduction):
    if reduction != "none":
        return np.array([f"{reduction}_{i}" for i in range(n_out)])
    names = getattr(pipe.named_steps["vectorizer"], "feature_names_", None)
    if names is None:
        return np.array([f"f{i}" for i in range(n_out)])
    names = list(names)
    vt = pipe.named_steps.get("variance")
    if vt is not None and len(names) == vt.get_support().size:
        names = [n for n, keep in zip(names, vt.get_support()) if keep]
    if len(names) != n_out:
        return np.array([f"f{i}" for i in range(n_out)])
    return np.asarray(names)


def _pipeline_tag(top_k, scaler, reduction, variance, add_unseen_ratio):
    parts = []
    if top_k is not None:
        parts.append(f"k{top_k}")
    if add_unseen_ratio:
        parts.append("u1")
    parts.append(f"s{scaler}")
    parts.append(f"r{reduction}")
    if reduction != "none":
        parts.append(f"v{int(round(variance * 100))}")
    return "_".join(parts)


def _cache_matrix(base, X_train, X_val, X_test, y_val, y_test, options):
    base.with_suffix(".json").write_text(json.dumps({
        "n_train": int(X_train.shape[0]),
        "n_val": int(X_val.shape[0]),
        "n_test": int(X_test.shape[0]),
        "options": options,
    }))
    if sparse.issparse(X_train):
        stacked = sparse.vstack([X_train, X_val, X_test], format="csr")
        sparse.save_npz(base.with_suffix(".npz"), stacked)
    else:
        np.savez_compressed(
            base.with_suffix(".npz"),
            X_train=X_train, X_val=X_val, X_test=X_test,
            y_val=y_val, y_test=y_test,
        )


def build_features(rep, seed, df=None, **opts):
    """Return train/val/test matrices (A, B2, B3, C, AB2 or AB3) plus labels and metadata."""
    if rep not in ("A", "B2", "B3", "C", "AB2", "AB3"):
        raise NotImplementedError(
            f"representation {rep!r} is not implemented yet (A, B2, B3, C, AB2, AB3)")
    if df is None:
        df = pd.read_pickle(PROCESSED / "adfa_traces.pkl")

    sp = load_split(df, seed)
    tr = df.tokens.iloc[sp["train"]].tolist()
    va = df.tokens.iloc[sp["val"]].tolist()
    te = df.tokens.iloc[sp["test"]].tolist()

    if rep == "C":
        vocab = Vocabulary().fit(tr)
        X_train = [np.asarray(vocab.transform_trace(t), dtype=int) for t in tr]
        X_val = [np.asarray(vocab.transform_trace(t), dtype=int) for t in va]
        X_test = [np.asarray(vocab.transform_trace(t), dtype=int) for t in te]
        transformer = vocab
        feature_names = np.array(vocab.tokens_)
    else:
        scaler = opts.pop("scaler", "none")
        reduction = opts.pop("reduction", "none")
        variance = float(opts.pop("variance", 0.95))
        top_k = int(opts.pop("top_k", 1000)) if rep in ("B2", "B3", "AB2", "AB3") else None
        add_unseen = bool(opts.pop("add_unseen_ratio", False))
        max_components = int(opts.pop("max_components", 500))
        use_pipeline = scaler != "none" or reduction != "none"

        if use_pipeline:
            transformer = make_pipeline(
                rep, scaler=scaler, reduction=reduction, variance=variance,
                top_k=1000 if top_k is None else top_k,
                add_unseen_ratio=add_unseen, seed=seed,
                max_components=max_components,
            )
            transformer.fit(tr)
            X_train = transformer.transform(tr)
            X_val = transformer.transform(va)
            X_test = transformer.transform(te)
            feature_names = _pipeline_feature_names(transformer, X_train.shape[1], reduction)
        else:
            if rep == "A":
                transformer = FrequencyVectorizer(**opts)
            elif rep.startswith("AB"):
                transformer = HStackVectorizer(
                    n=2 if rep == "AB2" else 3, top_k=top_k,
                    add_unseen_ratio=add_unseen, **opts)
            else:
                transformer = NgramVectorizer(
                    n=2 if rep == "B2" else 3, top_k=top_k,
                    add_unseen_ratio=add_unseen, **opts)
            transformer.fit(tr)
            X_train = transformer.transform(tr)
            X_val = transformer.transform(va)
            X_test = transformer.transform(te)
            feature_names = transformer.feature_names_

    out = {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_val": df.label.values[sp["val"]],
        "y_test": df.label.values[sp["test"]],
        "attack_type_val": df.attack_type.values[sp["val"]],
        "attack_type_test": df.attack_type.values[sp["test"]],
        "ambiguous_val": df.ambiguous.values[sp["val"]],
        "ambiguous_test": df.ambiguous.values[sp["test"]],
        "seen_in_train_val": seen_in_train(df, sp, "val"),
        "seen_in_train_test": seen_in_train(df, sp, "test"),
        "feature_names": feature_names,
        "transformer": transformer,
    }

    if rep == "C":
        return out                       # representation C is not cached

    PROCESSED.mkdir(parents=True, exist_ok=True)
    options = {
        "rep": rep, "scaler": scaler, "reduction": reduction, "variance": variance,
        "top_k": top_k, "add_unseen_ratio": add_unseen,
        "max_components": max_components,
    }
    if use_pipeline and reduction != "none":
        options["explained_variance_reached"] = float(
            transformer.named_steps["reduction"].explained_variance_reached_)
    if use_pipeline:
        base = PROCESSED / (
            f"features_{rep}_{_pipeline_tag(top_k, scaler, reduction, variance, add_unseen)}_{seed}")
    elif rep == "A":
        base = PROCESSED / f"features_A_{seed}"
    else:
        tag = "_u1" if add_unseen else ""
        base = PROCESSED / f"features_{rep}_k{top_k}{tag}_{seed}"
    _cache_matrix(base, X_train, X_val, X_test, out["y_val"], out["y_test"], options)
    return out


def _self_test():
    from src.config import SEEDS

    df = pd.read_pickle(PROCESSED / "adfa_traces.pkl")
    seed = SEEDS[0]
    sp = load_split(df, seed)
    train_tokens = df.tokens.iloc[sp["train"]].tolist()
    val_tokens = df.tokens.iloc[sp["val"]].tolist()
    test_tokens = df.tokens.iloc[sp["test"]].tolist()
    train_set = {t for toks in train_tokens for t in toks}

    feats = build_features("A", seed, df=df)
    tr = feats["transformer"]
    vocab = tr.vocabulary_
    n_v = len(vocab)

    # vocabulary comes from train only; unseen val/test tokens map to UNK
    assert set(vocab.tokens_) <= train_set
    probe_set = ({t for toks in val_tokens for t in toks}
                 | {t for toks in test_tokens for t in toks}) - train_set
    assert probe_set, "expected at least one syscall unseen in train"
    probe = sorted(probe_set)[0]
    assert vocab.transform_trace([probe]) == [UNK]
    assert len(vocab) == n_v

    # frequencies + UNK ratio sum to 1
    for name in ("X_train", "X_val", "X_test"):
        X = feats[name]
        assert np.allclose(X[:, :n_v].sum(axis=1) + X[:, -1], 1.0, atol=1e-9), name

    # no NaN/inf, consistent shapes
    for name, n in (("X_train", len(sp["train"])), ("X_val", len(sp["val"])), ("X_test", len(sp["test"]))):
        X = feats[name]
        assert X.shape == (n, n_v + 3), (name, X.shape)
        assert np.isfinite(X).all(), name

    # deterministic fit
    tr2 = FrequencyVectorizer().fit(train_tokens)
    assert np.array_equal(tr2.transform(train_tokens), feats["X_train"])

    # train matrix rows are exactly the split's train indices; no val/test rows
    assert set(sp["train"]).isdisjoint(sp["val"]) and set(sp["train"]).isdisjoint(sp["test"])
    assert len(feats["X_train"]) == len(sp["train"])
    assert np.array_equal(tr.transform(train_tokens), feats["X_train"])

    print(f"seed: {seed}")
    print(f"|V|: {n_v}")
    print(f"X_train: {feats['X_train'].shape}")
    print(f"X_val:   {feats['X_val'].shape}")
    print(f"X_test:  {feats['X_test'].shape}")
    print(f"zero share in X_train: {(feats['X_train'] == 0).mean():.4f}")

    def n_unk(tokens_list):
        return sum(any(i == UNK for i in vocab.transform_trace(t)) for t in tokens_list)

    print(f"val traces with >=1 UNK:  {n_unk(val_tokens)}/{len(val_tokens)}")
    print(f"test traces with >=1 UNK: {n_unk(test_tokens)}/{len(test_tokens)}")
    print(f"distinct val/test syscalls unseen in train: {len(probe_set)}")
    print("all representation A checks passed")

    # --- representation C: raw id sequences ---
    featsC = build_features("C", seed, df=df)
    vocabC = featsC["transformer"]
    n_vc = len(vocabC)
    assert n_vc == n_v
    assert vocabC.transform_trace([sorted(probe_set)[0]]) == [UNK]
    for name, tokens in (("X_train", train_tokens), ("X_val", val_tokens), ("X_test", test_tokens)):
        X = featsC[name]
        assert len(X) == len(tokens)
        for seq, toks in zip(X, tokens):
            assert isinstance(seq, np.ndarray)
            assert np.issubdtype(seq.dtype, np.integer)
            assert len(seq) == len(toks)
            if len(seq):
                assert seq.min() >= 0 and seq.max() <= n_vc
            for i, t in enumerate(toks):
                if t not in train_set:
                    assert seq[i] == UNK
    assert transition_pairs(np.array([1, 2]), 5) == []
    assert transition_pairs(np.array([], dtype=int), 1) == []
    pair_totals = {}
    for k in (1, 2, 3, 5):
        total = 0
        for seq, toks in zip(featsC["X_train"], train_tokens):
            pairs = transition_pairs(seq, k)
            assert len(pairs) == max(0, len(toks) - k)
            total += len(pairs)
        pair_totals[k] = total
    print(f"\n[representation C] seed {seed}")
    print(f"|V|: {n_vc}")
    print(f"train sequences: {len(featsC['X_train'])}")
    for k in (1, 2, 3, 5):
        print(f"total train transition pairs (k={k}): {pair_totals[k]}")
    print("all representation C checks passed")

    for n in (2, 3):
        for top_k in (500, 1000, 2000):
            rep = f"B{n}"
            feats = build_features(rep, seed, df=df, top_k=top_k)
            tr = feats["transformer"]
            vocab = tr.vocabulary_

            ids_train = [vocab.transform_trace(t) for t in train_tokens]
            train_grams = {tuple(ids[i:i + n]) for ids in ids_train
                           for i in range(len(ids) - n + 1)}

            for name, expected in (("X_train", len(sp["train"])),
                                   ("X_val", len(sp["val"])),
                                   ("X_test", len(sp["test"]))):
                X = feats[name]
                assert sparse.isspmatrix_csr(X)
                assert X.shape == (expected, top_k), (name, X.shape)
                assert np.isfinite(X.data).all(), name
                rs = np.asarray(X.sum(axis=1)).ravel()
                assert (rs <= 1.0 + 1e-9).all(), name
                assert (rs >= 0.0).all(), name

            assert all(g in train_grams for g in tr.feature_names_)
            assert len(tr.feature_names_) <= top_k

            tr2 = NgramVectorizer(n=n, top_k=top_k).fit(train_tokens)
            assert tr2.feature_names_ == tr.feature_names_

            short = tr.transform([[train_tokens[0][0]]])
            assert short.shape == (1, top_k)
            assert short.nnz == 0

            base = PROCESSED / f"features_{rep}_k{top_k}_{seed}"
            meta = json.loads(base.with_suffix(".json").read_text())
            cached = sparse.load_npz(base.with_suffix(".npz"))
            assert (meta["n_train"], meta["n_val"], meta["n_test"]) == (
                len(sp["train"]), len(sp["val"]), len(sp["test"]))
            assert cached.shape == (
                meta["n_train"] + meta["n_val"] + meta["n_test"], top_k)

            X_train = feats["X_train"]
            zero_share = 1.0 - X_train.nnz / (X_train.shape[0] * X_train.shape[1])
            print(f"\n[{rep} top_k={top_k}] seed {seed}")
            print(f"distinct n-grams in train: {len(train_grams)}")
            print(f"X_train: {X_train.shape}  X_val: {feats['X_val'].shape}  X_test: {feats['X_test'].shape}")
            print(f"zero share in X_train: {zero_share:.4f}")
            print(f"mean coverage train/val/test: "
                  f"{tr.coverage(train_tokens):.4f} / "
                  f"{tr.coverage(val_tokens):.4f} / "
                  f"{tr.coverage(test_tokens):.4f}")

    print("\nall representation B checks passed")

    # --- stacked A + B ---
    for n in (2, 3):
        rep = f"AB{n}"
        top_k = 1000
        featsAB = build_features(rep, seed, df=df, top_k=top_k)
        fv = FrequencyVectorizer().fit(train_tokens)
        nA = fv.transform(train_tokens).shape[1]
        nv = NgramVectorizer(n=n, top_k=top_k).fit(train_tokens)
        for name, tokens, expected in (("X_train", train_tokens, len(sp["train"])),
                                       ("X_val", val_tokens, len(sp["val"])),
                                       ("X_test", test_tokens, len(sp["test"]))):
            X = featsAB[name]
            assert sparse.isspmatrix_csr(X)
            assert X.shape == (expected, nA + top_k), (name, X.shape)
            assert np.allclose(X[:, :nA].toarray(), fv.transform(tokens))
            assert np.allclose(X[:, nA:].toarray(), nv.transform(tokens).toarray())

        Xt = featsAB["X_train"]
        zero_share = 1.0 - Xt.nnz / (Xt.shape[0] * Xt.shape[1])
        base = PROCESSED / f"features_{rep}_k{top_k}_{seed}"
        meta = json.loads(base.with_suffix(".json").read_text())
        cached = sparse.load_npz(base.with_suffix(".npz"))
        assert (meta["n_train"], meta["n_val"], meta["n_test"]) == (
            len(sp["train"]), len(sp["val"]), len(sp["test"]))
        assert cached.shape == (
            meta["n_train"] + meta["n_val"] + meta["n_test"], nA + top_k)
        print(f"\n[{rep} top_k={top_k}] seed {seed}")
        print(f"A columns: {nA}  B columns: {top_k}")
        print(f"X_train: {Xt.shape}  X_val: {featsAB['X_val'].shape}  X_test: {featsAB['X_test'].shape}")
        print(f"zero share in X_train: {zero_share:.4f}")
    print("\nall AB checks passed")

    # --- add_unseen_ratio ---
    base = build_features("B2", seed, df=df, top_k=1000)
    un = build_features("B2", seed, df=df, top_k=1000, add_unseen_ratio=True)
    assert base["X_train"].shape[1] == 1000
    assert un["X_train"].shape[1] == 1001
    assert un["feature_names"][-1] == "unseen_ngram_ratio"
    col = np.asarray(un["X_train"][:, -1].toarray()).ravel()
    assert col.size == len(sp["train"]) and np.all(col == 0.0)
    short_un = un["transformer"].transform([[train_tokens[0][0]]])
    assert short_un.shape == (1, 1001)
    assert np.asarray(short_un[:, -1].toarray()).ravel()[0] == 0.0
    base_false = build_features("B2", seed, df=df, top_k=1000, add_unseen_ratio=False)
    assert (base["X_train"] != base_false["X_train"]).nnz == 0
    assert base["feature_names"] == base_false["feature_names"]
    print("\nall add_unseen_ratio checks passed")

    print("\n[unseen n-gram ratio on val, mean per attack type]")
    for n in (2, 3):
        for top_k in (1000, 2000):
            rep = f"B{n}"
            f = build_features(rep, seed, df=df, top_k=top_k, add_unseen_ratio=True)
            col = np.asarray(f["X_val"][:, -1].toarray()).ravel()
            types = f["attack_type_val"]
            means = {t: float(col[types == t].mean()) for t in sorted(set(types))}
            print(f"{rep} top_k={top_k}: "
                  + ", ".join(f"{t}={means[t]:.4f}" for t in means))

    # --- preprocessing pipeline: component counts ---
    print("\n[reduced component counts, seed 0]")
    configs = [("A", None, "pca"), ("B2", 1000, "svd"),
               ("B3", 2000, "svd"), ("AB2", 1000, "svd")]
    for rep, tk, red in configs:
        ncomps = {}
        for var in (0.90, 0.95, 0.99):
            kw = {"reduction": red, "variance": var}
            if tk is not None:
                kw["top_k"] = tk
            f = build_features(rep, seed, df=df, **kw)
            ncomps[var] = f["transformer"].named_steps["reduction"].n_components_
        label = rep if tk is None else f"{rep} top_k={tk}"
        print(f"{label} {red.upper()}: "
              f"0.90 -> {ncomps[0.90]}, 0.95 -> {ncomps[0.95]}, 0.99 -> {ncomps[0.99]}")

    # --- pipeline leakage / correctness ---
    print("\n[pipeline leakage / correctness checks]")
    for rep, tk, red in (("A", None, "pca"), ("B2", 1000, "svd")):
        kw = {"scaler": "standard", "reduction": red, "variance": 0.95}
        if tk is not None:
            kw["top_k"] = tk
        f = build_features(rep, seed, df=df, **kw)
        pipe = f["transformer"]
        scaler_step = pipe.named_steps["scaler"]
        red_step = pipe.named_steps["reduction"]
        assert scaler_step.n_samples_seen_ == len(sp["train"])
        assert red_step.n_samples_ == len(sp["train"])
        assert red_step.cumulative_variance_ >= 0.95 - 1e-12

        for name, tokens in (("X_train", train_tokens),
                             ("X_val", val_tokens),
                             ("X_test", test_tokens)):
            X = f[name]
            arr = X.toarray() if sparse.issparse(X) else np.asarray(X)
            assert np.isfinite(arr).all(), name
            assert arr.shape == (len(tokens), red_step.n_components_), name

        v1 = pipe.transform(val_tokens)
        _ = pipe.transform(test_tokens)
        v2 = pipe.transform(val_tokens)
        if sparse.issparse(v1):
            assert (v1 != v2).nnz == 0
        else:
            assert np.array_equal(v1, v2)

        f2 = build_features(rep, seed, df=df, **kw)
        a1 = f["X_train"].toarray() if sparse.issparse(f["X_train"]) else np.asarray(f["X_train"])
        a2 = f2["X_train"].toarray() if sparse.issparse(f2["X_train"]) else np.asarray(f2["X_train"])
        assert np.array_equal(a1, a2)

        label = rep if tk is None else f"{rep} top_k={tk}"
        print(f"{label} {red} 0.95: scaler n_samples_seen_={scaler_step.n_samples_seen_}, "
              f"reducer n_samples_={red_step.n_samples_}, "
              f"n_components={red_step.n_components_}, "
              f"cumulative_variance={red_step.cumulative_variance_:.6f}")
    print("all pipeline checks passed")

    # --- A with standard scaler: first 5 columns ---
    fA = build_features("A", seed, df=df, scaler="standard")
    Xtr = fA["X_train"].toarray() if sparse.issparse(fA["X_train"]) else np.asarray(fA["X_train"])
    Xva = fA["X_val"].toarray() if sparse.issparse(fA["X_val"]) else np.asarray(fA["X_val"])
    print("\n[A scaler=standard] first 5 output columns (train / val)")
    print(f"{'column':<14}{'train_mean':>12}{'train_std':>12}{'val_mean':>12}{'val_std':>12}")
    for j in range(5):
        name = str(fA["feature_names"][j])
        print(f"{name:<14}{Xtr[:, j].mean():>12.6f}{Xtr[:, j].std():>12.6f}"
              f"{Xva[:, j].mean():>12.6f}{Xva[:, j].std():>12.6f}")


if __name__ == "__main__":
    _self_test()
