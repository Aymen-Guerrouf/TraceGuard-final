"""Feature engineering for TraceGuard (Phase 4).

Everything is an sklearn-compatible transformer fitted on TRAIN ONLY, so the
same code runs in notebooks, experiments and the deployed app.

Representations (plan §6.2)
---------------------------
- "A"      relative-frequency vector over the train vocabulary + UNK column,
           + extras [log1p(length), n_distinct, unk_ratio]; optional IDF weighting
           (rep key "A_idf") fit on train.
- "B2"/"B3" n-gram (n=2/3) relative counts, top-K n-grams by train frequency.
- "C"      UNK-mapped raw token sequences (for Markov / HMM models, Phase 8).

Scaling: "none" | "standard" | "maxabs" (fit on train only).
Reduction: None | "svd90"/"svd95"/"svd99" (TruncatedSVD to a variance target).

Public API
----------
- TraceRepresenter(rep="A", use_idf=False, ngram_n=2, top_k=1000) : fit/transform
- make_scaler(name), VarianceReducer(target)                       : wrappers
- build_pipeline(config)                                           : sklearn Pipeline
- build_features(rep="A", seed=0, ...) -> dict                     : fit on train,
  transform val/test, cache to data/processed/ and return matrices.

Usage:
    feats = build_features(rep="B2", seed=0)
    X_tr, X_va, X_te = feats["X_train"], feats["X_val"], feats["X_test"]
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.data import PROCESSED_DIR, SPLITS_DIR, get_frames, subsample_train_ids

REP_KEYS = ("A", "A_idf", "B2", "B3", "AB", "C")
SCALER_KEYS = ("none", "standard", "maxabs")


# =========================================================================== #
# core transformer (representations A and B)
# =========================================================================== #
class TraceRepresenter(BaseEstimator, TransformerMixin):
    """Fits the vocabulary / n-gram vocabulary on train, transforms token lists.

    Input:  iterable of token lists (ints). UNK = unseen token id.
    Output: CSR matrix. Rows are traces; columns per representation:
      A: |V| relative frequencies + 1 UNK column + 3 extras
         (log1p(length), n_distinct, unk_ratio)
      B: top-K n-gram relative counts (n-grams over UNK-mapped tokens,
         normalized by trace length)
      C is handled separately by build_features (raw sequences).
    """

    def __init__(self, rep: str = "A", use_idf: bool = False, ngram_n: int = 2, top_k: int = 1000):
        self.rep = rep
        self.use_idf = use_idf
        self.ngram_n = ngram_n
        self.top_k = top_k

    # -- internals ---------------------------------------------------------- #
    @staticmethod
    def _counts_per_trace(tokens: list[int], index_of: dict[int, int], n_cols: int) -> sp.csr_matrix:
        rows, cols = [], []
        indptr = [0]
        indices, data = [], []
        for toks in tokens:
            counts: dict[int, int] = {}
            for t in toks:
                j = index_of.get(t)
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
            for j, c in sorted(counts.items()):
                indices.append(j)
                data.append(c)
            indptr.append(len(indices))
        mat = sp.csr_matrix((np.asarray(data, dtype=np.float64), np.asarray(indices), np.asarray(indptr)),
                            shape=(len(tokens), n_cols))
        return mat

    def _map_unk(self, tokens_list: list[list[int]]) -> list[list[int]]:
        unk = self.unk_id_
        return [[t if t in self.vocab_ else unk for t in toks] for toks in tokens_list]

    # -- sklearn API -------------------------------------------------------- #
    def fit(self, X, y=None):
        tokens_list = list(X)
        if self.rep.startswith("A"):
            vocab = sorted({t for toks in tokens_list for t in toks})
            self.vocab_ = set(vocab)
            self.unk_id_ = (max(vocab) + 1) if vocab else 0
            self.vocab_list_ = vocab + [self.unk_id_]
            self.index_of_ = {t: j for j, t in enumerate(self.vocab_list_)}
            counts = self._counts_per_trace(tokens_list, self.index_of_, len(self.vocab_list_))
            if self.use_idf:
                n_docs = counts.shape[0]
                df_doc = (counts > 0).sum(axis=0)  # document frequency per column
                df_doc = np.asarray(df_doc).ravel()
                self.idf_ = np.log((1.0 + n_docs) / (1.0 + df_doc)) + 1.0
            else:
                self.idf_ = None
        elif self.rep.startswith("B"):
            mapped = self._map_unk_raw(tokens_list)  # vocab built here too
            docs = [" ".join(map(str, toks)) for toks in mapped]
            cv = CountVectorizer(analyzer="word", tokenizer=str.split, lowercase=False,
                                 token_pattern=None, ngram_range=(self.ngram_n, self.ngram_n),
                                 min_df=1)
            counts = cv.fit_transform(docs)  # (n, n_ngrams)
            totals = np.asarray(counts.sum(axis=0)).ravel()
            order = np.lexsort((np.array(cv.get_feature_names_out()), -totals))  # count desc, name asc
            k = min(self.top_k, len(order))
            self.ngram_vocab_ = list(np.array(cv.get_feature_names_out())[order[:k]])
            self.ngram_index_ = {g: j for j, g in enumerate(self.ngram_vocab_)}
            self.unk_id_ = self._unk_candidate
            self.vocab_ = self._tmp_vocab
            self.vocab_list_ = sorted(self._tmp_vocab) + [self.unk_id_]
        else:
            raise ValueError(f"TraceRepresenter: unknown rep {self.rep!r}")
        return self

    def _map_unk_raw(self, tokens_list):
        vocab = sorted({t for toks in tokens_list for t in toks})
        self._tmp_vocab = set(vocab)
        self._unk_candidate = (max(vocab) + 1) if vocab else 0
        unk = self._unk_candidate
        return [[t if t in self._tmp_vocab else unk for t in toks] for toks in tokens_list]

    def transform(self, X):
        check_is_fitted(self, "vocab_")
        tokens_list = list(X)
        if self.rep.startswith("A"):
            mapped = self._map_unk(tokens_list)
            n_cols = len(self.vocab_list_)
            counts = self._counts_per_trace(mapped, self.index_of_, n_cols)
            lengths = np.array([max(1, len(toks)) for toks in mapped], dtype=np.float64)[:, None]
            freq = counts.multiply(1.0 / lengths).tocsr()
            if self.idf_ is not None:
                freq = freq.multiply(self.idf_[None, :]).tocsr()
            # extras: log1p(length), n_distinct, unk_ratio
            n = len(mapped)
            log_len = np.log1p([len(toks) for toks in mapped])[:, None]
            n_dist = np.array([len(set(toks)) for toks in mapped], dtype=np.float64)[:, None]
            unk_ratio = np.zeros((n, 1))
            for i, toks in enumerate(mapped):
                unk_ratio[i, 0] = toks.count(self.unk_id_) / max(1, len(toks))
            extras = np.hstack([log_len, n_dist, unk_ratio])
            X_out = sp.hstack([freq, sp.csr_matrix(extras)], format="csr")
            return X_out
        else:  # B
            mapped = self._map_unk(tokens_list)
            docs = [" ".join(map(str, toks)) for toks in mapped]
            lengths = np.array([max(1, len(toks)) for toks in mapped], dtype=np.float64)
            mat = np.zeros((len(docs), len(self.ngram_vocab_)))
            for i, doc in enumerate(docs):
                toks = doc.split()
                for j in range(len(toks) - self.ngram_n + 1):
                    g = " ".join(toks[j:j + self.ngram_n])
                    jj = self.ngram_index_.get(g)
                    if jj is not None:
                        mat[i, jj] += 1.0
            mat /= lengths[:, None]
            return sp.csr_matrix(mat)


# =========================================================================== #
# scaling + reduction wrappers
# =========================================================================== #
def make_scaler(name: str):
    if name == "none":
        return None
    if name == "standard":
        return StandardScaler(with_mean=False)  # sparse-safe
    if name == "maxabs":
        return MaxAbsScaler()
    raise ValueError(f"unknown scaler {name!r}")


class VarianceReducer(BaseEstimator, TransformerMixin):
    """TruncatedSVD to a cumulative explained-variance target (fit on train only).

    whiten=True divides each component by its standard deviation (PCA
    whitening), so downstream distance metrics weight every retained direction
    equally instead of letting the first components dominate.
    """

    def __init__(self, target: float = 0.95, max_components: int = 256,
                 whiten: bool = False):
        self.target = target
        self.max_components = max_components
        self.whiten = whiten

    def fit(self, X, y=None):
        k = min(self.max_components, min(X.shape) - 1)
        if k < 1:
            self.svd_ = None
            return self
        svd = TruncatedSVD_safe(n_components=k)
        svd.fit(X)
        cum = np.cumsum(svd.explained_variance_ratio_)
        self.k_ = int(np.searchsorted(cum, self.target) + 1)
        self.k_ = max(1, min(self.k_, k))
        self.var_ = np.asarray(svd.explained_variance_[:self.k_], dtype=float)
        self.var_ = np.maximum(self.var_, 1e-12)
        svd.components_ = svd.components_[:self.k_]
        self.svd_ = svd
        return self

    def transform(self, X):
        if self.svd_ is None:
            return X
        Z = self.svd_.transform(X)
        if self.whiten:
            Z = Z / np.sqrt(self.var_)[None, :]
        return Z


def TruncatedSVD_safe(n_components: int):
    from sklearn.decomposition import TruncatedSVD
    return TruncatedSVD(n_components=n_components, random_state=0)


def make_reducer(name: str | None):
    if name in (None, "none"):
        return None
    m = re.fullmatch(r"svd(\d{2})(w?)", name or "")
    if m:
        return VarianceReducer(target=int(m.group(1)) / 100.0,
                               whiten=bool(m.group(2)))
    raise ValueError(f"unknown reducer {name!r}")


def build_pipeline(config: dict) -> Pipeline:
    """config: {rep, use_idf, ngram_n, top_k, scaler, reducer} -> sklearn Pipeline.

    rep "AB" fuses representation A (frequencies + extras) with B2 (top-1000
    2-grams) via FeatureUnion — sparse outputs are hstacked automatically.
    """
    rep, use_idf, top_k = config["rep"], config.get("use_idf", False), config.get("top_k", 1000)
    if rep == "AB":
        representer = FeatureUnion([
            ("A", TraceRepresenter(rep="A", use_idf=False)),
            ("B2", TraceRepresenter(rep="B2", ngram_n=2, top_k=top_k)),
        ])
    elif rep.startswith("B"):
        representer = TraceRepresenter(rep="B", ngram_n=int(rep[1]), top_k=top_k)
    else:
        representer = TraceRepresenter(rep="A", use_idf=use_idf)
    steps = [("rep", representer)]
    scaler = make_scaler(config.get("scaler", "maxabs"))
    if scaler is not None:
        steps.append(("scale", scaler))
    reducer = make_reducer(config.get("reducer"))
    if reducer is not None:
        steps.append(("reduce", reducer))
    return Pipeline(steps)


# =========================================================================== #
# high-level builder + caching
# =========================================================================== #
def build_features(
    rep: str = "A",
    seed: int = 0,
    use_idf: bool | None = None,
    top_k: int = 1000,
    scaler: str = "maxabs",
    reducer: str | None = None,
    dataset: str = "adfa",
    cache: bool = True,
    train_frac: float = 1.0,
) -> dict:
    """Fit on train (normal only), transform val/test, optionally cache.

    rep: "A" | "A_idf" | "B2" | "B3" | "C"
    train_frac: E7 — subsample the train split (nested, deterministic); the
    cache tag gains "_f{pct}" so partial-train features never mix with full ones.
    Returns dict with X_train, X_val, X_test (CSR or, for C, lists), y_train/val/test,
    frame ids, and a meta dict (also written next to the cache).
    """
    if rep not in REP_KEYS:
        raise ValueError(f"rep must be one of {REP_KEYS}")
    if rep == "A_idf":
        rep, use_idf = "A", True
    if rep == "AB":
        use_idf = False  # fusion uses plain A (IDF fusion is not part of the grid)
    if rep.startswith("A"):
        use_idf = bool(use_idf) if use_idf is not None else False

    df = pd.read_pickle(PROCESSED_DIR / f"{dataset}_traces.pkl")
    split_path = (SPLITS_DIR / f"seed_{seed}.json" if dataset == "adfa"
                  else SPLITS_DIR / f"{dataset}_seed_{seed}.json")
    split = json.loads(split_path.read_text())
    if train_frac < 1.0:
        split = {**split, "train": subsample_train_ids(split["train"], train_frac, seed)}
    frames = get_frames(df, split)

    key = ("AB" if rep == "AB"
           else (rep if not rep.startswith("A") else ("A_idf" if use_idf else "A")))
    tag = (f"{dataset}_{key}_{scaler}" + (f"_{reducer}" if reducer else "")
           + ("" if train_frac >= 1.0 else f"_f{int(round(train_frac * 100))}"))
    t0 = time.time()

    if rep == "C":
        y = {s: frames[s].label.to_numpy() for s in ("train", "val", "test")}
        meta = {"rep": "C", "seed": seed, "dataset": dataset, "train_frac": train_frac}
        result = {**{f"tokens_{s}": [list(map(int, toks)) for toks in frames[s].tokens]
                     for s in ("train", "val", "test")},
                  **{f"y_{s}": y[s] for s in ("train", "val", "test")},
                  **{f"ids_{s}": frames[s].trace_id.tolist() for s in ("train", "val", "test")},
                  "meta": meta}
        if cache:
            p = PROCESSED_DIR / f"features_{tag}_{seed}.pkl"
            pd.to_pickle(result, p)
            result["cache_path"] = str(p)
        result["meta"]["fit_time_s"] = round(time.time() - t0, 2)
        return result

    pipe = build_pipeline({"rep": rep, "use_idf": use_idf, "top_k": top_k,
                           "scaler": scaler, "reducer": reducer})

    y = {s: frames[s].label.to_numpy() for s in ("train", "val", "test")}
    ids = {s: frames[s].trace_id.tolist() for s in ("train", "val", "test")}
    base = PROCESSED_DIR / f"features_{tag}_{seed}"

    # cache hit: identical (dataset, rep, scaler, reducer, seed) → load matrices
    def _cached(s: str) -> Path | None:
        for ext in ("npz", "npy"):
            p = Path(f"{base}_{s}.{ext}")
            if p.exists():
                return p
        return None

    if cache and all(_cached(s) is not None for s in ("train", "val", "test")):
        X = {s: (sp.load_npz(p) if p.suffix == ".npz" else np.load(p))
             for s in ("train", "val", "test") for p in [_cached(s)]}
        meta_json = json.loads(Path(f"{base}.meta.json").read_text())
        meta = {**meta_json, "pipeline": None, "cached": True}
        return {**{f"X_{s}": X[s] for s in ("train", "val", "test")},
                **{f"y_{s}": y[s] for s in ("train", "val", "test")},
                **{f"ids_{s}": ids[s] for s in ("train", "val", "test")},
                "meta": meta, "cache_path": str(base)}

    pipe.fit(frames["train"].tokens)
    X = {s: pipe.transform(frames[s].tokens) for s in ("train", "val", "test")}

    # sanity: no NaN/Inf anywhere (sparse or dense)
    for s in ("train", "val", "test"):
        m = X[s]
        assert m.shape[0] == len(frames[s]), f"shape mismatch on {s}"
        if sp.issparse(m):
            if m.nnz:
                assert np.isfinite(m.data).all(), f"non-finite values on {s}"
        else:
            assert np.isfinite(m).all(), f"non-finite values on {s}"

    y = {s: frames[s].label.to_numpy() for s in ("train", "val", "test")}
    representer = pipe.named_steps["rep"]
    meta = {
        "rep": rep, "use_idf": use_idf, "top_k": top_k, "scaler": scaler, "reducer": reducer,
        "seed": seed, "dataset": dataset, "train_frac": train_frac,
        "vocab_size": len(representer.vocab_list_) if hasattr(representer, "vocab_list_") else None,
        "ngram_vocab_size": len(getattr(representer, "ngram_vocab_", [])),
        "n_features": int(X["train"].shape[1]),
        "sparsity_pct": {s: round(100.0 * (1.0 - (m.nnz if sp.issparse(m) else np.count_nonzero(m))
                                                 / (X[s].shape[0] * X[s].shape[1])), 2)
                         for s in ("train", "val", "test")},
        "fit_time_s": round(time.time() - t0, 2),
        "pipeline": pipe,
    }
    result = {**{f"X_{s}": X[s] for s in ("train", "val", "test")},
              **{f"y_{s}": y[s] for s in ("train", "val", "test")},
              **{f"ids_{s}": frames[s].trace_id.tolist() for s in ("train", "val", "test")},
              "meta": meta}

    if cache:
        for s in ("train", "val", "test"):
            m = X[s]
            if sp.issparse(m):
                sp.save_npz(f"{base}_{s}.npz", m)
            else:
                np.save(f"{base}_{s}.npy", m)
        meta_json = {k: v for k, v in meta.items() if k != "pipeline"}
        (Path(f"{base}.meta.json")).write_text(json.dumps(meta_json, indent=1))
        result["cache_path"] = str(base)
    return result
