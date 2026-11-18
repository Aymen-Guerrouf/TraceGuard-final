"""Phase 13 — explainability: one function call explains one trace, slide-ready.

Public API
----------
  load_bundle(path=None)                     -> dict   (models/final_pipeline.joblib)
  syscall_names()                            -> {id: name}  (x86_64 table, tracked JSON)
  explain_trace(tokens, bundle=None, ...)    -> structured dict
  render_text(result, ...)                   -> str    (human-readable block)

The structured result follows the plan:
  {score, threshold, verdict, top_segments, top_features}  (+ series, meta)

  - top_segments : contiguous runs of transitions whose surprisal >= the
    train-q95 line (merged across 2-step gaps), ranked by mean surprisal —
    "where in the trace does it look wrong".
  - top_features : Markov -> the most surprising individual transitions
    (syscall → syscall); matrix models (e.g. the kNN runner-up) -> the
    per-trace n-gram/count z-scores vs the train-normal mean.

CLI
---
  python -m src.explain demo              # TP attack, FN attack, FP normal from test
  python -m src.explain trace <trace_id>  # explain any cached ADFA trace
  python -m src.explain file <path>       # explain a whitespace-separated syscall file
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np

from src.data import PROCESSED_DIR, PROJECT_ROOT

BUNDLE_PATH = PROJECT_ROOT / "models" / "final_pipeline.joblib"
SYSCALL_JSON = PROJECT_ROOT / "data" / "syscall_names_x86_64.json"


# --------------------------------------------------------------------------- #
# loaders
# --------------------------------------------------------------------------- #
def load_bundle(path: str | None = None) -> dict:
    return joblib.load(path or BUNDLE_PATH)


@lru_cache(maxsize=1)
def syscall_names() -> dict[int, str]:
    if SYSCALL_JSON.exists():
        raw = json.loads(SYSCALL_JSON.read_text())
        return {int(k): v for k, v in raw["names"].items()}
    return {}


def _name(tok, names: dict[int, str]) -> str:
    try:
        return names.get(int(tok), f"syscall_{tok}")
    except (TypeError, ValueError):
        return str(tok)


# --------------------------------------------------------------------------- #
# pieces
# --------------------------------------------------------------------------- #
def _segments(z: np.ndarray, q95: float, tokens: list[int],
              names: dict[int, str], merge_gap: int = 2) -> list[dict]:
    """Runs of scored positions (z[i] = surprisal of token i given its context)
    above q95, merged across <= merge_gap quiet steps."""
    idx = np.where(z >= q95)[0]
    if idx.size == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev <= merge_gap + 1:
            prev = i
        else:
            runs.append((start, prev))
            start = prev = i
    runs.append((start, prev))

    segs = []
    for s, e in runs:
        zz = z[s:e + 1]
        seq = tokens[s:e + 1]                        # one score per scored token
        segs.append({
            "start": s, "end": e, "length": e - s + 1,
            "mean_surprisal": round(float(zz.mean()), 2),
            "peak_surprisal": round(float(zz.max()), 2),
            "syscalls": [_name(t, names) for t in seq][:12],
            "truncated": len(seq) > 12,
        })
    return sorted(segs, key=lambda d: (d["mean_surprisal"], d["length"]), reverse=True)


def _transition_features(z: np.ndarray, tokens: list[int], q95: float,
                         names: dict[int, str], top_n: int) -> list[dict]:
    if z.size == 0:
        return []
    order = np.argsort(z)[::-1][:top_n]
    out = []
    for i in order:
        i = int(i)
        src = _name(tokens[i - 1], names) if i > 0 else "START"
        out.append({
            "kind": "transition",
            "transition": f"{src} → {_name(tokens[i], names)}",
            "position": i + 1,                       # 1-based scored position
            "surprisal": round(float(z[i]), 2),
            "above_q95": bool(z[i] >= q95),
        })
    return out


def _feature_zscores(tokens: list[int], bundle: dict,
                     top_n: int, names: dict[int, str]) -> list[dict]:
    ex = bundle["explain"]
    rep = bundle["pipeline"].named_steps["rep"]
    x = rep.transform([tokens])
    x = np.asarray(x.todense()).ravel() if hasattr(x, "todense") else np.asarray(x).ravel()
    mean = np.asarray(ex["feature_mean"], float)
    std = np.asarray(ex["feature_std"], float)
    z = (x - mean) / std
    order = np.argsort(z)[::-1][:top_n]
    cols = ex["columns"]
    out = []
    for j in order:
        if x[j] <= 0:
            continue                                  # only features PRESENT in this trace
        raw = cols[j]
        if isinstance(raw, tuple):
            label = " ".join(_name(t, names) for t in raw)
        elif isinstance(raw, int):
            label = _name(raw, names)
        else:
            label = str(raw)
        out.append({
            "kind": "feature", "name": label, "z": round(float(z[j]), 2),
            "count": int(x[j]), "normal_mean": round(float(mean[j]), 3),
        })
    return out


# --------------------------------------------------------------------------- #
# the single function
# --------------------------------------------------------------------------- #
def explain_trace(tokens, bundle: dict | None = None,
                  top_segments: int = 3, top_features: int = 5) -> dict:
    """Explain one trace. `tokens` = syscall-number sequence (list of ints)."""
    tokens = [int(t) for t in tokens]
    if not tokens:
        raise ValueError("empty trace — nothing to explain")
    bundle = bundle or load_bundle()
    ex = bundle.get("explain", {})
    names = syscall_names()
    model_type = bundle["model_type"]
    warnings: list[str] = []

    if ex.get("kind") == "markov":
        model = bundle["model"]
        score = float(model.score(None, [tokens])[0])
        z = np.asarray(model.transition_scores(tokens), float)
        q95 = ex.get("transition_q95")
        known = set(ex.get("known_tokens", []))
        unknown = sorted({t for t in tokens if t not in known}) if known else []
        if unknown:
            warnings.append(f"{len(unknown)} token id(s) never seen in training "
                            f"(scored via smoothing): {unknown[:10]}")
        segs = _segments(z, q95, tokens, names)[:top_segments]
        feats = _transition_features(z, tokens, q95, names, top_features)
        series = {"surprisal": z.round(3).tolist(), "q95": q95}
    elif ex.get("kind") == "matrix":
        X = bundle["pipeline"].transform([tokens])
        score = float(bundle["model"].score(X, None)[0])
        feats = _feature_zscores(tokens, bundle, top_features, names)
        segs = []
        series = None
        known = {c for c in ex.get("columns", []) if isinstance(c, int)}
        unknown = sorted({t for t in tokens if t not in known}) if known else []
        if unknown:
            warnings.append(f"{len(unknown)} token id(s) not in the vocabulary "
                            f"(mapped to <UNK>): {unknown[:10]}")
    else:
        raise ValueError(f"bundle has no explainability stats (explain={ex!r}); "
                         "re-save it with src.phase12.save_pipelines")

    thr = float(bundle["threshold"])
    if len(tokens) < 10:
        warnings.append("very short trace (<10 syscalls): scores are unstable")

    return {
        "score": score,
        "threshold": thr,
        "verdict": "attack" if score >= thr else "normal",
        "top_segments": segs,
        "top_features": feats,
        "series": series,
        "meta": {
            "model": model_type,
            "n_tokens": len(tokens),
            "n_scores": len(tokens),
            "threshold_strategy": bundle.get("threshold_strategy"),
            "warnings": warnings,
        },
    }


# --------------------------------------------------------------------------- #
# human-readable rendering (slides / CLI)
# --------------------------------------------------------------------------- #
def render_text(res: dict, title: str = "") -> str:
    L = []
    if title:
        L.append(title)
        L.append("=" * max(40, len(title)))
    L.append(f"score {res['score']:.2f}  vs  threshold {res['threshold']:.2f}"
             f"   →   {res['verdict'].upper()}")
    L.append(f"model: {res['meta']['model']} · {res['meta']['n_tokens']} syscalls · "
             f"{res['meta']['n_scores']} scored positions")
    if res["top_segments"]:
        L.append("\nmost suspicious segments (train-q95 = "
                 f"{res['series']['q95']:.2f}):")
        for i, s in enumerate(res["top_segments"], 1):
            seq = " → ".join(s["syscalls"]) + (" …" if s["truncated"] else "")
            L.append(f"  {i}. positions {s['start']}–{s['end']} "
                     f"({s['length']} steps, mean {s['mean_surprisal']:.2f}, "
                     f"peak {s['peak_surprisal']:.2f})")
            L.append(f"     {seq}")
    if res["top_features"]:
        label = ("top surprising transitions" if res["top_features"][0]["kind"] == "transition"
                 else "top deviating features (z vs train normals)")
        L.append(f"\n{label}:")
        for f in res["top_features"]:
            if f["kind"] == "transition":
                L.append(f"  · {f['transition']:<38} surprisal {f['surprisal']:.2f}"
                         f"{'  (≥ q95)' if f['above_q95'] else ''}")
            else:
                L.append(f"  · {f['name']:<30} z = {f['z']:.1f} "
                         f"(count {f['count']}, normal mean {f['normal_mean']:.2f})")
    for w in res["meta"]["warnings"]:
        L.append(f"\n⚠ {w}")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# CLI demos
# --------------------------------------------------------------------------- #
def _demo() -> None:
    from src.finalviz import error_stats, final_run
    r = final_run()
    st = error_stats(r)
    tid = None
    df = None
    picks = []
    if st["masks"]["tp"].any():
        picks.append(("TP attack", int(np.where(st["masks"]["tp"])[0][0])))
    if st["masks"]["fn"].any():
        fn_idx = np.where(st["masks"]["fn"])[0]
        longest = int(fn_idx[np.argmax(st["lengths"][fn_idx])])
        picks.append(("FN attack (longest miss — mean dilution)", longest))
    if st["masks"]["fp"].any():
        picks.append(("FP normal (unusual everyday behavior)",
                      int(np.where(st["masks"]["fp"])[0][0])))
    bundle = load_bundle()
    for lab, i in picks:
        toks = r["feats"]["tokens_test"][i]
        res = explain_trace(toks, bundle=bundle)
        print(render_text(res, title=f"[{lab}] {r['feats']['ids_test'][i]}"))
        print()


def _from_trace_id(trace_id: str) -> None:
    import pandas as pd
    df = pd.read_pickle(PROCESSED_DIR / "adfa_traces.pkl").set_index("trace_id")
    if trace_id not in df.index:
        raise SystemExit(f"unknown trace_id {trace_id!r}")
    row = df.loc[trace_id]
    res = explain_trace(row.tokens, bundle=load_bundle())
    print(render_text(res, title=f"[{trace_id}] true label: "
                                 f"{'attack' if row.label else 'normal'} ({row.attack_type})"))


def _from_file(path: str) -> None:
    toks = [int(x) for x in open(path).read().split()]
    res = explain_trace(toks, bundle=load_bundle())
    print(render_text(res, title=f"[{path}]"))


if __name__ == "__main__":
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if cmd == "demo":
        _demo()
    elif cmd == "trace" and len(sys.argv) > 2:
        _from_trace_id(sys.argv[2])
    elif cmd == "file" and len(sys.argv) > 2:
        _from_file(sys.argv[2])
    else:
        raise SystemExit("usage: python -m src.explain [demo | trace <id> | file <path>]")
