"""Phase 12 — weighted model selection + the single final test evaluation.

Run:  python -m src.phase12 select|test|save|all|summary

Selection criteria (weights FROZEN by the plan, Phase 12):
  PR-AUC (val) 30% · recall@1-5%FPR 25% · stability 15% · unseen-attack 15%
  latency/size 10% · simplicity 5%
Each criterion is min-max normalized across candidates (inverted where smaller
is better). Simplicity is a documented rubric, not a measurement.

Candidates: the top-4 of the Phase 7/8 leaderboard at their champion configs
(markov, knn, pca_recon, gmm). Validation rows come from tags "E1 leaderboard"
(matrix models) and "P8 champion" (markov); unseen-attack from "E8 LOTO".

Final test: the winner AND runner-up are evaluated ONCE per frozen split
(seeds 0-4, eval_split="test", threshold val_q95 — no tuning on test).
Rows land in results.csv tagged "P12 final test".

Saved artifacts:
  models/final_pipeline.joblib     winner (fitted model [+ feature pipeline], threshold)
  models/runnerup_pipeline.joblib  runner-up (for the app's comparison mode)
  models/final_config.json         tracked config: weights, table, thresholds, versions
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date

import joblib
import numpy as np
import pandas as pd

from src.data import PROCESSED_DIR, PROJECT_ROOT, SPLITS_DIR
from src.phase9 import CHAMP
from src.scoring import load_results, log_result, pick_threshold, run_experiment

CANDIDATES = ["markov", "knn", "pca_recon", "gmm"]
WEIGHTS = {"pr_auc": 0.30, "r_fpr": 0.25, "stability": 0.15,
           "unseen": 0.15, "latency_size": 0.10, "simplicity": 0.05}
# simplicity rubric (documented judgment, not measured):
#   markov     1.00 — interpretable per-transition surprisal, tiny memory
#   pca_recon  0.75 — linear, explainable directions
#   gmm        0.55 — generative density, opaque full covariances
#   knn        0.50 — stores all train data, inference scales with train size
SIMPLICITY = {"markov": 1.00, "pca_recon": 0.75, "gmm": 0.55, "knn": 0.50}
MODELS_DIR = PROJECT_ROOT / "models"


# --------------------------------------------------------------------------- #
# criterion values (validation + E8 only — test never touched here)
# --------------------------------------------------------------------------- #
def criterion_table() -> pd.DataFrame:
    df = load_results()

    e1 = df[df.tag == "E1 leaderboard"]
    champ8 = df[df.tag == "P8 champion"]
    val = pd.concat([e1, champ8])                     # markov/hmm live in P8 rows
    g_val = val.groupby("model").agg(
        pr_mean=("pr_auc", "mean"), pr_std=("pr_auc", "std"),
        r1=("recall_at_1fpr", "mean"), r5=("recall_at_5fpr", "mean"),
        infer_ms=("infer_ms_per_trace", "mean"))

    e8 = df[df.tag == "E8 LOTO"].copy()
    e8["rec"] = e8["notes"].str.extract(r"recall_heldout_test=([\d.]+)").astype(float)
    g_unseen = e8.groupby("model").rec.mean()

    rows = []
    for m in CANDIDATES:
        cv = g_val.loc[m, "pr_std"] / g_val.loc[m, "pr_mean"]       # stability (smaller=better)
        rows.append({
            "model": m,
            "pr_auc": g_val.loc[m, "pr_mean"],
            "r_fpr": 0.5 * (g_val.loc[m, "r1"] + g_val.loc[m, "r5"]),
            "cv": cv,
            "unseen": g_unseen[m],
            "infer_ms": g_val.loc[m, "infer_ms"],
            "simplicity": SIMPLICITY[m],
        })
    return pd.DataFrame(rows).set_index("model")


def _norm(col: pd.Series, invert: bool = False) -> pd.Series:
    rng = col.max() - col.min()
    s = (col - col.min()) / rng if rng > 0 else pd.Series(0.5, index=col.index)
    return 1.0 - s if invert else s


def select() -> tuple[str, str, pd.DataFrame]:
    raw = criterion_table()

    # latency/size: latency from logged rows, size measured on a fresh seed-0 fit
    sizes = {m: pipeline_bytes(m) for m in CANDIDATES}
    raw["size_kb"] = pd.Series(sizes) / 1024

    scores = pd.DataFrame(index=raw.index)
    scores["s_pr_auc"] = _norm(raw["pr_auc"])
    scores["s_r_fpr"] = _norm(raw["r_fpr"])
    scores["s_stability"] = _norm(raw["cv"], invert=True)
    scores["s_unseen"] = _norm(raw["unseen"])
    scores["s_latency_size"] = 0.5 * _norm(raw["infer_ms"], invert=True) \
        + 0.5 * _norm(raw["size_kb"], invert=True)
    scores["s_simplicity"] = raw["simplicity"]
    raw["size_kb"] = raw["size_kb"].round(1)
    weighted = sum(scores["s_" + c] * w for c, w in WEIGHTS.items())
    scores["s_total"] = weighted
    ranked = raw.join(scores.round(3)).sort_values("s_total", ascending=False)

    print("\nPhase 12 — raw criterion values:")
    print(ranked[["pr_auc", "r_fpr", "cv", "unseen", "infer_ms", "size_kb",
                  "simplicity"]].round(3).to_string())
    print("\nPhase 12 — normalized scores × weights "
          f"{ {k: v for k, v in WEIGHTS.items()} }:")
    print(ranked[["s_pr_auc", "s_r_fpr", "s_stability", "s_unseen", "s_latency_size",
                  "s_simplicity", "s_total"]].to_string())

    winner, runner = ranked.index[0], ranked.index[1]
    write_selection_md(ranked, winner, runner)
    print(f"\nWINNER: {winner} | RUNNER-UP: {runner}")
    return winner, runner, ranked


def write_selection_md(ranked: pd.DataFrame, winner: str, runner: str) -> None:
    lines = [
        "# Phase 12 — weighted model selection (criteria frozen in the plan)",
        "",
        f"Weights: PR-AUC 30% · recall@1–5%FPR 25% · stability 15% · "
        f"unseen-attack 15% · latency/size 10% · simplicity 5%. "
        f"Validation + E8 only; test never touched. **Winner: `{winner}` · "
        f"runner-up: `{runner}`.**",
        "",
        "| model | PR-AUC | r@1–5%FPR | CV (stab.) | unseen-type recall | infer ms/trace | size KB | simple | TOTAL |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m, r in ranked.iterrows():
        lines.append(
            f"| **{m}** | {r['pr_auc']:.3f} | {r['r_fpr']:.3f} | {r['cv']:.3f} "
            f"| {r['unseen']:.3f} | {r['infer_ms']:.3f} | {r['size_kb']:.0f} "
            f"| {r['simplicity']:.2f} | **{r['s_total']:.3f}** |")
    lines += [
        "",
        "- PR-AUC / recall / latency from seeds 0–4 champion rows (E1 + P8 champion);",
        "- unseen-attack = mean held-out-type recall over 6 types × 3 seeds (E8);",
        "- size = joblib bundle on disk (fitted model + feature pipeline);",
        "- stability = CV of val PR-AUC across seeds (lower better);",
        "- simplicity rubric: markov 1.00, pca_recon 0.75, gmm 0.55, knn 0.50.",
    ]
    out = PROJECT_ROOT / "reports" / "phase12_selection.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


# --------------------------------------------------------------------------- #
# size + final test + pipeline saving
# --------------------------------------------------------------------------- #
def _fit_bundle(model: str, seed: int = 0):
    """Fit champion on the full train split; return (bundle dict, val threshold)."""
    from src.features import build_features
    from src.models import make_model

    cfg = CHAMP[model]
    feats = build_features(rep=cfg["rep"], seed=seed, scaler=cfg["scaler"],
                           reducer=cfg["reducer"])
    # cached feature loads carry meta["pipeline"] = None; refit it once (deterministic,
    # same config) so the saved bundle is self-contained for the app
    pipe = feats["meta"].get("pipeline")
    if cfg["rep"] != "C" and pipe is None:
        feats_fresh = build_features(rep=cfg["rep"], seed=seed, scaler=cfg["scaler"],
                                     reducer=cfg["reducer"], cache=False)
        pipe = feats_fresh["meta"]["pipeline"]
    X = {s: feats.get(f"X_{s}") for s in ("train", "val", "test")}   # None for rep C
    obj = make_model(cfg["model"], cfg["model_params"]).fit(X["train"], feats.get("tokens_train"))
    s_val = np.asarray(obj.score(X["val"], feats.get("tokens_val")), float)
    thr = pick_threshold("val_q95", s_val, feats["y_val"])

    # Phase 13 — stats explain_trace() needs (transition q95 / z-score feature stats)
    explain = {}
    if cfg["rep"] == "C":
        z_tr = np.concatenate([obj.transition_scores(t) for t in feats["tokens_train"]])
        explain = {"kind": "markov",
                   "transition_q95": float(np.quantile(z_tr, 0.95)),
                   "known_tokens": sorted({int(t) for ts in feats["tokens_train"] for t in ts})}
    else:
        import scipy.sparse as sp
        rep = pipe.named_steps["rep"]
        df = pd.read_pickle(PROCESSED_DIR / "adfa_traces.pkl")
        split = json.loads((SPLITS_DIR / f"seed_{seed}.json").read_text())
        train_tokens = df.set_index("trace_id").loc[split["train"]].tokens.tolist()
        X_rep = rep.transform(train_tokens)
        X_rep = X_rep.toarray() if sp.issparse(X_rep) else np.asarray(X_rep, float)
        width = X_rep.shape[1]
        vl = list(getattr(rep, "vocab_list_", []) or [])
        ng = list(getattr(rep, "ngram_vocab_", []) or [])
        if len(ng) == width:
            cols = [str(g) for g in ng]                       # n-gram reps (B2/B3)
        elif len(vl) + 3 == width:
            cols = vl[:-1] + ["<UNK>", "log1p(length)", "n_distinct", "unk_ratio"]  # rep A
        elif len(vl) == width:
            cols = vl[:-1] + ["<UNK>"]
        else:
            cols = [f"f{j}" for j in range(width)]
        explain = {"kind": "matrix",
                   "feature_mean": X_rep.mean(axis=0).tolist(),
                   "feature_std": (X_rep.std(axis=0) + 1e-9).tolist(),
                   "columns": cols}
    bundle = {
        "model_type": cfg["model"], "config": cfg, "threshold": float(thr),
        "threshold_strategy": "val_q95",
        "pipeline": pipe if cfg["rep"] != "C" else None,
        "explain": explain,
        "fitted_on": {"dataset": "adfa", "seed": seed, "split": "train (60% normals, deduped)"},
    }
    return obj, bundle, feats


def pipeline_bytes(model: str, seed: int = 0) -> float:
    obj, bundle, _ = _fit_bundle(model, seed)
    bundle["model"] = obj
    path = PROJECT_ROOT / "models" / "_size_probe.joblib"
    joblib.dump(bundle, path)
    nbytes = path.stat().st_size
    path.unlink()
    return nbytes


def run_final_test(models: list[str], seeds=range(5)) -> dict:
    """THE sanctioned test evaluation: once per model per frozen split."""
    out = {}
    for model in models:
        cfg = CHAMP[model]
        for seed in seeds:
            r = run_experiment({**cfg, "seed": seed, "eval_split": "test",
                                "notes": f"P12 final test|model={model}"})
            m = r["metrics"]
            out.setdefault(model, []).append(r)
            print(f"TEST {model:<9} seed {seed}  pr={m['pr_auc']:.3f} "
                  f"prec={m['precision']:.3f} rec={m['recall']:.3f} "
                  f"fpr={m['fpr']:.3f} r@5={r['recall_at_5fpr']:.3f}")
    print("\nFinal TEST summary (mean ± sd over seeds 0–4):")
    for model, runs in out.items():
        pr = [r["metrics"]["pr_auc"] for r in runs]
        rc = [r["metrics"]["recall"] for r in runs]
        print(f"  {model:<9} pr_auc={np.mean(pr):.3f}±{np.std(pr):.3f} "
              f"recall@q95={np.mean(rc):.3f}±{np.std(rc):.3f}")
    return out


def save_pipelines(winner: str, runner: str, test_runs: dict) -> None:
    import sklearn

    MODELS_DIR.mkdir(exist_ok=True)
    final_cfg = {"project": "TraceGuard", "date": str(date.today()),
                 "selection_weights": WEIGHTS, "winner": winner, "runner_up": runner,
                 "final_models": {}}
    for name, fname in ((winner, "final_pipeline.joblib"),
                        (runner, "runnerup_pipeline.joblib")):
        obj, bundle, feats = _fit_bundle(name)
        bundle["model"] = obj
        runs = test_runs.get(name, [])
        seed0 = runs[0] if runs else None
        bundle["metrics"] = {
            "val_pr_auc_mean_sd": _champ_val(name),
            "test_seed0": None if seed0 is None else
            {k: seed0["metrics"][k] for k in
             ("pr_auc", "roc_auc", "precision", "recall", "f1", "fpr")},
        }
        bundle["versions"] = {
            "python": "3.12", "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "saved": str(date.today()),
        }
        path = MODELS_DIR / fname
        joblib.dump(bundle, path)
        final_cfg["final_models"][name] = {
            "file": fname, "threshold": bundle["threshold"],
            "config": bundle["config"], "metrics": bundle["metrics"],
            "size_kb": round(path.stat().st_size / 1024, 1),
        }
        print(f"saved {path} ({path.stat().st_size/1024:.0f} KB)")
    (MODELS_DIR / "final_config.json").write_text(json.dumps(final_cfg, indent=1))
    print("wrote", MODELS_DIR / "final_config.json")


def _champ_val(model: str) -> list[float]:
    df = load_results()
    val = pd.concat([df[df.tag == "E1 leaderboard"], df[df.tag == "P8 champion"]])
    sub = val[val.model == model]
    return [round(float(sub.pr_auc.mean()), 4), round(float(sub.pr_auc.std()), 4)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 12 — selection + final test")
    ap.add_argument("task", nargs="?", default="all",
                    choices=["select", "test", "save", "all"])
    args = ap.parse_args()
    winner = runner = None
    if args.task in ("select", "all"):
        winner, runner, _ = select()
    if args.task in ("test", "all"):
        if winner is None:      # re-derive from the saved selection md
            import re
            md = (PROJECT_ROOT / "reports" / "phase12_selection.md").read_text()
            winner, runner = re.search(r"Winner: `(\w+)` · runner-up: `(\w+)`", md).groups()
        test_runs = run_final_test([winner, runner])
    else:
        test_runs = {}
    if args.task in ("save", "all"):
        if winner is None:
            import re
            md = (PROJECT_ROOT / "reports" / "phase12_selection.md").read_text()
            winner, runner = re.search(r"Winner: `(\w+)` · runner-up: `(\w+)`", md).groups()
        if not test_runs:
            test_runs = run_final_test([winner, runner])
        save_pipelines(winner, runner, test_runs)
