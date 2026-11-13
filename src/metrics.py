"""Evaluation metrics and threshold strategies for TraceGuard (Phase 6).

Pure functions on plain numpy arrays — no data loading, no models, no I/O.
Convention everywhere: **higher score = more anomalous**; a label of 1 = attack.

Functions
---------
evaluate(y_true, scores, threshold)      -> dict of headline metrics at a threshold
recall_at_fpr(y_true, scores, target)    -> (recall, threshold, actual_fpr)
threshold_percentile(normal_scores, q)   -> float          (plan: q = 95, 99)
threshold_best_f1(y_true, scores)        -> float          (F1-optimal on validation)
per_type_recall(y_true, scores, thr, types) -> {attack_type: recall}

Thresholds are ALWAYS picked on validation (never test): test is evaluated once
per final model, in Phase 12.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

__all__ = [
    "evaluate",
    "recall_at_fpr",
    "threshold_percentile",
    "threshold_best_f1",
    "per_type_recall",
]


# --------------------------------------------------------------------------- #
# headline metrics at a fixed threshold
# --------------------------------------------------------------------------- #
def evaluate(y_true, scores, threshold) -> dict:
    """ROC-AUC, PR-AUC + precision/recall/F1/FPR at `threshold` (pred: score >= thr).

    ROC-AUC and PR-AUC are threshold-free; the rest depend on the threshold.
    If `y_true` contains a single class, the AUCs are NaN (undefined).
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    thr = float(threshold)
    pred = s >= thr

    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    out = {
        "threshold": thr, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1, "fpr": fpr,
        "n_normal": int((y == 0).sum()), "n_attack": int((y == 1).sum()),
    }
    if y.min() == y.max():  # single-class slice: AUC undefined
        out["roc_auc"] = out["pr_auc"] = float("nan")
    else:
        out["roc_auc"] = float(roc_auc_score(y, s))
        out["pr_auc"] = float(average_precision_score(y, s))
    return out


# --------------------------------------------------------------------------- #
# recall at a fixed false-positive budget
# --------------------------------------------------------------------------- #
def recall_at_fpr(y_true, scores, target_fpr: float) -> tuple[float, float, float]:
    """Recall when the threshold is set so that ~`target_fpr` of NORMALS alarm.

    The threshold is the (1 - target)-quantile of the normal scores — i.e. the
    operating point a defender would choose if they can tolerate `target_fpr`
    false alarms. Returns (recall_on_attacks, threshold, actual_fpr_on_normals).
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    normals = s[y == 0]
    attacks = s[y == 1]

    thr = float(np.quantile(normals, 1.0 - target_fpr))
    recall = float((attacks >= thr).mean()) if attacks.size else float("nan")
    actual_fpr = float((normals >= thr).mean())
    return recall, thr, actual_fpr


# --------------------------------------------------------------------------- #
# threshold strategies (all fitted on VALIDATION only)
# --------------------------------------------------------------------------- #
def threshold_percentile(normal_scores, q: float) -> float:
    """Threshold = q-th percentile of the (normal-only) validation scores.

    q=95 → the 5% of normal validation traces with the highest scores will be
    flagged: a defensible false-alarm budget chosen without looking at attacks.
    """
    return float(np.percentile(np.asarray(normal_scores, dtype=float), q))


def threshold_best_f1(y_true, scores) -> float:
    """Threshold maximizing F1 over all distinct score values (on validation).

    Uses sklearn's precision_recall_curve (thresholds = distinct score values,
    prediction rule score >= t). NOTE: this 'peeks' at validation attack labels,
    which is allowed for tuning but is NOT a deployable strategy by itself.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    precision, recall, thresholds = precision_recall_curve(y, s)
    if thresholds.size == 0:  # a single distinct score value
        return float(s.max())
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    i = int(np.argmax(f1))
    return float(thresholds[i])


# --------------------------------------------------------------------------- #
# per-attack-type analysis
# --------------------------------------------------------------------------- #
def per_type_recall(y_true, scores, threshold, types) -> dict[str, float]:
    """Recall per attack type at a fixed threshold.

    `types` is aligned with the rows; normal rows are ignored. Returns a dict
    {attack_type: recall}, sorted worst-first — the E8 lens on the leaderboard.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    t = np.asarray(types, dtype=object)

    out: dict[str, float] = {}
    atk = y == 1
    for typ in sorted({str(v) for v in t[atk]}):
        m = atk & (t == typ)
        out[typ] = float((s[m] >= threshold).mean()) if int(m.sum()) else float("nan")
    return dict(sorted(out.items(), key=lambda kv: kv[1]))
