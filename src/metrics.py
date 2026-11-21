import warnings

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def make_views(seen_in_train, ambiguous):
    """Boolean masks for the full, novel, no-ambiguous and novel-no-ambiguous views."""
    seen = np.asarray(seen_in_train, dtype=bool)
    amb = np.asarray(ambiguous, dtype=bool)
    if seen.shape != amb.shape:
        raise ValueError("seen_in_train and ambiguous must have the same shape")
    novel = ~seen
    noamb = ~amb
    return {
        "full": np.ones(seen.shape, dtype=bool),
        "novel": novel,
        "noamb": noamb,
        "novel_noamb": novel & noamb,
    }


def recall_at_fpr(y_true, scores, target_fpr):
    """Maximum recall among ROC points with FPR <= target_fpr."""
    y = np.asarray(y_true, dtype=int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.shape != s.shape:
        raise ValueError("y_true and scores must have the same shape")
    target = float(target_fpr)
    if not 0.0 <= target <= 1.0:
        raise ValueError("target_fpr must be in [0, 1]")
    if y.size == 0 or np.unique(y).size < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    ok = fpr <= target
    if not ok.any():
        return 0.0
    return float(tpr[ok].max())


def basic_metrics(y_true, scores):
    """ROC-AUC, PR-AUC, prevalence, class counts and recall at 1% and 5% FPR."""
    y = np.asarray(y_true, dtype=int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.shape != s.shape:
        raise ValueError("y_true and scores must have the same shape")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    prevalence = float(n_pos / y.size) if y.size else float("nan")
    out = {
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
        "prevalence": prevalence,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "recall_at_1fpr": float("nan"),
        "recall_at_5fpr": float("nan"),
    }
    if y.size == 0 or n_pos == 0 or n_neg == 0:
        warnings.warn(
            "ROC-AUC, PR-AUC and recall at FPR are undefined for single-class or empty labels",
            RuntimeWarning,
        )
        return out
    out["roc_auc"] = float(roc_auc_score(y, s))
    out["pr_auc"] = float(average_precision_score(y, s))
    out["recall_at_1fpr"] = recall_at_fpr(y, s, 0.01)
    out["recall_at_5fpr"] = recall_at_fpr(y, s, 0.05)
    return out


def threshold_percentile(normal_scores, q):
    """Percentile of validation normal scores, used as an anomaly threshold."""
    scores = np.asarray(normal_scores, dtype=float).ravel()
    if scores.size == 0:
        raise ValueError("normal_scores must not be empty")
    return float(np.percentile(scores, q))


def threshold_best_f1(y_true, scores):
    """Threshold maximizing F1 with the rule score > threshold; ties pick the larger threshold."""
    y = np.asarray(y_true, dtype=int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.shape != s.shape:
        raise ValueError("y_true and scores must have the same shape")
    if s.size == 0:
        return float("nan"), float("nan")
    order = np.argsort(-s, kind="mergesort")
    thresholds = np.unique(s)[::-1]
    pos_total = int((y == 1).sum())
    tp = 0
    fp = 0
    i = 0
    best_t = None
    best_f1 = -1.0
    for t in thresholds:
        while i < s.size and s[order[i]] > t:
            if y[order[i]] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / pos_total if pos_total else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best_f1 or (f1 == best_f1 and (best_t is None or t > best_t)):
            best_t = float(t)
            best_f1 = float(f1)
    return best_t, best_f1


def thresholded_metrics(y_true, scores, threshold):
    """Precision, recall, F1 and FPR when predicting anomalous iff score > threshold."""
    y = np.asarray(y_true, dtype=int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.shape != s.shape:
        raise ValueError("y_true and scores must have the same shape")
    pred = s > float(threshold)
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
    }


def per_type_recall(attack_type, y_true, scores, threshold):
    """Recall per attack type on attack traces only, as {type: (n, recall)}."""
    types = np.asarray(attack_type).ravel()
    y = np.asarray(y_true, dtype=int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if not (types.shape == y.shape == s.shape):
        raise ValueError("attack_type, y_true and scores must have the same shape")
    pred = s > float(threshold)
    out = {}
    for label in sorted(set(types[y == 1])):
        mask = (y == 1) & (types == label)
        n = int(mask.sum())
        out[str(label)] = (n, float(pred[mask].sum() / n) if n else 0.0)
    return out


def _self_test():
    y = np.array([0, 0, 1, 1])
    s_perfect = np.array([0.1, 0.2, 0.8, 0.9])
    perfect = basic_metrics(y, s_perfect)
    assert perfect["roc_auc"] == 1.0
    assert perfect["pr_auc"] == 1.0
    reversed_metrics = basic_metrics(y, -s_perfect)
    assert reversed_metrics["roc_auc"] == 0.0

    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.35, 0.9])
    example = basic_metrics(y, s)
    assert np.isclose(example["roc_auc"], 0.875)
    assert recall_at_fpr(y, s, 0.25) == 1.0
    assert recall_at_fpr(y, s, 0.0) == 0.5
    best_t, best_f1 = threshold_best_f1(y, s)
    assert np.isclose(best_t, 0.3)
    assert np.isclose(best_f1, 0.8)

    constant = basic_metrics(np.array([0, 0, 1, 1]), np.full(4, 0.5))
    assert constant["roc_auc"] == 0.5
    constant_threshold = threshold_percentile(np.full(4, 0.5), 95)
    assert thresholded_metrics(np.array([0, 0, 1, 1]), np.full(4, 0.5), constant_threshold)["precision"] == 0.0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        single_class = basic_metrics(np.zeros(4, dtype=int), np.arange(4.0))
    assert np.isnan(single_class["roc_auc"])
    assert np.isnan(single_class["pr_auc"])
    assert single_class["n_pos"] == 0
    assert caught

    normal_scores = np.arange(100, dtype=float)
    percentile_threshold = threshold_percentile(normal_scores, 99)
    assert (normal_scores > percentile_threshold).mean() <= 0.01

    seen = np.array([False, True, False, True])
    ambiguous = np.array([False, False, True, True])
    views = make_views(seen, ambiguous)
    assert views["full"].all()
    assert np.array_equal(views["novel"], np.array([True, False, True, False]))
    assert np.array_equal(views["noamb"], np.array([True, True, False, False]))
    assert np.array_equal(views["novel_noamb"], views["novel"] & views["noamb"])

    import tempfile
    from pathlib import Path

    from src.config import RESULTS_COLUMNS
    from src.results import (
        DuplicateResultError,
        PER_TYPE_COLUMNS,
        load_results,
        log_per_type,
        log_rows,
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "results.csv"
        row = {column: "" for column in RESULTS_COLUMNS}
        row["exp_id"] = "self_test"
        log_rows([row], path)
        loaded = load_results(path)
        assert list(loaded.columns) == RESULTS_COLUMNS
        assert len(loaded) == 1

        before = path.read_bytes()
        try:
            log_rows([row], path)
        except DuplicateResultError:
            pass
        else:
            raise AssertionError("duplicate row was accepted")
        assert path.read_bytes() == before

        replacement = dict(row)
        replacement["notes"] = "replacement"
        replacement["roc_auc"] = 0.5
        log_rows([replacement], path, overwrite=True)
        loaded = load_results(path)
        assert len(loaded) == 1
        assert loaded.loc[0, "notes"] == "replacement"
        assert loaded.loc[0, "roc_auc"] == 0.5

        internal = dict(row)
        internal["exp_id"] = "internal_duplicate"
        internal_a = dict(internal)
        internal_a["notes"] = "a"
        internal_b = dict(internal)
        internal_b["notes"] = "b"
        before = path.read_bytes()
        try:
            log_rows([internal_a, internal_b], path)
        except DuplicateResultError:
            pass
        else:
            raise AssertionError("internal duplicate was accepted")
        assert path.read_bytes() == before

        bad = dict(row)
        bad["unknown_column"] = 1
        try:
            log_rows([bad], path)
        except KeyError:
            pass
        else:
            raise AssertionError("unknown key was accepted")

        per_type_path = Path(tmp) / "results_per_type.csv"
        per_row = {column: "" for column in PER_TYPE_COLUMNS}
        per_row["exp_id"] = "self_test"
        per_row["attack_type"] = "Hydra_SSH"
        log_per_type([per_row], per_type_path)
        per_loaded = load_results(per_type_path)
        assert list(per_loaded.columns) == PER_TYPE_COLUMNS
        assert len(per_loaded) == 1

        per_before = per_type_path.read_bytes()
        try:
            log_per_type([per_row], per_type_path)
        except DuplicateResultError:
            pass
        else:
            raise AssertionError("duplicate per-type row was accepted")
        assert per_type_path.read_bytes() == per_before

        per_replacement = dict(per_row)
        per_replacement["recall"] = 0.75
        log_per_type([per_replacement], per_type_path, overwrite=True)
        per_loaded = load_results(per_type_path)
        assert len(per_loaded) == 1
        assert per_loaded.loc[0, "recall"] == 0.75

        per_internal = dict(per_row)
        per_internal["attack_type"] = "Adduser"
        per_internal_a = dict(per_internal)
        per_internal_a["recall"] = 0.1
        per_internal_b = dict(per_internal)
        per_internal_b["recall"] = 0.2
        per_before = per_type_path.read_bytes()
        try:
            log_per_type([per_internal_a, per_internal_b], per_type_path)
        except DuplicateResultError:
            pass
        else:
            raise AssertionError("internal per-type duplicate was accepted")
        assert per_type_path.read_bytes() == per_before

    print("all metrics checks passed")


if __name__ == "__main__":
    _self_test()
