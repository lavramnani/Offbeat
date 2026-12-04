"""Ranking and validation-thresholded metrics for multi-label predictions."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from offbeat.data import LABELS


def ranking_metrics(labels, scores):
    """Per-class and macro AUROC and average precision.

    A class without both positives and negatives gets `None` and is left out of
    the macro averages. `classes_with_auroc` reports how many classes counted.
    """
    aurocs, aps = {}, {}

    for i, label in enumerate(LABELS):
        y = labels[:, i]
        valid = len(np.unique(y)) == 2
        aurocs[label] = float(roc_auc_score(y, scores[:, i])) if valid else None
        aps[label] = float(average_precision_score(y, scores[:, i])) if valid else None

    auc = [value for value in aurocs.values() if value is not None]
    ap = [value for value in aps.values() if value is not None]

    return {"macro_auroc": float(np.mean(auc)) if auc else None,
            "macro_ap": float(np.mean(ap)) if ap else None,
            "classes_with_auroc": len(auc), "auroc": aurocs, "ap": aps}


def thresholds_for_f1(labels, scores):
    """Per-class threshold that maximizes F1 on the given (validation) data."""
    thresholds = []

    for y, score in zip(labels.T, scores.T):
        if len(np.unique(y)) < 2:
            thresholds.append(0.5)
            continue

        precision, recall, candidates = precision_recall_curve(y, score)
        # The curve ends with an extra (precision 1, recall 0) point that has no
        # threshold so we drop it so F1 lines up with the candidate thresholds.
        total = precision[:-1] + recall[:-1]
        f1 = np.divide(2 * precision[:-1] * recall[:-1], total,
                       out=np.zeros_like(total), where=total > 0)

        # Choose the largest threshold
        best = np.flatnonzero(f1 == f1.max())[-1]
        thresholds.append(float(candidates[best]))

    return thresholds


def evaluate(labels, scores, thresholds):
    """Ranking metrics as well as per-class and exact-match results at fixed thresholds."""
    result = ranking_metrics(labels, scores)
    predicted = scores >= thresholds
    result["records"] = len(labels)

    # If all labels in a record are correct, then it's an "exact match"
    result["exact_match"] = float((predicted == labels).all(1).mean())

    result["per_class"] = {}
    for i, label in enumerate(LABELS):
        actual = labels[:, i].astype(bool)
        guess = predicted[:, i]

        tp = int((actual & guess).sum())
        fp = int((~actual & guess).sum())
        fn = int((actual & ~guess).sum())
        tn = int((~actual & ~guess).sum())

        result["per_class"][label] = {
            "positives": tp + fn, "f1": 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else None,
            "sensitivity": tp / (tp + fn) if tp + fn else None,
            "specificity": tn / (tn + fp) if tn + fp else None,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        }

    f1 = [row["f1"] for row in result["per_class"].values() if row["f1"] is not None]
    result["macro_f1"] = float(np.mean(f1)) if f1 else None

    return result
