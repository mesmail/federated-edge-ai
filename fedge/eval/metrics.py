"""Window- and event-level evaluation.

Thresholding is label-free and local: each client sets its threshold to the
``q``-quantile of its own anomaly scores on its (anomaly-free) validation
windows. Scores of different clients are therefore never compared, which is
why ROC-AUC is computed per client and macro-averaged.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from fedge.data.simulator import BuildingSeries


def threshold_from_validation(val_scores: np.ndarray, quantile: float) -> float:
    if len(val_scores) == 0:
        raise ValueError("validation scores are empty; cannot calibrate threshold")
    return float(np.quantile(val_scores, quantile))


def binary_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    y = y.astype(bool)
    pred = pred.astype(bool)
    tp = int(np.sum(y & pred))
    fp = int(np.sum(~y & pred))
    fn = int(np.sum(y & ~pred))
    tn = int(np.sum(~y & ~pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return dict(precision=precision, recall=recall, f1=f1, fpr=fpr, tp=tp, fp=fp, fn=fn, tn=tn)


def safe_auc(y: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC, or NaN when only one class is present (AUC undefined)."""
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores))


def event_detection(buildings: list[BuildingSeries], building_ids: np.ndarray, end_idx: np.ndarray,
                    pred: np.ndarray, window: int, step_minutes: int, test_start: int = 0) -> dict[str, float]:
    """Event-level recall and detection latency.

    An event [start, end) is *detected* if any flagged window overlaps it,
    i.e. has its last step in ``[start, end - 1 + window - 1]``. Detection
    latency is (first flagged window end - event start) in minutes; it
    includes the unavoidable delay of the window and threshold.
    """
    flagged = pred.astype(bool)
    by_b: dict[int, np.ndarray] = {}
    for b in np.unique(building_ids):
        sel = (building_ids == b) & flagged
        by_b[int(b)] = np.sort(end_idx[sel])
    latencies, n_events, n_detected = [], 0, 0
    per_type: dict[str, list[int]] = {}
    for s in buildings:
        ends = by_b.get(s.profile.building_id, np.zeros(0, np.int64))
        for ev in s.events:
            if ev.start < test_start:  # e.g. training-contamination events
                continue
            lo, hi = ev.start, ev.end - 1 + window - 1
            hit = ends[(ends >= lo) & (ends <= hi)]
            n_events += 1
            det = len(hit) > 0
            per_type.setdefault(ev.kind, []).append(int(det))
            if det:
                n_detected += 1
                latencies.append(int(hit[0] - ev.start) * step_minutes)
    out = {
        "events": float(n_events),
        "event_recall": n_detected / n_events if n_events else float("nan"),
        "latency_min_mean": float(np.mean(latencies)) if latencies else float("nan"),
        "latency_min_median": float(np.median(latencies)) if latencies else float("nan"),
    }
    for kind, hits in per_type.items():
        out[f"recall_{kind}"] = float(np.mean(hits))
    return out
