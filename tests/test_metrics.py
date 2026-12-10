import numpy as np

from fedge.data.simulator import AnomalyEvent, BuildingProfile, BuildingSeries, sample_profile
from fedge.eval.metrics import binary_metrics, event_detection, safe_auc, threshold_from_validation


def test_binary_metrics():
    m = binary_metrics(np.array([1, 1, 0, 0, 0]), np.array([1, 0, 1, 0, 0]))
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and abs(m["fpr"] - 1 / 3) < 1e-12


def test_auc_undefined_single_class():
    assert np.isnan(safe_auc(np.zeros(5), np.arange(5)))
    assert safe_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0


def test_threshold_quantile():
    assert threshold_from_validation(np.arange(101.0), 0.99) == 99.0


def test_event_detection_latency():
    prof = sample_profile(0, 0.0, np.random.default_rng(0))
    s = BuildingSeries(prof, np.zeros((100, 5), np.float32), np.zeros(100, np.int8),
                       [AnomalyEvent("x", 50, 60), AnomalyEvent("y", 80, 85)])
    ends = np.arange(10, 100)
    pred = np.isin(ends, [53, 54])  # detects first event 3 steps late, misses second
    out = event_detection([s], np.zeros_like(ends), ends, pred, window=4, step_minutes=10)
    assert out["event_recall"] == 0.5 and out["latency_min_mean"] == 30.0
    assert out["recall_x"] == 1.0 and out["recall_y"] == 0.0
