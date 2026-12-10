"""Isolation Forest baseline (Liu, Ting & Zhou, 2008), via scikit-learn.

Isolation Forest has no aggregatable parameter vector -- each model is a set
of randomly grown trees -- so standard FedAvg is NOT applied to it. It is used
only as (a) a per-client local baseline and (b) a centralized baseline.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

# Estimated bytes per node for a compact MCU encoding
# (feature idx u8 + threshold f32 + two child indices u16 + padding). ASSUMPTION.
BYTES_PER_NODE_ESTIMATE = 12


def fit_iforest(X: np.ndarray, n_estimators: int, seed: int) -> IsolationForest:
    model = IsolationForest(n_estimators=n_estimators, contamination="auto", random_state=seed)
    model.fit(X)
    return model


def iforest_score(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """Higher = more anomalous (negated sklearn ``score_samples``)."""
    if len(X) == 0:
        return np.zeros(0)
    return -model.score_samples(X)


def iforest_node_count(model: IsolationForest) -> int:
    return int(sum(est.tree_.node_count for est in model.estimators_))
