"""Preprocessing and client partitioning.

Pipeline (identical for every method so comparisons are fair):

1. Simulate one synthetic building per client (``natural`` partition), with
   anomaly events placed only in the test segment (and optionally the
   training segment, ``train_contamination``).
2. Impute missing readings on-stream (forward fill), as a device would.
3. Split each building's stream chronologically into train/val/test
   segments; windows never straddle a split boundary (no temporal leakage).
4. Window each segment (``window`` steps, ``stride``).
5. Partition: ``natural`` keeps one building per client (non-IID);
   ``iid`` pools windows of each split across buildings and deals them out
   uniformly at random.
6. Standardise each client with statistics from *its own* training windows
   only, so no cross-client information leaks through preprocessing. For
   ``iid`` with ``iid_scaling="building"`` (default) each building's windows
   are standardised with that building's own statistics before pooling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fedge.config import DataConfig
from fedge.data.simulator import CHANNELS, BuildingSeries, simulate_building


@dataclass
class Split:
    X: np.ndarray  # (N, window * C) float32, standardised
    y: np.ndarray  # (N,) int8 window label: 1 if any step is anomalous
    building: np.ndarray  # (N,) int building id of each window
    end_idx: np.ndarray  # (N,) timestep index of the window's last step


@dataclass
class ClientData:
    client_id: int
    train: Split
    val: Split
    test: Split
    mean: np.ndarray  # (C,) per-channel normalisation statistics
    std: np.ndarray

    @property
    def n_train(self) -> int:
        return int(len(self.train.X))


@dataclass
class FederatedData:
    clients: list[ClientData]
    buildings: list[BuildingSeries]
    window: int
    n_channels: int
    boundaries: tuple[int, int, int]  # (train_end, val_end, T) in timesteps

    @property
    def input_dim(self) -> int:
        return self.window * self.n_channels


def impute_ffill(values: np.ndarray) -> np.ndarray:
    """Forward-fill NaNs per channel; leading NaNs take the first valid value."""
    out = values.astype(np.float32).copy()
    for j in range(out.shape[1]):
        col = out[:, j]
        mask = np.isnan(col)
        if not mask.any():
            continue
        if mask.all():
            col[:] = 0.0
            continue
        idx = np.where(~mask, np.arange(len(col)), 0)
        np.maximum.accumulate(idx, out=idx)
        col[:] = col[idx]
        first = np.argmax(~mask)
        col[:first] = col[first]
    return out


def make_windows(values: np.ndarray, labels: np.ndarray, lo: int, hi: int, window: int,
                 stride: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sliding windows fully inside ``[lo, hi)``. Returns (X (N,W,C), y (N,), end_idx (N,))."""
    ends = np.arange(lo + window - 1, hi, stride)
    if len(ends) == 0:
        return (np.zeros((0, window, values.shape[1]), np.float32), np.zeros(0, np.int8),
                np.zeros(0, np.int64))
    idx = ends[:, None] - np.arange(window - 1, -1, -1)[None, :]
    X = values[idx]
    y = labels[idx].max(axis=1).astype(np.int8)
    return X.astype(np.float32), y, ends.astype(np.int64)


def segment_boundaries(T: int, split: tuple[float, float, float]) -> tuple[int, int, int]:
    a = int(round(T * split[0]))
    b = int(round(T * (split[0] + split[1])))
    return a, b, T


def _raw_splits(series: BuildingSeries, bounds: tuple[int, int, int], window: int, stride: int):
    vals = impute_ffill(series.values)
    a, b, T = bounds
    out = {}
    for name, (lo, hi) in {"train": (0, a), "val": (a, b), "test": (b, T)}.items():
        X, y, end = make_windows(vals, series.labels, lo, hi, window, stride)
        out[name] = (X, y, np.full(len(y), series.profile.building_id), end)
    return out


def _standardise(raw: dict, mean: np.ndarray, std: np.ndarray) -> dict[str, Split]:
    res = {}
    for name, (X, y, bld, end) in raw.items():
        Xn = ((X - mean) / std).reshape(len(X), -1).astype(np.float32)
        res[name] = Split(Xn, y, bld, end)
    return res


def build_federated_data(cfg: DataConfig, seed: int) -> FederatedData:
    """Generate, preprocess, and partition the synthetic dataset for one seed."""
    rng = np.random.default_rng(seed)
    steps_per_day = 24 * 60 // cfg.step_minutes
    T = cfg.days_per_client * steps_per_day
    bounds = segment_boundaries(T, cfg.split)
    a, b, _ = bounds
    segments = [((b, T), cfg.anomaly_events_per_test_day)]
    if cfg.train_contamination > 0:
        segments.append(((0, a), cfg.train_contamination))

    buildings = [
        simulate_building(k, cfg.days_per_client, cfg.step_minutes, cfg.heterogeneity,
                          np.random.default_rng(rng.integers(2**63)), segments, cfg.missing_rate)
        for k in range(cfg.n_clients)
    ]
    raws = [_raw_splits(s, bounds, cfg.window, cfg.stride) for s in buildings]

    building_scaled = cfg.partition == "iid" and cfg.iid_scaling == "building"
    if building_scaled:
        scaled = []
        for raw in raws:
            flat = raw["train"][0].reshape(-1, raw["train"][0].shape[-1])
            mu, sd = flat.mean(axis=0), np.maximum(flat.std(axis=0), 1e-3)
            scaled.append({k: ((v[0] - mu) / sd,) + tuple(v[1:]) for k, v in raw.items()})
        raws = scaled

    if cfg.partition == "iid":
        pooled = {}
        for name in ("train", "val", "test"):
            parts = [r[name] for r in raws]
            cat = [np.concatenate([p[i] for p in parts]) for i in range(4)]
            perm = rng.permutation(len(cat[1]))
            chunks = np.array_split(perm, cfg.n_clients)
            pooled[name] = [tuple(c[ch] for c in cat) for ch in chunks]
        raws = [{name: pooled[name][k] for name in pooled} for k in range(cfg.n_clients)]

    clients = []
    for k, raw in enumerate(raws):
        Xtr = raw["train"][0]
        flat = Xtr.reshape(-1, Xtr.shape[-1])
        if building_scaled:  # already standardised per building upstream
            mean, std = np.zeros(flat.shape[1], np.float32), np.ones(flat.shape[1], np.float32)
        else:
            mean = flat.mean(axis=0)
            std = np.maximum(flat.std(axis=0), 1e-3)
        sp = _standardise(raw, mean, std)
        clients.append(ClientData(k, sp["train"], sp["val"], sp["test"], mean.astype(np.float32),
                                  std.astype(np.float32)))
    return FederatedData(clients, buildings, cfg.window, len(CHANNELS), bounds)
