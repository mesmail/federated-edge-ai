"""Typed experiment configuration loaded from YAML.

Every experiment is fully described by an :class:`ExperimentConfig`. The
resolved config is written next to every result so a run can be reproduced
exactly from its output directory.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    """Synthetic smart-building data generation (see docs/DATASET.md)."""

    n_clients: int = 10
    days_per_client: int = 28
    step_minutes: int = 10
    window: int = 12  # timesteps per model input window (12 x 10 min = 2 h)
    stride: int = 1
    # "natural": one building per client (non-IID by construction).
    # "iid": all windows pooled and shuffled uniformly across clients.
    partition: str = "natural"
    # Scales how far building profiles deviate from a common reference.
    # 0.0 -> all buildings share one profile; 1.0 -> default spread.
    heterogeneity: float = 1.0
    # For partition="iid": "building" standardises each building's windows with that
    # building's own train statistics BEFORE pooling (as its device would), so IID vs
    # natural differ only in client assignment. "client" standardises after pooling
    # (confounds partition with loss of per-building scaling; kept for transparency).
    iid_scaling: str = "building"
    missing_rate: float = 0.01  # per-reading dropout probability
    anomaly_events_per_test_day: float = 1.5
    train_contamination: float = 0.0  # anomaly events/day injected in training data
    split: tuple[float, float, float] = (0.6, 0.2, 0.2)  # chronological train/val/test


@dataclass
class ModelConfig:
    """Dense autoencoder over a flattened window."""

    hidden: int = 32
    latent: int = 8
    learning_rate: float = 1e-3
    batch_size: int = 64


@dataclass
class FederatedConfig:
    rounds: int = 20
    local_epochs: int = 2
    client_fraction: float = 1.0  # fraction of clients sampled per round
    checkpoint_every: int = 5
    head_ft_epochs: int = 10  # local head-only fine-tuning epochs for "fedavg_head_ft"


@dataclass
class EvalConfig:
    # Threshold = this quantile of reconstruction error on the client's own
    # (assumed anomaly-free) validation windows. Label-free calibration.
    threshold_quantile: float = 0.99
    if_n_estimators: int = 100


@dataclass
class ExperimentConfig:
    name: str = "default"
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    methods: list[str] = field(
        default_factory=lambda: ["local", "centralized", "fedavg", "iforest_local", "iforest_central"]
    )
    output_dir: str = "results"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def replace(self, **sections: Any) -> "ExperimentConfig":
        """Return a copy with nested overrides, e.g. ``replace(data={"n_clients": 5})``."""
        d = self.to_dict()
        for key, value in sections.items():
            if isinstance(value, dict):
                d[key].update(value)
            else:
                d[key] = value
        return from_dict(d)


_SECTIONS = {"data": DataConfig, "model": ModelConfig, "federated": FederatedConfig, "eval": EvalConfig}


def from_dict(d: dict[str, Any]) -> ExperimentConfig:
    kwargs: dict[str, Any] = {}
    known = {f.name for f in dataclasses.fields(ExperimentConfig)}
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    for key, value in d.items():
        if key in _SECTIONS:
            cls = _SECTIONS[key]
            sub_known = {f.name for f in dataclasses.fields(cls)}
            bad = set(value or {}) - sub_known
            if bad:
                raise ValueError(f"Unknown keys in '{key}': {sorted(bad)}")
            sub = dict(value or {})
            if key == "data" and "split" in sub:
                sub["split"] = tuple(sub["split"])
            kwargs[key] = cls(**sub)
        else:
            kwargs[key] = value
    cfg = ExperimentConfig(**kwargs)
    validate(cfg)
    return cfg


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, encoding="utf-8") as f:
        return from_dict(yaml.safe_load(f) or {})


def validate(cfg: ExperimentConfig) -> None:
    d = cfg.data
    if d.n_clients < 1:
        raise ValueError("data.n_clients must be >= 1")
    if d.iid_scaling not in {"building", "client"}:
        raise ValueError("data.iid_scaling must be 'building' or 'client'")
    if d.partition not in {"natural", "iid"}:
        raise ValueError("data.partition must be 'natural' or 'iid'")
    if abs(sum(d.split) - 1.0) > 1e-6 or any(s <= 0 for s in d.split):
        raise ValueError("data.split must be three positive fractions summing to 1")
    if not 0 <= d.missing_rate < 0.5:
        raise ValueError("data.missing_rate must be in [0, 0.5)")
    if d.window < 2 or d.stride < 1:
        raise ValueError("data.window must be >= 2 and data.stride >= 1")
    if not 0 < cfg.federated.client_fraction <= 1:
        raise ValueError("federated.client_fraction must be in (0, 1]")
    if not 0.5 < cfg.eval.threshold_quantile < 1:
        raise ValueError("eval.threshold_quantile must be in (0.5, 1)")
    allowed = {"local", "centralized", "fedavg", "fedavg_head_ft", "iforest_local", "iforest_central"}
    bad = set(cfg.methods) - allowed
    if bad:
        raise ValueError(f"Unknown methods: {sorted(bad)}")
