"""Deployable model artifact: global AE weights + one node's local calibration.

An edge node needs (a) the global model, (b) its *own* normalisation
statistics and (c) its *own* threshold. (b) and (c) are computed locally and
are never sent to the server; bundling them here is the on-device state.

CLI (trains a FedAvg model on synthetic data and writes an artifact)::

    python -m fedge.artifact --config configs/e1_main.yaml --seed 0 --client 0 --out artifacts/node0
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fedge.data.simulator import CHANNELS
from fedge.models.autoencoder import Weights, reconstruction_error


@dataclass
class ModelArtifact:
    weights: Weights
    mean: np.ndarray  # (C,)
    std: np.ndarray  # (C,)
    threshold: float
    window: int
    channels: tuple[str, ...] = CHANNELS
    synthetic_training_data: bool = True
    note: str = "Trained on SYNTHETIC smart-building data (fedge.data.simulator)."

    def preprocess(self, window_raw: np.ndarray) -> np.ndarray:
        """(W, C) raw readings -> (1, W*C) standardised vector."""
        w = np.asarray(window_raw, dtype=np.float32)
        if w.shape != (self.window, len(self.channels)):
            raise ValueError(f"expected window shape {(self.window, len(self.channels))}, got {w.shape}")
        if not np.all(np.isfinite(w)):
            raise ValueError("window contains NaN/inf; impute missing readings before scoring")
        return ((w - self.mean) / self.std).reshape(1, -1)

    def score(self, window_raw: np.ndarray) -> float:
        return float(reconstruction_error(self.weights, self.preprocess(window_raw))[0])

    def predict(self, window_raw: np.ndarray) -> dict:
        s = self.score(window_raw)
        return {"score": s, "threshold": self.threshold, "anomaly": bool(s > self.threshold)}

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "weights.npz", **{f"w{i}": w for i, w in enumerate(self.weights)})
        meta = {"mean": self.mean.tolist(), "std": self.std.tolist(), "threshold": self.threshold,
                "window": self.window, "channels": list(self.channels),
                "synthetic_training_data": self.synthetic_training_data, "note": self.note}
        (d / "meta.json").write_text(json.dumps(meta, indent=1))

    @classmethod
    def load(cls, directory: str | Path) -> "ModelArtifact":
        d = Path(directory)
        with np.load(d / "weights.npz") as z:
            weights = [z[f"w{i}"] for i in range(len(z.files))]
        m = json.loads((d / "meta.json").read_text())
        return cls(weights, np.array(m["mean"], np.float32), np.array(m["std"], np.float32),
                   float(m["threshold"]), int(m["window"]), tuple(m["channels"]),
                   bool(m["synthetic_training_data"]), m["note"])


def train_artifact(config_path: str, seed: int, client: int, out: str) -> ModelArtifact:
    from fedge.config import load_config
    from fedge.data.dataset import build_federated_data
    from fedge.eval.metrics import threshold_from_validation
    from fedge.fl.fedavg import FedAvgClient, run_fedavg
    from fedge.models.autoencoder import AETrainer

    cfg = load_config(config_path)
    data = build_federated_data(cfg.data, seed)
    m = cfg.model
    trainer = AETrainer(data.input_dim, m.hidden, m.latent, m.learning_rate, m.batch_size, seed)
    res = run_fedavg([FedAvgClient(c, trainer) for c in data.clients], trainer.initial_weights,
                     cfg.federated.rounds, cfg.federated.local_epochs, cfg.federated.client_fraction,
                     np.random.default_rng(seed + 10_000))
    c = data.clients[client]
    thr = threshold_from_validation(reconstruction_error(res.weights, c.val.X), cfg.eval.threshold_quantile)
    art = ModelArtifact(res.weights, c.mean, c.std, thr, data.window)
    art.save(out)
    # Calibration/test windows for TFLite quantisation and parity checks (synthetic, small).
    np.savez(Path(out) / "calibration.npz", val=c.val.X[:500], test=c.test.X, test_y=c.test.y)
    return art


def main() -> None:
    from fedge.logging_utils import setup_logging

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/e1_main.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--client", type=int, default=0)
    ap.add_argument("--out", default="artifacts/node0")
    a = ap.parse_args()
    setup_logging()
    art = train_artifact(a.config, a.seed, a.client, a.out)
    print(json.dumps({"out": a.out, "threshold": art.threshold}))


if __name__ == "__main__":
    main()
