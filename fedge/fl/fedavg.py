"""Federated Averaging (McMahan et al., 2017) over simulated edge clients.

What is transmitted per round (application payload, measured in bytes):

* downlink, server -> each selected client: the global model parameters
  (FP32, ``4 * n_params`` bytes).
* uplink, client -> server: the locally updated parameters (FP32,
  ``4 * n_params`` bytes) plus 8 bytes of metadata: the number of local
  training windows ``n_k`` (uint32, needed for the weighted average) and the
  final local training loss (float32, for monitoring only).

Never transmitted: raw sensor readings, windows, labels, normalisation
statistics, or anomaly thresholds. Those stay inside :class:`FedAvgClient`.

Not implemented (and therefore NOT claimed): secure aggregation, differential
privacy, transport encryption. The server sees each client's individual
update in plaintext. Transport/protocol framing (MQTT/TCP/TLS headers) is not
included in the byte counts.
"""

from __future__ import annotations

import json
import struct
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from fedge.data.dataset import ClientData
from fedge.logging_utils import get_logger, log_event
from fedge.models.autoencoder import AETrainer, Weights

log = get_logger(__name__)


# ---------------------------------------------------------------- wire format
def serialize_weights(weights: Weights) -> bytes:
    """Concatenate all tensors as little-endian float32 (shapes are fixed by the architecture)."""
    return np.concatenate([w.astype("<f4").ravel() for w in weights]).tobytes()


def deserialize_weights(buf: bytes, template: Weights) -> Weights:
    flat = np.frombuffer(buf, dtype="<f4")
    expected = sum(w.size for w in template)
    if flat.size != expected:
        raise ValueError(f"payload has {flat.size} floats, expected {expected}")
    out, i = [], 0
    for w in template:
        out.append(flat[i:i + w.size].reshape(w.shape).astype(np.float32))
        i += w.size
    return out


def fedavg(updates: list[tuple[Weights, int]]) -> Weights:
    """Sample-size-weighted average of client parameter lists."""
    if not updates:
        raise ValueError("no updates to aggregate")
    total = sum(n for _, n in updates)
    if total <= 0:
        raise ValueError("total sample count must be positive")
    agg = [np.zeros_like(w, dtype=np.float64) for w in updates[0][0]]
    for weights, n in updates:
        for a, w in zip(agg, weights):
            a += (n / total) * w
    return [a.astype(np.float32) for a in agg]


# --------------------------------------------------------------------- client
class FedAvgClient:
    """A simulated edge node. Its ``_data`` never leaves this object."""

    def __init__(self, data: ClientData, trainer: AETrainer) -> None:
        self._data = data
        self._trainer = trainer
        self.client_id = data.client_id

    def fit(self, global_payload: bytes, template: Weights, local_epochs: int) -> bytes:
        weights = deserialize_weights(global_payload, template)
        new, loss = self._trainer.train(weights, self._data.train.X, local_epochs)
        meta = struct.pack("<If", self._data.n_train, loss if np.isfinite(loss) else 0.0)
        return serialize_weights(new) + meta


def parse_update(payload: bytes, template: Weights) -> tuple[Weights, int, float]:
    n, loss = struct.unpack("<If", payload[-8:])
    return deserialize_weights(payload[:-8], template), int(n), float(loss)


# --------------------------------------------------------------------- server
@dataclass
class RoundLog:
    round: int
    participants: list[int]
    downlink_bytes: int
    uplink_bytes: int
    mean_client_loss: float
    seconds: float


@dataclass
class FedAvgResult:
    weights: Weights
    history: list[RoundLog] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(r.downlink_bytes + r.uplink_bytes for r in self.history)

    @property
    def uplink_bytes(self) -> int:
        return sum(r.uplink_bytes for r in self.history)

    @property
    def downlink_bytes(self) -> int:
        return sum(r.downlink_bytes for r in self.history)


def run_fedavg(clients: list[FedAvgClient], initial: Weights, rounds: int, local_epochs: int,
               client_fraction: float, rng: np.random.Generator,
               checkpoint_dir: Path | None = None, checkpoint_every: int = 5) -> FedAvgResult:
    """Synchronous FedAvg. Returns the final global model and per-round logs."""
    template = [w.copy() for w in initial]
    global_w = [w.copy() for w in initial]
    m = max(1, int(round(client_fraction * len(clients))))
    result = FedAvgResult(weights=global_w)
    for r in range(1, rounds + 1):
        t0 = time.perf_counter()
        chosen = sorted(rng.choice(len(clients), size=m, replace=False).tolist())
        down = serialize_weights(global_w)
        updates, losses, up_bytes = [], [], 0
        for k in chosen:
            payload = clients[k].fit(down, template, local_epochs)
            up_bytes += len(payload)
            w, n, loss = parse_update(payload, template)
            updates.append((w, n))
            losses.append(loss)
        global_w = fedavg(updates)
        rl = RoundLog(r, chosen, len(down) * len(chosen), up_bytes, float(np.mean(losses)),
                      time.perf_counter() - t0)
        result.history.append(rl)
        log_event(log, "fedavg_round", **asdict(rl) | {"participants": len(chosen)})
        if checkpoint_dir is not None and (r % checkpoint_every == 0 or r == rounds):
            save_checkpoint(checkpoint_dir / f"global_round_{r:03d}.npz", global_w, r)
    result.weights = global_w
    if checkpoint_dir is not None:
        (checkpoint_dir / "history.json").write_text(json.dumps([asdict(h) for h in result.history], indent=1))
    return result


def save_checkpoint(path: Path, weights: Weights, round_idx: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, round=round_idx, **{f"w{i}": w for i, w in enumerate(weights)})


def load_checkpoint(path: Path) -> tuple[Weights, int]:
    with np.load(path) as z:
        n = len([k for k in z.files if k.startswith("w")])
        return [z[f"w{i}"] for i in range(n)], int(z["round"])
