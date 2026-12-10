"""Lightweight dense autoencoder (TensorFlow/Keras) for window reconstruction.

Architecture: ``D -> hidden -> latent -> hidden -> D`` (ReLU, linear output),
where ``D = window * channels``. With the defaults (D=60, hidden=32, latent=8)
the model has 4,484 parameters (~17.5 KB FP32), small enough for ESP32-class
SRAM (see docs/TINYML.md).

Scoring uses :func:`numpy_forward`, a dependency-free reference forward pass
that mirrors the arithmetic the firmware performs. Keras is used for training.
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

Weights = list[np.ndarray]


def build_autoencoder(input_dim: int, hidden: int, latent: int, learning_rate: float,
                      optimizer: str = "adam"):
    import keras

    inp = keras.Input(shape=(input_dim,), name="window")
    x = keras.layers.Dense(hidden, activation="relu", name="enc_1")(inp)
    z = keras.layers.Dense(latent, activation="relu", name="latent")(x)
    x = keras.layers.Dense(hidden, activation="relu", name="dec_1")(z)
    out = keras.layers.Dense(input_dim, activation=None, name="reconstruction")(x)
    model = keras.Model(inp, out, name="building_ae")
    opt = keras.optimizers.Adam(learning_rate) if optimizer == "adam" else keras.optimizers.SGD(learning_rate)
    model.compile(optimizer=opt, loss="mse")
    return model


def count_params(weights: Weights) -> int:
    return int(sum(w.size for w in weights))


def numpy_forward(weights: Weights, X: np.ndarray) -> np.ndarray:
    """Reference forward pass. ``weights`` = [W1,b1,W2,b2,W3,b3,W4,b4]."""
    h = X.astype(np.float32)
    n_layers = len(weights) // 2
    for i in range(n_layers):
        h = h @ weights[2 * i] + weights[2 * i + 1]
        if i < n_layers - 1:
            h = np.maximum(h, 0.0)
    return h


def reconstruction_error(weights: Weights, X: np.ndarray) -> np.ndarray:
    """Per-window mean squared reconstruction error (the anomaly score)."""
    if len(X) == 0:
        return np.zeros(0, np.float32)
    R = numpy_forward(weights, X)
    return np.mean((R - X) ** 2, axis=1)


class AETrainer:
    """Wraps one compiled Keras model and trains it from given starting weights.

    In simulation a single trainer is reused as a *compute resource* by many
    clients (avoids re-tracing). Each call starts from the supplied weights
    and a freshly reset optimizer, so no state leaks between clients: the only
    thing a client keeps is its own data.
    """

    def __init__(self, input_dim: int, hidden: int, latent: int, learning_rate: float,
                 batch_size: int, seed: int, optimizer: str = "adam") -> None:
        import keras

        keras.utils.set_random_seed(seed)
        self.model = build_autoencoder(input_dim, hidden, latent, learning_rate, optimizer)
        self.batch_size = batch_size
        self.initial_weights: Weights = [w.copy() for w in self.model.get_weights()]

    def _reset_optimizer(self) -> None:
        # Zero step counter and moment estimates; keep the learning rate.
        for v in self.model.optimizer.variables:
            if "learning_rate" in v.name:
                continue
            v.assign(np.zeros(v.shape, dtype=v.dtype))

    def train(self, weights: Weights, X: np.ndarray, epochs: int, reset_optimizer: bool = True
              ) -> tuple[Weights, float]:
        """Train from ``weights`` on ``X`` for ``epochs``; return (new_weights, last_loss)."""
        self.model.set_weights(weights)
        if reset_optimizer:
            self._reset_optimizer()
        if len(X) == 0 or epochs <= 0:
            return [w.copy() for w in weights], float("nan")
        hist = self.model.fit(X, X, epochs=epochs, batch_size=self.batch_size, shuffle=True, verbose=0)
        return [w.copy() for w in self.model.get_weights()], float(hist.history["loss"][-1])
