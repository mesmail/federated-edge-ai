"""Local fine-tuning of the autoencoder's output layer ("head") in plain NumPy.

Motivation: E1 shows a single global model underfits strongly heterogeneous
buildings. Personalising only the last layer (cf. FedPer, Arivazhagan et al.,
2019; TinyFedTL, Kopparapu & Lin, 2022) keeps all but the head frozen, which
is the Tier-A on-device training mode in the research proposal.

The head is ``Dense(hidden -> D)`` = hidden*D + D parameters (1,980 with the
defaults). Back-propagation touches only these parameters, so the update can
be written as a short C routine on the MCU: forward through the frozen layers
once per sample, then a rank-1 gradient for the head. This module is that
routine's reference implementation (Adam, mini-batch, MSE loss).

The fine-tuned head is NEVER uploaded; it stays on the node.
"""

from __future__ import annotations

import numpy as np

from fedge.models.autoencoder import Weights


def frozen_features(weights: Weights, X: np.ndarray) -> np.ndarray:
    """Activations entering the head (output of all frozen layers, after ReLU)."""
    h = X.astype(np.float32)
    for i in range(len(weights) // 2 - 1):
        h = np.maximum(h @ weights[2 * i] + weights[2 * i + 1], 0.0)
    return h


def finetune_head(weights: Weights, X: np.ndarray, epochs: int, lr: float = 1e-3, batch_size: int = 64,
                  seed: int = 0) -> Weights:
    """Return a copy of ``weights`` with only the last layer (W, b) fine-tuned on ``X``."""
    out = [w.copy() for w in weights]
    if len(X) == 0 or epochs <= 0:
        return out
    rng = np.random.default_rng(seed)
    H = frozen_features(weights, X)  # frozen -> compute once
    W, b = out[-2].astype(np.float64), out[-1].astype(np.float64)
    mW, vW, mb, vb = (np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b))
    b1, b2, eps, t = 0.9, 0.999, 1e-7, 0
    D = X.shape[1]
    for _ in range(epochs):
        perm = rng.permutation(len(X))
        for s in range(0, len(X), batch_size):
            idx = perm[s:s + batch_size]
            h, x = H[idx], X[idx]
            err = h @ W + b - x  # (B, D)
            g = 2.0 * err / (len(idx) * D)  # d(mean squared error)/d(recon)
            gW, gb = h.T @ g, g.sum(0)
            t += 1
            for p, gr, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= b1
                m += (1 - b1) * gr
                v *= b2
                v += (1 - b2) * gr * gr
                p -= lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
    out[-2], out[-1] = W.astype(np.float32), b.astype(np.float32)
    return out


def head_param_count(weights: Weights) -> int:
    return int(weights[-2].size + weights[-1].size)
