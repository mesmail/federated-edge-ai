# Architecture

## Package layout

```
fedge/
  config.py            typed YAML configuration + validation
  logging_utils.py     JSON-lines structured logging
  data/simulator.py    SYNTHETIC smart-building generator (physics-informed, anomaly injection)
  data/dataset.py      imputation, windowing, chronological splits, IID/natural partition, per-client scaling
  models/autoencoder.py  Keras dense AE (training) + NumPy reference forward pass (scoring)
  models/head.py       NumPy head-only fine-tuning (reference for an on-device C routine)
  models/iforest.py    Isolation Forest baseline (never federated)
  fl/fedavg.py         FedAvg clients/server, wire format, byte accounting, checkpoints
  eval/metrics.py      window metrics, macro ROC-AUC, event recall, detection latency
  experiments.py       multi-seed runner (local / centralized / fedavg / fedavg_head_ft / IF)
  artifact.py          deployable bundle: global weights + node-local scaling and threshold
  serving/api.py       FastAPI inference (gateway-side reference)
  serving/mqtt_service.py  MQTT inference service
  serving/device_sim.py    synthetic device publisher
  tinyml/export.py     TFLite FP32/INT8 conversion, parity check, C arrays for firmware
firmware/esp32/        ESP-IDF + esp-tflite-micro inference firmware (not yet run on hardware)
configs/               one YAML per experiment
scripts/               run_all.sh, make_report.py
tests/                 pytest suite (Python) ; firmware/esp32/test_host (C++)
legacy/                original prototype, unchanged
```

## Data flow of one federated experiment (simulation)

```
simulate_building (one per client)  ->  impute -> split (chronological) -> window
      -> partition (natural | iid) -> per-client standardisation
for round r = 1..R:
   server: serialize(global weights)  --- downlink bytes --->  each selected client
   client: train E local epochs on ITS OWN windows
   client: serialize(updated weights) + n_k + loss  --- uplink bytes --->  server
   server: FedAvg (weighted by n_k), checkpoint every k rounds
each client: threshold = q-quantile of its own validation scores (stays local)
evaluate on each client's own test windows -> pooled window metrics, macro AUC, event latency
```

## What is transmitted

| Direction | Content | Size with defaults |
|---|---|---|
| server → client | global AE parameters, float32 | 4 × 4,484 = 17,936 B |
| client → server | updated AE parameters, float32 | 17,936 B |
| client → server | `n_k` (uint32) and last local training loss (float32) | 8 B |

The following are **never transmitted**: raw readings, windows, labels, normalisation statistics,
thresholds, and (in `fedavg_head_ft`) the personalised head.

The byte counts are measured from the serialized buffers. They exclude MQTT, TCP and TLS framing.

**Privacy status, stated precisely.** Raw data stays on the client object. The server sees every
individual update in plaintext. Model updates can leak information about the training data (Zhu
et al., 2019). This system does **not** implement secure aggregation, differential privacy or
transport encryption, and it makes no formal privacy claim.

## Design decisions

**FedAvg on an autoencoder, not on Isolation Forest.** FedAvg averages parameter vectors that
share a coordinate system (McMahan et al., 2017). An Isolation Forest is a set of randomly grown
trees with no common parameterisation (Liu et al., 2008), so averaging is undefined. It is kept
only as a local and a centralized baseline.

**Flower: evaluated, not adopted (yet).** Flower is a framework-agnostic FL framework that targets
heterogeneous edge devices (Beutel et al., 2020). It was not adopted for this stage, for three reasons:

1. In simulation, FedAvg is roughly 30 lines of NumPy (`fl/fedavg.py`). Every byte and every
   aggregation step is visible and tested. Adding Flower's runtime would add a large dependency
   without adding any capability this stage needs.
2. Flower clients talk to the server over gRPC, which is not a practical transport for an ESP32. The
   research proposal (§3.5.1, Fig. 1) already places Flower only at the gateway and server tiers,
   with nodes on MQTT.
3. Flower's value appears with hierarchical or real multi-process deployment (Tier B: a Raspberry
   Pi gateway proxying MQTT nodes).

**Implication.** `fedavg()` takes `(weights, n_k)` pairs and returns weights, which is the same
contract as a Flower strategy's `aggregate_fit`. Wrapping it as a custom Flower strategy at the
gateway tier is a contained change for Tier B. Until then, results are single-process simulations
and are labelled as such.

**Per-client normalisation and local thresholds.** Each node scales and thresholds with its own
statistics. This mirrors what a device can do without sharing data. It also avoids
cross-client leakage through preprocessing, consistent with proposal §3.3.

**NumPy reference forward pass.** Scoring uses `numpy_forward`, not Keras. It is fast, deterministic
and arithmetically identical to the firmware's float path. The exporter checks it against the
TFLite FP32 and INT8 interpreters.

## References
- Beutel, D. J. et al. (2020). *Flower: A Friendly Federated Learning Research Framework*. arXiv:2007.14390.
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. *IEEE ICDM*.
- McMahan, H. B. et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. *AISTATS*. arXiv:1602.05629.
- Zhu, L., Liu, Z., & Han, S. (2019). Deep Leakage from Gradients. *NeurIPS*.
