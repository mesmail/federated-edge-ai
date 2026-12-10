# Federated TinyML for Smart-Building Anomaly Detection

A research prototype that asks whether resource-constrained building IoT nodes can learn together to
detect abnormal conditions without sharing raw sensor data. It contains a synthetic
smart-building simulator, a lightweight autoencoder trained with **FedAvg**, local, centralized and
Isolation Forest baselines, a multi-seed evaluation harness, a TFLite INT8 export, and ESP32
(TFLite Micro) firmware.

> **Read this first.** Every result in this repository comes from **synthetic data** and
> **host-side simulation**. No real building data has been used, and nothing has yet been run on
> ESP32 hardware. See the status table below.

## Status

| Component | Implemented | Tested | Nature |
|---|---|---|---|
| Synthetic building simulator (5 channels, 5 anomaly types, missing values, non-IID) | ✅ | ✅ unit tests | simulated data |
| Preprocessing, chronological splits, natural/IID partitions | ✅ | ✅ | — |
| Keras autoencoder + NumPy reference forward pass | ✅ | ✅ | — |
| FedAvg (weighted), byte accounting, checkpoints | ✅ | ✅ | single-process simulation |
| Local / centralized / Isolation Forest baselines | ✅ | ✅ | — |
| FedAvg + local head-only fine-tuning (extension) | ✅ | ✅ | simulation |
| Multi-seed experiments E1–E5 and report | ✅ executed | — | synthetic data |
| FastAPI and MQTT inference services | ✅ | ✅ (MQTT handler without a broker) | live broker and TLS not tested |
| TFLite FP32/INT8 conversion and parity check | ✅ executed | ✅ | host interpreter |
| ESP32 firmware (ESP-IDF + esp-tflite-micro) | ✅ written | ⚠️ preprocessing host-tested only | **not built or run on hardware** |
| Sensor drivers, MQTT on device, on-device training | ❌ planned | — | — |
| Real datasets (CASAS, BDG2) | ❌ planned (licences reviewed) | — | — |
| Secure aggregation, differential privacy, TLS cost | ❌ planned | — | **no privacy guarantee is claimed** |
| Flower orchestration | ❌ deliberately deferred (see docs/ARCHITECTURE.md) | — | — |

## Key findings so far (synthetic data, mean ± std over seeds)

These come from executed runs. Each figure is traceable to `results/*/runs.csv`.

- **FedAvg ≈ centralized (RQ1).** With 10 heterogeneous synthetic buildings, the FedAvg autoencoder reaches
  F1 0.683 ± 0.025 (macro ROC-AUC 0.829 ± 0.015), against 0.670 ± 0.077 (0.813 ± 0.022) for centralized
  training. Both clearly beat Isolation Forest (F1 0.350–0.440).
- **But local models beat the shared model under strong heterogeneity (RQ2).** Per-building models
  reach F1 0.765 ± 0.016. The paired FedAvg − local F1 gap grows with heterogeneity: +0.004 ± 0.007 (h=0),
  −0.026 ± 0.016 (h=0.5), −0.082 ± 0.012 (h=1). FedAvg − centralized stays within noise at every level.
- **Fine-tuning only the output layer locally recovers most of that gap (E5).** Personalising the
  1,980-parameter head after FedAvg adds +0.056 ± 0.020 F1 (positive in 5/5 seeds), reaching
  0.740 ± 0.021, with no extra communication.
- **FedAvg is not a bandwidth saving at this sensing rate (RQ3).** Measured payloads grow linearly
  (3.6 → 28.7 MB for 5 → 40 clients, 20 rounds), with F1 roughly flat (0.68–0.70). For 10 clients,
  FedAvg moved ≈15× more bytes than uploading the raw training data. Break-even needs ≈249 days of
  data per training cycle. At this rate, the argument for FL rests on keeping data local.
- **The model fits easily on an MCU, on paper (RQ4a, host only).** 4,484 parameters; INT8 TFLite flatbuffer
  10,744 B using only `FULLY_CONNECTED`. INT8 F1 is 0.647 vs FP32 0.646 on one node (99.2% decision agreement).
  ESP32 latency, RAM and energy are **pending hardware**.
- **A detection blind spot.** Stuck-at sensor faults are rarely detected (event recall 0.14–0.24 for the
  autoencoder methods), because a frozen plausible value looks normal to a reconstruction model.

Full tables and figures: **[results/REPORT.md](results/REPORT.md)**.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                                  # Python test suite
python -m fedge.experiments --config configs/e1_main.yaml --seeds 0 --name quick   # ~3 min
bash scripts/run_all.sh                              # everything, ~1.5 h on 2 CPU cores
```

Serve a trained model:

```bash
python -m fedge.artifact --out artifacts/node0       # trains FedAvg on synthetic data
FEDGE_ARTIFACT=artifacts/node0 uvicorn fedge.serving.api:app --port 8000
python -m fedge.serving.device_sim --http http://127.0.0.1:8000/predict --count 10
```

Export for the microcontroller:

```bash
python -m fedge.tinyml.export --artifact artifacts/node0 --out firmware/esp32/main
cd firmware/esp32 && idf.py set-target esp32 && idf.py build flash monitor   # requires ESP-IDF
```

## Repository map

| Path | Content |
|---|---|
| `fedge/` | Python package (data, models, fl, eval, serving, tinyml) |
| `configs/` | one YAML file per experiment |
| `results/` | `runs.csv`, `summary.csv/md`, `config.yaml` and `environment.json` per experiment; `REPORT.md`; figures |
| `firmware/esp32/` | ESP-IDF firmware and host C++ test |
| `docs/` | audit, architecture, methodology, dataset, TinyML, migration, research summary |
| `legacy/` | the original prototype scripts, unchanged |

## Documentation
- [docs/RESEARCH_SUMMARY.md](docs/RESEARCH_SUMMARY.md): summary for academic supervisors
- [docs/AUDIT.md](docs/AUDIT.md): audit of the original prototype
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): design, what is transmitted, Flower decision
- [docs/METHODOLOGY.md](docs/METHODOLOGY.md): research questions, protocol, threats to validity, future work
- [docs/DATASET.md](docs/DATASET.md): simulator assumptions and limitations, public-dataset review
- [docs/TINYML.md](docs/TINYML.md): conversion, memory budget, hardware assumptions, pending measurements
- [docs/MIGRATION.md](docs/MIGRATION.md): what happened to each original file

## Privacy statement
Raw sensor windows never leave a client object during federated training. Only model parameters,
a sample count and a training-loss scalar are exchanged. Model updates can still leak information
about training data. This prototype implements **no** secure aggregation, differential privacy or
transport encryption, and it makes **no** formal privacy claim.
