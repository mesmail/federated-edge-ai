# Research methodology and experimental protocol

## Refined research questions

The original questions were refined so that each one is testable with what this repository can
actually execute. Questions that need hardware are split into an executed part and a pending
hardware part.

| ID | Refined question | Experiment | Status |
|---|---|---|---|
| RQ1 | On synthetic, heterogeneous buildings, how does an FedAvg-trained autoencoder compare with centralized and purely local training, and with Isolation Forest, under an identical data, initialisation and epoch budget? | E1 | executed |
| RQ2 | How does the gap between FedAvg and centralized/local training change as client heterogeneity increases (h = 0, 0.5, 1.0) and versus an IID partition? | E2 | executed |
| RQ3 | How do measured FedAvg payload bytes scale with the number of clients (5–40), and how do they compare with a one-time raw-data upload? | E3 | executed |
| RQ4a | Does the autoencoder survive INT8 conversion for TFLite Micro with negligible detection loss, and what is its flash/RAM footprint? | E4 | executed (host) |
| RQ4b | What are on-device latency, arena usage and energy on an ESP32? | — | **pending hardware** |
| RQ5 | What trade-offs link accuracy, model size, communication and personalisation (global model vs locally fine-tuned head)? | E1 + E3 + E4 + E5 | executed for accuracy/size/bytes; energy pending |

## Experimental protocol

**Data.** Synthetic, from `fedge.data.simulator` (see `docs/DATASET.md`). Each client is a 28-day,
10-minute-cadence building. The split is chronological 60/20/20. Windows are 12 steps with stride 1.
Anomalies (1.5 events per test day) appear only in test data.

**Fairness within a seed.** All autoencoder methods use the same generated data, the same initial weights
(`AETrainer.initial_weights`), the same architecture (60-32-8-32-60, 4,484 parameters) and the
same optimiser (Adam, lr 1e-3, batch 64). Each method makes the same number of passes over every
client's data: local and centralized train for `rounds × local_epochs` = 40 epochs, and FedAvg runs
20 rounds × 2 local epochs. The optimiser state is reset at the start of every local update, so no
client keeps state between rounds.

**Methods.**

| Method | Training data seen by the trainer | Model used by client *k* |
|---|---|---|
| `local` | only client *k*'s windows | its own model |
| `centralized` | all clients' windows (raw upload) | one shared model |
| `fedavg` | client *k*'s windows, locally; server sees weights only | the global model |
| `fedavg_head_ft` (E5) | as fedavg, then 10 epochs of head-only fine-tuning on client *k*'s windows | global body + personal head |
| `iforest_local` / `iforest_central` | as local / centralized | 100-tree Isolation Forest |

**Thresholding (label-free, local).** Client *k* flags a window if its score exceeds the 0.99-quantile
of its own validation scores. No labels are used for calibration. This mirrors on-device operation.

**Metrics.**
- Window-level precision, recall, F1 and FPR are pooled over all clients' test windows.
- ROC-AUC is computed per client and macro-averaged (scores from different clients are not on one scale).
- Macro F1 is reported as well.
- Event-level recall: an event counts as detected if any overlapping window is flagged. It is reported per anomaly type.
- Detection latency is the time from event start to the first flagged window end, in minutes.
- Training time is wall-clock on the host. Inference time is host-CPU single-window scoring (not an MCU figure).
- Communication: measured serialized payload bytes for FedAvg. For centralized, an estimate of raw FP32 upload.
- Model size: parameter count and bytes (FP32, TFLite FP32/INT8). For Isolation Forest, node count × an assumed 12 B per node.

**Seeds.** E1, E2 and E5 use seeds 0–4, and E3 uses seeds 0–2. The seed fixes data generation, weight
initialisation, shuffling and client sampling. Results are reported as mean ± sample standard
deviation (ddof = 1). Paired differences are computed per seed, because the methods share data within a seed.

**Reproduce everything.**
```bash
pip install -r requirements.txt
bash scripts/run_all.sh            # E1–E3 (+ report); resumable
python -m fedge.experiments --config configs/e5_personalisation.yaml
python -m fedge.artifact && python -m fedge.tinyml.export
python scripts/make_report.py
```
The resolved configuration (`config.yaml`) and software versions (`environment.json`) are saved
next to every result.

## Threats to validity
- **External validity.** Synthetic data is the dominant threat. The relative ordering of methods may
  not transfer to real buildings. Absolute numbers should not be quoted as expected field performance.
- **Construct validity.** Window labels mark a window anomalous if any of its steps is anomalous. This
  gives a high prevalence (~0.33), which favours precision. Event-level metrics are reported for this
  reason.
- **Internal validity.** The hyperparameters (architecture, lr, epochs, quantile) were set a priori and
  were not tuned per method. A tuned local or centralized model could change the margins.
  Isolation Forest uses defaults.
- **Statistical.** Five seeds give coarse uncertainty. No significance tests are claimed. Paired
  per-seed differences are reported where they are informative.
- **Simulation of FL.** Clients run sequentially in one process. There are no network faults,
  stragglers or dropouts, and client fraction is 1.0 unless stated.

## Future work (ordered)
1. **Hardware validation** of the firmware: arena size, latency and energy (RQ4b).
2. **Real data**: a CASAS and/or BDG2 loader behind the `BuildingSeries` interface, after licence
   confirmation. Re-run E1–E5 unchanged.
3. **Personalised / partial FL**: E5 indicates head fine-tuning recovers part of the non-IID gap.
   Compare it against FedPer-style training (a private head during FL, Arivazhagan et al., 2019)
   and FedProx (Li et al., 2020).
4. **The proposal's contributions**: INT8-domain aggregation, energy-aware scheduling and MQTT/TLS cost
   measurement. None of these is implemented yet.
5. **Privacy mechanisms**: an empirical F1-vs-ε curve under DP-SGD (Abadi et al., 2016), and a
   secure-aggregation feasibility study (Bonawitz et al., 2017).
6. **Flower** at the gateway tier for multi-process and hierarchical experiments.

## References
- Abadi, M. et al. (2016). Deep Learning with Differential Privacy. *ACM CCS*.
- Arivazhagan, M. G. et al. (2019). Federated Learning with Personalization Layers. arXiv:1912.00818.
- Bonawitz, K. et al. (2017). Practical Secure Aggregation for Privacy-Preserving Machine Learning. *ACM CCS*.
- Kopparapu, K., & Lin, E. (2021). TinyFedTL: Federated Transfer Learning on Tiny Devices. arXiv:2110.01107 (PerCom 2022 demo).
- Li, T. et al. (2020). Federated Optimization in Heterogeneous Networks. *MLSys*. arXiv:1812.06127.
- McMahan, H. B. et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. *AISTATS*.
- Zhao, Y. et al. (2018). Federated Learning with Non-IID Data. arXiv:1806.00582.
