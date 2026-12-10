# Research summary for academic supervisors

**Project:** Federated TinyML for smart-building anomaly detection
**Candidate:** Mohammad Esmail · **Repository:** `mesmail/federated-edge-ai`, branch `dev/federated-tinyml`
**Status date:** 2026-12-10

## Aim
To find out whether resource-constrained building IoT nodes (ESP32 class) can learn an anomaly
detector together without sharing raw sensor data, and what this costs in accuracy,
communication and model size compared with local, centralized and classical baselines.

## What exists today
- A reproducible Python research harness. It includes a physics-informed **synthetic** building simulator
  (temperature, humidity, CO₂, power and occupancy; five injected anomaly types; missing readings; a
  tunable non-IID heterogeneity level). It also includes a 4,484-parameter dense autoencoder, FedAvg with
  measured payload accounting, local, centralized and Isolation Forest baselines, label-free per-node
  thresholds, and window- and event-level metrics. Every experiment is run over multiple seeds.
- An INT8 TFLite export with a parity check. It produces a 10.7 KB model that uses one operator type
  (`FULLY_CONNECTED`).
- ESP-IDF / TFLite Micro firmware with a self-test and latency benchmark. It is **not yet run on hardware**.
- 46 automated tests: 45 in Python and 1 in C++ on the host.

## Results (synthetic data only; mean ± std over 5 seeds unless stated)

| Question | Result |
|---|---|
| RQ1: FedAvg vs centralized | FedAvg F1 0.683 ± 0.025 vs centralized 0.670 ± 0.077 (ROC-AUC 0.829 vs 0.813): comparable. Both beat Isolation Forest (F1 ≤ 0.44). |
| RQ2: non-IID | FedAvg tracks centralized at every heterogeneity level. A per-building local model overtakes both as heterogeneity grows (paired FedAvg − local F1: +0.004 → −0.026 → −0.082 for h = 0, 0.5, 1). |
| Extension E5 | Local fine-tuning of only the output layer (1,980 params, never uploaded) adds +0.056 ± 0.020 F1 to FedAvg (5/5 seeds). It closes about 69% of the gap to local models at no extra communication cost. |
| RQ3: communication | Bytes grow linearly with clients (3.6 → 28.7 MB, 5 → 40 clients, 20 rounds; 3 seeds). At 10-minute building telemetry, FedAvg moves ≈15× more data than uploading the raw training set. Break-even needs ≈249 days of data per training cycle. |
| RQ4a: TinyML fit | INT8 detection is indistinguishable from FP32 on the evaluated node (F1 0.647 vs 0.646; 1 node, 1 seed). Flash ≈ 10.7 KB. Activation memory is tiny. |
| RQ4b: on-device cost | **Pending hardware.** No ESP32 latency, arena or energy figure is claimed. |

## What the results mean for the research direction
1. **Personalisation is necessary, not optional.** One global model is a compromise across
   heterogeneous buildings. A trainable on-device head with a frozen shared body, which is the Tier-A design
   of the proposal, is supported by E5 as the right structural choice.
2. **Privacy, not bandwidth, is the defensible motivation at low sensing rates.** E3 shows FL is
   bandwidth-negative for 5-channel, 10-minute telemetry unless payloads shrink. This strengthens the case
   for the proposal's INT8-domain aggregation, which cuts the payload by about 4×. The abstract's
   bandwidth claim should be scoped accordingly.
3. **Reconstruction-based detectors miss stuck-at faults** (event recall ≤ 0.24). A simple
   rule-based variance check alongside the model is a pragmatic complement worth evaluating.

## Limitations (stated plainly)
- All data is synthetic, generated from author-chosen parameters. It is not fitted to or validated against
  any real building.
- FL is simulated in one process: no stragglers, dropouts or network faults, and full participation.
- No privacy mechanism is implemented. Updates are visible to the server in plaintext.
- Hyperparameters were fixed a priori and were not tuned per method. Five seeds give coarse uncertainty,
  and no significance tests are claimed.
- Window-level anomaly prevalence (~0.33) is far above realistic levels, which inflates precision.

## Next milestones
1. Flash the firmware on an ESP32 and record the arena, latency, golden-vector parity and current draw.
2. Add a CASAS (CC BY 4.0) loader for real residential temperature and occupancy. Confirm the BDG2 licence
   before using its power data.
3. Implement FedPer-style training (private head during FL) and FedProx, and compare them with E5.
4. Run the MQTT/TLS round-cost measurement and INT8-domain aggregation, the proposal's core contributions.

## Key references
McMahan et al. (2017) FedAvg · Liu, Ting & Zhou (2008) Isolation Forest · David et al. (2021) TFLite Micro ·
Jacob et al. (2018) integer-only quantisation · Arivazhagan et al. (2019) FedPer · Kopparapu & Lin (2021)
TinyFedTL · Li et al. (2020) FedProx · Zhao et al. (2018) non-IID FL · Beutel et al. (2020) Flower ·
Zhu et al. (2019) gradient leakage · Cook et al. (2013) CASAS · Miller et al. (2020) BDG2.
Full citations are in `docs/METHODOLOGY.md`, `docs/ARCHITECTURE.md`, `docs/DATASET.md` and `docs/TINYML.md`.
