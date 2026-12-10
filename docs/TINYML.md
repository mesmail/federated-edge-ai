# TinyML / ESP32 deployment path

**Status.** The conversion, the INT8 parity check and C-array generation are **implemented and
executed on the host**. The firmware is **written but not yet compiled or run on ESP32 hardware**.
The preprocessing module is compiled and unit-tested on the host. No hardware latency, memory or
energy figure in this repository is a measurement.

## Pipeline

```bash
python -m fedge.artifact --config configs/e1_main.yaml --seed 0 --client 0 --out artifacts/node0
python -m fedge.tinyml.export --artifact artifacts/node0 --out firmware/esp32/main \
       --report results/tinyml/export_report.json
```

1. `fedge.artifact` trains FedAvg (synthetic data) and bundles the global weights with node 0's
   *local* scaling statistics and threshold.
2. `fedge.tinyml.export` converts the model to TFLite FP32 and to **full-integer INT8**, using
   post-training quantisation with the node's own validation windows as the representative
   dataset and int8 input and output tensors. Integer-only inference follows Jacob et al. (2018).
3. It scores the node's test windows with the NumPy reference, TFLite FP32 and TFLite INT8 (reference
   kernels, no XNNPACK delegate), re-calibrates the threshold with the INT8 model as the device
   would, and reports detection parity.
4. It writes `model_data.h/.cc` (flatbuffer plus mean, std, threshold and quantisation constants) and
   `golden_window.h` (one raw test window with its expected INT8 score) for an on-device self-test.

## Results of the executed export (host, synthetic data, node 0, seed 0)
See `results/tinyml/export_report.json` and the E4 section of `results/REPORT.md`.

- 4,484 parameters. TFLite INT8 flatbuffer **10,744 B** (FP32 flatbuffer 20,268 B).
- The only operator is `FULLY_CONNECTED`, with ReLU fused. It is supported by TFLite Micro and needs a
  1-entry `MicroMutableOpResolver`.
- INT8 and FP32 detection are practically identical on this node (F1 0.647 vs 0.646; 99.2% of
  window decisions agree). This is one node and one seed, so it is indicative only.

## Memory budget (ESTIMATES)

| Item | Size | Basis |
|---|---|---|
| Model flatbuffer (flash, or RAM if copied) | 10.7 KB | measured file size |
| Peak int8 activations | 92 B | largest consecutive layer pair (60 + 32) |
| TFLM tensor arena | assumed ≤ 8 KB (`kArenaSize`) | **assumption.** The true value is printed by `arena_used_bytes()` on the device and must be recorded |
| Window buffer + standardised input + reconstruction | ≈ 0.7 KB | 12×5 + 60 + 60 floats |
| Head fine-tuning state (if done on device, not yet implemented) | ≈ 32 KB | head W, b (1,980 floats) + Adam moments ×2 + gradient = 4 × 1,980 × 4 B; plain SGD would need ≈ 16 KB |

The classic ESP32 (ESP32-D0WD) has 520 KB of on-chip SRAM, of which a few hundred KB are typically
available to the application after Wi-Fi and the RTOS. The estimates above use well under 10% of that.
This must still be confirmed on hardware, together with the TLS/MQTT stack, which is likely to
dominate RAM use.

## Hardware assumptions
- Target: ESP32 or ESP32-S3 at 240 MHz, ESP-IDF ≥ 5.0, Espressif's `esp-tflite-micro` component
  (ESP-NN optimised kernels where available).
- Sensors (planned; drivers are stubs): temperature/RH (e.g. SHT3x), CO₂ (e.g. SCD4x, NDIR), power
  (e.g. INA219 or a PZEM module), and an occupancy proxy. Channel order and units must match
  `kMean/kStd`: `temp °C, humidity %RH, co2 ppm, power kW, occupancy people`.
- Sampling cadence is 10 min and the window is 12 samples, so the first decision comes 2 h after boot. Inference
  runs once per sample. Latency is therefore not a binding constraint; energy and RAM are.

## Conversion constraints and caveats
- **Input clipping.** The INT8 input range is about [−1.8, 3.7] standardised units on node 0. Larger
  excursions saturate at the input. The firmware therefore computes the MSE against the
  **float** standardised input, not the clipped int8 one, so saturated anomalies still raise the
  score.
- The representative dataset is anomaly-free validation data, so output scales are tuned to normal
  behaviour. This is acceptable for reconstruction error, but it is a known source of drift.
- The thresholds are **per node**. A node that receives a new global model must re-calibrate on
  local data.
- TF 2.22 warns that `tf.lite.Interpreter` is deprecated in favour of LiteRT (`ai_edge_litert`).
  The converter still works. Migrating to LiteRT is a maintenance item.

## What must be measured on hardware (pending)
1. `arena_used_bytes()` after `AllocateTensors()`.
2. `Invoke()` latency, with ESP-NN on and off. `main.cc` prints the mean and minimum over 100 runs.
3. That the golden-window score matches `kGoldenExpectedScoreInt8` within about 1e-3.
4. Current draw per inference and per MQTT/TLS round (for RQ4/RQ5 energy claims).
5. Total RAM with Wi-Fi + TLS + MQTT + TFLM resident.

## References
- David, R. et al. (2021). TensorFlow Lite Micro: Embedded Machine Learning on TinyML Systems. *MLSys*. arXiv:2010.08678.
- Jacob, B. et al. (2018). Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. *CVPR*.
- Espressif. `esp-tflite-micro` component, https://components.espressif.com/components/espressif/esp-tflite-micro
