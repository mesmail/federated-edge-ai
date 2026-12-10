# Technical audit of the original prototype (main @ `cafb6f5`)

Date: 2026-12-10. Scope: every file on `main`. The defects marked **verified** were
reproduced by running the code; the rest come from reading it.

## 1. Repository structure and status

| File | Lines | Purpose |
|---|---|---|
| `README.md` | 17 | Project description |
| `model.py` | 24 | Train and plot Isolation Forest on 2-D Gaussian data |
| `server.py` | 42 | FastAPI `POST /predict?x=&y=` |
| `mqtt_ai_server.py` | 42 | MQTT subscriber on `iot/sensor` that prints predictions |
| `device_simulator.py` | 34 | HTTP client posting random (x, y) every 2 s |
| `requirements.txt` | 5 | Unpinned dependencies |

There were 8 commits on `main` and no other branches. There was no package structure, no tests, no `.gitignore` and no licence.

**Implemented:** an Isolation Forest on two synthetic Gaussian features, served over HTTP and MQTT.
**Not implemented:** federated learning, neural models, ESP32 code, building-sensor data,
evaluation metrics, model persistence. The README correctly listed ESP32 and FL as future work.

## 2. File-by-file findings

### `model.py`
- It trains and "evaluates" on the same data. There is no split and no metric, so it cannot say how
  well anything detects anomalies.
- It imports `matplotlib`, which is not in `requirements.txt`. `plt.show()` blocks or fails on a headless machine.
- The model is never saved. The other two scripts retrain their own copies.
- `IsolationForest()` has no `random_state`, so it only reproduces because of the global
  `np.random.seed`.

### `server.py`
- It duplicates the training code from `model.py` and retrains at import time.
- `POST /predict` takes query parameters instead of a JSON body. **Verified:** a JSON body
  returns HTTP 422.
- **Verified:** `x=nan` returns **HTTP 500**, because there is no finite-value validation.
- It binds to `127.0.0.1`, so a device on the LAN (such as an ESP32) cannot reach it.
- It has no health or model-info endpoint and no logging.

### `mqtt_ai_server.py`
- `paho-mqtt` is missing from `requirements.txt`.
- `mqtt.Client()` uses the deprecated v1 callback API under paho-mqtt 2.x. **Verified:** it emits a
  `DeprecationWarning`.
- **Verified:** `suppress_exceptions` defaults to `False`, so an exception in `on_message`
  (invalid JSON or a missing `x`/`y`) propagates out of `loop_forever()` and **terminates the service**.
- `on_connect` ignores the result code. There is no TLS or authentication. Results are printed and
  never published.
- No script in the repository publishes to `iot/sensor`, so the MQTT path cannot be exercised
  end to end.

### `device_simulator.py`
- It imports `requests`, which is not in `requirements.txt`.
- An infinite loop runs at module import (no `if __name__ == "__main__"`), so it cannot be imported or
  tested.
- It has no seed, no request timeout and no exception handling. It crashes if the server is down.
- Its 20% anomaly rate does not match the model's 5% `contamination` setting.

### `requirements.txt`
It is unpinned, three runtime dependencies are missing (`requests`, `paho-mqtt`, `matplotlib`), and `pytest`
is listed although no tests exist.

### `README.md`
It describes "Edge AI anomaly detection", but inference runs on a server process, not on a device.
It has no install or run instructions.

## 3. Critical gaps against the research objective
1. There is no federated learning and no model with aggregatable parameters.
2. There is no realistic building data, no temporal structure, no non-IID clients and no missing values.
3. There is no evaluation protocol: no splits, no thresholds, no metrics, no seeds, no baselines.
4. There is no TinyML path: no TFLite export and no firmware.
5. Engineering problems: duplicated training code (×3), side effects at import, no configuration,
   no logging, no tests.

## 4. Disposition
The original scripts were moved unchanged to `legacy/` (see `docs/MIGRATION.md`). Each defect
above is addressed in the `fedge` package. The tests in `tests/test_serving.py` cover the
verified API and MQTT defects.
