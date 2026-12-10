# Migration from the original prototype

The four original scripts are kept **unchanged** in `legacy/` for traceability. Nothing was deleted.

| Legacy file | Replaced by | Why it was replaced rather than edited |
|---|---|---|
| `legacy/model.py` | `fedge/models/iforest.py`, `fedge/experiments.py` | Trained and scored on the same data and plotted interactively. Isolation Forest is now a baseline with proper train/val/test splits and metrics. |
| `legacy/server.py` | `fedge/serving/api.py` | It retrained at import and accepted only `x, y` query parameters (NaN → HTTP 500). The new API loads a saved artifact, takes a JSON window and validates its shape and finiteness. |
| `legacy/mqtt_ai_server.py` | `fedge/serving/mqtt_service.py` | It used the deprecated paho v1 API, crashed on malformed payloads and only printed results. The new service uses the v2 API, has a pure handler that never raises, publishes results and supports optional TLS and auth. |
| `legacy/device_simulator.py` | `fedge/serving/device_sim.py` | It ran an infinite loop at import, used a missing dependency and sent 2-D toy data. The new simulator streams synthetic building windows to HTTP or MQTT, or prints them with `--dry-run`. |

**Intentionally not carried over:** the endpoint `POST /predict?x=..&y=..` and the 2-feature
model. They have no meaning for five-channel building data. A client of the old endpoint must
switch to `POST /predict` with body `{"window": [[temp, humidity, co2, power, occupancy], ... 12 rows]}`.
