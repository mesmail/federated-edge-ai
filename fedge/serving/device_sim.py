"""Simulated device publisher (replaces ``legacy/device_simulator.py``).

Streams sliding windows of a SYNTHETIC building to the MQTT service or the
HTTP API. ``--dry-run`` prints payloads without any network access.

    python -m fedge.serving.device_sim --dry-run --count 3
    python -m fedge.serving.device_sim --http http://127.0.0.1:8000/predict
    python -m fedge.serving.device_sim --mqtt localhost
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator

import numpy as np

from fedge.data.dataset import impute_ffill
from fedge.data.simulator import simulate_building


def window_stream(building_id: int, seed: int, window: int, days: int = 3,
                  anomaly_rate: float = 2.0) -> Iterator[tuple[list[list[float]], int]]:
    s = simulate_building(building_id, days, 10, 1.0, np.random.default_rng(seed),
                          [((0, days * 144), anomaly_rate)])
    vals = impute_ffill(s.values)
    for end in range(window - 1, len(vals)):
        yield vals[end - window + 1:end + 1].round(3).tolist(), int(s.labels[end - window + 1:end + 1].max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="node0")
    ap.add_argument("--building", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=12)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--interval", type=float, default=0.5)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--http")
    g.add_argument("--mqtt", metavar="HOST")
    a = ap.parse_args()

    client = None
    if a.mqtt:
        import paho.mqtt.client as mqtt
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        client.connect(a.mqtt, 1883, 60)
        client.loop_start()
    for i, (win, label) in enumerate(window_stream(a.building, a.seed, a.window)):
        if i >= a.count:
            break
        body = {"window": win, "device_id": a.device}
        if a.dry_run:
            print(json.dumps({"i": i, "true_label": label, "last_row": win[-1]}))
        elif a.http:
            import httpx
            try:
                r = httpx.post(a.http, json=body, timeout=5.0)
                print(i, "label", label, "->", r.json())
            except httpx.HTTPError as e:
                print(i, "request failed:", e)
        else:
            client.publish(f"fedge/{a.device}/window", json.dumps({"window": win}), qos=1)
        time.sleep(0 if a.dry_run else a.interval)
    if client is not None:
        client.loop_stop()


if __name__ == "__main__":
    main()
