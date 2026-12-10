"""MQTT inference service (replaces ``legacy/mqtt_ai_server.py``).

Subscribes to ``<prefix>/+/window`` and publishes the result for each window
to ``<prefix>/<device_id>/anomaly``. Payload in::

    {"window": [[temp, humidity, co2, power, occupancy], ...]}   # W rows

Fixes relative to the legacy script: paho-mqtt v2 callback API, malformed
payloads are logged and reported instead of crashing the loop, results are
published (not only printed), optional TLS / username via environment.

Environment: FEDGE_ARTIFACT, MQTT_HOST (localhost), MQTT_PORT (1883),
MQTT_PREFIX (fedge), MQTT_TLS_CA (path; enables TLS), MQTT_USERNAME,
MQTT_PASSWORD. TLS support is wired but NOT tested against a live broker.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from fedge.artifact import ModelArtifact
from fedge.logging_utils import get_logger, log_event, setup_logging

log = get_logger(__name__)


def handle_message(artifact: ModelArtifact, topic: str, payload: bytes, prefix: str = "fedge"
                   ) -> tuple[str, dict[str, Any]]:
    """Pure handler: returns (response_topic, response_dict). Never raises."""
    parts = topic.split("/")
    device = parts[1] if len(parts) == 3 and parts[0] == prefix and parts[2] == "window" else "unknown"
    out_topic = f"{prefix}/{device}/anomaly"
    try:
        msg = json.loads(payload.decode("utf-8"))
        if not isinstance(msg, dict) or "window" not in msg:
            raise ValueError("payload must be a JSON object with a 'window' field")
        result = artifact.predict(np.asarray(msg["window"], dtype=np.float64))
        return out_topic, {"device_id": device, **result}
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as e:
        log_event(log, "bad_message", level=30, topic=topic, error=str(e))
        return out_topic, {"device_id": device, "error": str(e)}


def main() -> None:  # pragma: no cover - requires a broker
    import paho.mqtt.client as mqtt

    setup_logging()
    art = ModelArtifact.load(os.environ.get("FEDGE_ARTIFACT", "artifacts/node0"))
    prefix = os.environ.get("MQTT_PREFIX", "fedge")
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    if os.environ.get("MQTT_USERNAME"):
        client.username_pw_set(os.environ["MQTT_USERNAME"], os.environ.get("MQTT_PASSWORD"))
    if os.environ.get("MQTT_TLS_CA"):
        client.tls_set(ca_certs=os.environ["MQTT_TLS_CA"])

    def on_connect(c, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log_event(log, "connect_failed", level=40, reason=str(reason_code))
            return
        c.subscribe(f"{prefix}/+/window", qos=1)
        log_event(log, "connected", subscribed=f"{prefix}/+/window")

    def on_message(c, userdata, msg):
        topic, resp = handle_message(art, msg.topic, msg.payload, prefix)
        c.publish(topic, json.dumps(resp), qos=1)

    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(os.environ.get("MQTT_HOST", "localhost"), int(os.environ.get("MQTT_PORT", "1883")), 60)
    client.loop_forever()


if __name__ == "__main__":  # pragma: no cover
    main()
