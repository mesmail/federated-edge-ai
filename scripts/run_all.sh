#!/usr/bin/env bash
# Reproduce every committed result. Runs sequentially; ~1.5 h on a 2-core CPU. Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
for cfg in e1_main e2_het_00 e2_het_05 e2_iid e2_iid_clientscaling e3_clients_5 e3_clients_20 e3_clients_40 e5_personalisation; do
  echo "== $cfg"
  python -m fedge.experiments --config "configs/$cfg.yaml" --log-level WARNING
done
python -m fedge.artifact --config configs/e1_main.yaml --seed 0 --client 0 --out artifacts/node0
python -m fedge.tinyml.export --artifact artifacts/node0 --out firmware/esp32/main --report results/tinyml/export_report.json
python scripts/make_report.py
