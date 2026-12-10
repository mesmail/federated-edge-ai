#!/usr/bin/env bash
# Reproduce every committed result. Runs sequentially; ~1 h on a 2-core CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
for cfg in e1_main e2_het_00 e2_het_05 e2_iid e3_clients_5 e3_clients_20 e3_clients_40; do
  echo "== $cfg"
  python -m fedge.experiments --config "configs/$cfg.yaml" --log-level WARNING
done
python scripts/make_report.py
