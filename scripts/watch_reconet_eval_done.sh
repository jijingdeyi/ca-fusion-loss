#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/ykx/ca-fusion-loss
PY=/home/ykx/micromamba/envs/reconet/bin/python
cd "$ROOT"
while true; do
  ok=1
  for tag in bb-reconet-base bb-reconet-ours bb-reconet-base-loss-last bb-reconet-pull1-last; do
    $PY - <<PY || ok=0
import json
from pathlib import Path
want=["MSRS","LLVIP","RoadScene","FMB","M3FD","OpIVF"]
p=Path("results/$tag/metrics.json")
assert p.exists()
ds=json.load(open(p))["datasets"]
assert all(s in ds for s in want), ( "$tag", list(ds) )
print("$tag OK", list(ds))
PY
  done
  if [[ $ok -eq 1 ]]; then
    $PY scripts/collect_four_points.py
    echo DONE_RECONET_METRICS
    break
  fi
  echo "[heartbeat $(date +%H:%M:%S)] reconet metrics incomplete" >&2
  sleep 120
done
