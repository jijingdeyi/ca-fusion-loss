#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/ykx/ca-fusion-loss
PY=/home/ykx/micromamba/envs/reconet/bin/python
CKPT=$1; TAG=$2; GPU=$3; shift 3
DATASETS=("$@")
cd "$ROOT"
# backup existing
MET=results/$TAG/metrics.json
TMP=/tmp/${TAG}_prev_metrics.json
if [[ -f "$MET" ]]; then cp "$MET" "$TMP"; else rm -f "$TMP"; fi
$PY -u eval_all_datasets.py --checkpoint "$CKPT" --run-name "$TAG" --gpu "$GPU" --datasets "${DATASETS[@]}"
$PY - <<PY
import json, os
tag="$TAG"
path=f"results/{tag}/metrics.json"
prev="/tmp/{tag}_prev_metrics.json".format(tag=tag)
new=json.load(open(path))
if os.path.exists(prev):
  old=json.load(open(prev))
  merged=dict(old.get("datasets",{}))
  merged.update(new.get("datasets",{}))
  # keep stable order
  order=["MSRS","LLVIP","RoadScene","FMB","M3FD","OpIVF"]
  ordered={k:merged[k] for k in order if k in merged}
  for k,v in merged.items():
    if k not in ordered: ordered[k]=v
  new["datasets"]=ordered
  new["checkpoint"]=new.get("checkpoint") or old.get("checkpoint")
  json.dump(new, open(path,"w"), indent=2)
  print("merged", tag, list(ordered))
else:
  print("wrote", tag, list(new["datasets"]))
PY
