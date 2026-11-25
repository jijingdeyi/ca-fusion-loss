#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/ykx/ca-fusion-loss
PY=/home/ykx/micromamba/envs/reconet/bin/python
cd "$ROOT"

wait_train() {
  local log=$1 tag=$2
  echo "[wait] $tag" >&2
  while true; do
    if rg -q "Train finish!" "$log" 2>/dev/null; then
      break
    fi
    if ! pgrep -f "tag ${tag}|--tag ${tag}" >/dev/null 2>&1; then
      # process gone — check log
      if rg -q "Train finish!" "$log" 2>/dev/null; then break; fi
      echo "[warn] process gone without Train finish: $tag" >&2
      rg -n 'Traceback|Error|Train finish' "$log" | tail -5 >&2 || true
      return 1
    fi
    ep=$(rg -o "Epoch [0-9]+/200" "$log" 2>/dev/null | tail -1 || true)
    echo "[heartbeat $(date +%H:%M:%S)] $tag ${ep:-...}" >&2
    sleep 180
  done
  CKPT=$(ls -1t model/*-${tag}-*-best.pth 2>/dev/null | head -1 || true)
  if [[ -z "$CKPT" ]]; then
    CKPT=$(ls -1t model/*-${tag}-last.pth 2>/dev/null | head -1 || true)
  fi
  echo "[ready] $tag -> $CKPT" >&2
  echo "$CKPT"
}

BASE_CKPT=$(wait_train logs/train_mf_qabf_base.out bb-metafusion-img-qabf-base)
OURS_CKPT=$(wait_train logs/train_mf_qabf_ours.out bb-metafusion-img-qabf-ours)

$PY -u eval_all_datasets.py --checkpoint "$BASE_CKPT" --run-name bb-metafusion-img-qabf-base --gpu 4
$PY -u eval_all_datasets.py --checkpoint "$OURS_CKPT" --run-name bb-metafusion-img-qabf-ours --gpu 5

CUDA_VISIBLE_DEVICES=6 $PY -u make_four_point_qual.py --backbone metafusion --gpu 0
$PY scripts/collect_four_points.py
echo DONE_MF_FOUR_POINTS
