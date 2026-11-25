#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/ykx/ca-fusion-loss
PY=/home/ykx/micromamba/envs/reconet/bin/python
export MPLCONFIGDIR=/tmp/mpl
cd "$ROOT"
echo "[wait] bb-ufuser-h1-w0p5-loss" >&2
while true; do
  if rg -q "Train finish!" logs/bb-ufuser-h1-w0p5-loss.out 2>/dev/null; then
    CKPT=$(ls -1t model/*-bb-ufuser-h1-w0p5-loss-last.pth 2>/dev/null | head -1 || true)
    if [[ -n "$CKPT" && -f "$CKPT" ]]; then
      echo "[ready] $CKPT" >&2
      break
    fi
  fi
  ep=$(rg -o "Epoch [0-9]+/200 - Train Loss" logs/bb-ufuser-h1-w0p5-loss.out 2>/dev/null | tail -1 || true)
  echo "[heartbeat $(date +%H:%M:%S)] ${ep:-starting}" >&2
  sleep 180
done

NAME=h1-w0p5-loss
$PY fuse_detect_subset.py --checkpoint "$CKPT" --outdir "results/MSRS_detect/$NAME" --gpu 0
cd /home/ykx/yolov5
EVAL=$ROOT/results/eval_msrs_detect
LOGDIR=$ROOT/results/msrs_detect_logs
GT=/data/ykx/MSRS/detection/labels
mkdir -p "$EVAL/$NAME/images" "$EVAL/$NAME/labels" "$LOGDIR"
ln -sfn "$ROOT/results/MSRS_detect/$NAME" "$EVAL/$NAME/images/test"
ln -sfn "$GT" "$EVAL/$NAME/labels/test"
rm -f "$EVAL/$NAME/labels/test.cache"
YAML=$ROOT/results/msrs_${NAME}.yaml
cat > "$YAML" <<YAML
path: $EVAL/$NAME
test: images/test
nc: 3
names: ['person', 'bicycle', 'car']
YAML
$PY val.py --weights yolov5s.pt --data "$YAML" --task test --img 640 --batch-size 16 \
  --project "$LOGDIR" --name "$NAME" --exist-ok --device 0 \
  2>&1 | tee "$LOGDIR/${NAME}.log" | rg 'all +80|Results saved' || true

echo '==== FAIR COMPARE (all loss/200/last) ===='
for name in h1-w0p5-loss h0p5-w1 h0p5-w0p5 ufuser-200-base ufuser-200-pull1; do
  line=$(rg 'all +80' "$LOGDIR/${name}.log" 2>/dev/null | tail -1 || true)
  echo "$name: ${line:-missing}"
done
echo "(old qabf-best h1w0p5 for reference): $(rg 'all +80' $LOGDIR/h1w0p5.log 2>/dev/null | tail -1)"
echo DONE
