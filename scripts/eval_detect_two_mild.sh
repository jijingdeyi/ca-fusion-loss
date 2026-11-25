#!/usr/bin/env bash
# After (0.5,1) and (0.5,0.5) loss-protocol trains finish: fuse detect subset + YOLOv5 val.
set -euo pipefail
ROOT=/home/ykx/ca-fusion-loss
PY=/home/ykx/micromamba/envs/reconet/bin/python
export MPLCONFIGDIR=/tmp/mpl
cd "$ROOT"

wait_ckpt () {
  local pattern="$1"
  local tag="$2"
  echo "[wait] $tag -> $pattern"
  while true; do
    # last.pth appears at end of training
    local f
    f=$(ls -1t model/${pattern}-last.pth 2>/dev/null | head -1 || true)
    if [[ -n "${f}" ]]; then
      # ensure training log finished
      if rg -q "Train done|saved last|Training finished|Epoch 200/200 - Train Loss" logs/${tag}.out 2>/dev/null \
         || rg -q "Epoch 200/200" logs/${tag}.out 2>/dev/null; then
        # small settle
        sleep 30
        echo "[ready] $f"
        echo "$f"
        return 0
      fi
    fi
    sleep 120
  done
}

run_one () {
  local tag="$1"
  local ckpt="$2"
  local name="$3"
  local gpu="$4"
  echo "==== fuse+val $name ckpt=$ckpt ===="
  $PY fuse_detect_subset.py --checkpoint "$ckpt" --outdir "results/MSRS_detect/$name" --gpu "$gpu"
  cd /home/ykx/yolov5
  EVAL=$ROOT/results/eval_msrs_detect
  LOGDIR=$ROOT/results/msrs_detect_logs
  GT=/data/ykx/MSRS/detection/labels
  mkdir -p "$EVAL/$name/images" "$EVAL/$name/labels" "$LOGDIR"
  ln -sfn "$ROOT/results/MSRS_detect/$name" "$EVAL/$name/images/test"
  ln -sfn "$GT" "$EVAL/$name/labels/test"
  rm -f "$EVAL/$name/labels/test.cache"
  YAML=$ROOT/results/msrs_${name}.yaml
  cat > "$YAML" <<EOF
path: $EVAL/$name
test: images/test
nc: 3
names: ['person', 'bicycle', 'car']
EOF
  $PY val.py --weights yolov5s.pt --data "$YAML" --task test --img 640 --batch-size 16 \
    --project "$LOGDIR" --name "$name" --exist-ok --device "$gpu" \
    2>&1 | tee "$LOGDIR/${name}.log" | rg 'all +80|Results saved'
  cd "$ROOT"
}

CKPT_W1=$(wait_ckpt '*-bb-ufuser-h0p5-w1-loss' bb-ufuser-h0p5-w1-loss)
CKPT_W05=$(wait_ckpt '*-bb-ufuser-h0p5-w0p5-loss' bb-ufuser-h0p5-w0p5-loss)

run_one bb-ufuser-h0p5-w1-loss "$CKPT_W1" h0p5-w1 0
run_one bb-ufuser-h0p5-w0p5-loss "$CKPT_W05" h0p5-w0p5 1

echo '==== summary vs references ===='
rg 'all +80' \
  "$ROOT/results/msrs_detect_logs/h0p5-w1.log" \
  "$ROOT/results/msrs_detect_logs/h0p5-w0p5.log" \
  "$ROOT/results/msrs_detect_logs/ufuser-200-base.log" \
  "$ROOT/results/msrs_detect_logs/ufuser-200-pull1.log" \
  "$ROOT/results/msrs_detect_logs/h1w0p5.log" \
  2>/dev/null || true
echo DONE
