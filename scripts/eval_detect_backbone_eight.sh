#!/usr/bin/env bash
# Fuse MSRS detection subset + YOLOv5 val for 8 ReCoNet/MetaFusion recipes.
set -euo pipefail
ROOT=/home/ykx/ca-fusion-loss
PY=/home/ykx/micromamba/envs/reconet/bin/python
export MPLCONFIGDIR=/tmp/mpl
cd "$ROOT"

run_one () {
  local ckpt="$1"
  local name="$2"
  local gpu="$3"
  echo "==== fuse+val $name gpu=$gpu <== $ckpt ===="
  if [[ ! -f "$ckpt" ]]; then
    echo "MISSING ckpt $ckpt" >&2
    return 1
  fi
  $PY fuse_detect_subset.py --checkpoint "$ckpt" --outdir "results/MSRS_detect/$name" --gpu "$gpu"
  EVAL=$ROOT/results/eval_msrs_detect
  LOGDIR=$ROOT/results/msrs_detect_logs
  GT=/data/ykx/MSRS/detection/labels
  mkdir -p "$EVAL/$name/images" "$EVAL/$name/labels" "$LOGDIR"
  ln -sfn "$ROOT/results/MSRS_detect/$name" "$EVAL/$name/images/test"
  ln -sfn "$GT" "$EVAL/$name/labels/test"
  rm -f "$EVAL/$name/labels/test.cache"
  YAML=$ROOT/results/msrs_${name}.yaml
  cat > "$YAML" <<YAML
path: $EVAL/$name
test: images/test
nc: 3
names: ['person', 'bicycle', 'car']
YAML
  # fuse_detect_subset already pins CUDA_VISIBLE_DEVICES; val must use --device 0.
  unset CUDA_VISIBLE_DEVICES
  CUDA_VISIBLE_DEVICES=$gpu $PY /home/ykx/yolov5/val.py \
    --weights /home/ykx/yolov5/yolov5s.pt --data "$YAML" --task test --img 640 --batch-size 16 \
    --project "$LOGDIR" --name "$name" --exist-ok --device 0 \
    2>&1 | tee "$LOGDIR/${name}.log" | rg 'all +80|Results saved' || true
}

# Four recipes × ReCoNet / MetaFusion (same ckpts as make_four_point_qual.py)
declare -a JOBS=(
  "model/20261119-213521-bb-reconet-base-0.693153-best.pth|bb-reconet-base-q|0"
  "model/20261120-030438-bb-reconet-ours-0.689508-best.pth|bb-reconet-ours-q|1"
  "model/20261120-164935-bb-reconet-base-loss-last.pth|bb-reconet-base-u|2"
  "model/20261120-164935-bb-reconet-pull1-last.pth|bb-reconet-ours-u|3"
  "model/20261123-145615-bb-metafusion-img-qabf-base-0.713921-best.pth|bb-metafusion-base-q|4"
  "model/20261123-145615-bb-metafusion-img-qabf-ours-0.714469-best.pth|bb-metafusion-ours-q|5"
  "model/20261121-141143-bb-metafusion-img-base-last.pth|bb-metafusion-base-u|6"
  "model/20261121-141143-bb-metafusion-img-pull1-last.pth|bb-metafusion-ours-u|7"
)

pids=()
for spec in "${JOBS[@]}"; do
  IFS='|' read -r ckpt name gpu <<<"$spec"
  run_one "$ROOT/$ckpt" "$name" "$gpu" &
  pids+=($!)
done

ec=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    ec=1
  fi
done

echo '==== BACKBONE DETECT SUMMARY ===='
for spec in "${JOBS[@]}"; do
  IFS='|' read -r _ name _ <<<"$spec"
  line=$(rg 'all +80' "$ROOT/results/msrs_detect_logs/${name}.log" 2>/dev/null | tail -1 || true)
  echo "$name: ${line:-missing}"
done
exit "$ec"
