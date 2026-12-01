#!/usr/bin/env bash
# Train FoAR on the wipe task with the paper's hyper-parameters.
set -euo pipefail

TASK=${TASK:-wipe}

if [ ! -d "data/cache/${TASK}" ]; then
  foar-preprocess --raw-path "data/${TASK}" --cache-path "data/cache/${TASK}" --voxel-size 0.005
fi

foar-train \
  --data.cache-path "data/cache/${TASK}" \
  --data.num-obs-force 200 \
  --data.num-action 20 \
  --data.num-action-force 300 \
  --data.demo-force-threshold 8 \
  --data.demo-torque-threshold 8 \
  --data.voxel-size 0.005 \
  --model.hidden-dim 512 \
  --model.obs-feature-dim 512 \
  --model.nheads 8 \
  --model.num-encoder-layers 4 \
  --model.num-decoder-layers 1 \
  --model.dim-feedforward 2048 \
  --model.dropout 0.1 \
  --ckpt-dir "logs/${TASK}" \
  --batch-size 64 \
  --num-epochs 1000 \
  --save-epochs 100 \
  --num-workers 12 \
  --seed 233 \
  "$@"
