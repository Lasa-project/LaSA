#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON=${PYTHON:-python}
NPROC=${NPROC:-3}
MASTER_PORT=${MASTER_PORT:-29505}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2}
export CUDA_VISIBLE_DEVICES
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

PRETRAIN_JSON=${PRETRAIN_JSON:-data/pretrain/pretrain_data.jsonl}
PRETRAIN_VIDEO=${PRETRAIN_VIDEO:-data/pretrain/videos}
PRETRAIN_EXTRA=${PRETRAIN_EXTRA:-}
QWEN_MODEL_PATH=${QWEN_MODEL_PATH:-qwen3emb/checkpoint}
VICLIP_PT=${VICLIP_PT:-viclip/ViClip-InternVid-10M-FLT.pth}
MSRVTT_ROOT=${MSRVTT_ROOT:-data/MSRVTT}
OUTPUT_DIR=${OUTPUT_DIR:-ckpts/pretrain}

$PYTHON -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
  train_pretrain.py --do_train --task_id pretrain \
  --pretrain_json "$PRETRAIN_JSON" \
  --pretrain_video "$PRETRAIN_VIDEO" \
  --pretrain_extra "$PRETRAIN_EXTRA" \
  --MSRVTT_csv "$MSRVTT_ROOT/MSRVTT_JSFUSION_test.csv" \
  --MSRVTT_features_path "$MSRVTT_ROOT/MSRVTT_Videos" \
  --qwen_model_path "$QWEN_MODEL_PATH" \
  --viclip_pt "$VICLIP_PT" \
  --output_dir "$OUTPUT_DIR" \
  --epochs 5 --batch_size 180 --n_display 50 \
  --lr 4e-4 --coef_lr 0.02 \
  --max_frames 8 --model_frames 8 --batch_size_val 36 \
  --num_thread_reader 8 --feature_framerate 2 --slice_framepos 2 \
  --warmup_proportion 0.1 --del_model 0
