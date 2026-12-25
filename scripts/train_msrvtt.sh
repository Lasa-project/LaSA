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

MSRVTT_ROOT=${MSRVTT_ROOT:-data/MSRVTT}
QWEN_MODEL_PATH=${QWEN_MODEL_PATH:-qwen3emb/checkpoint}
VICLIP_PT=${VICLIP_PT:-viclip/ViClip-InternVid-10M-FLT.pth}
OUTPUT_DIR=${OUTPUT_DIR:-ckpts/msrvtt}
RESUME_MODEL=${RESUME_MODEL:-}

EXTRA_ARGS=()
if [[ -n "$RESUME_MODEL" ]]; then
  EXTRA_ARGS+=(--resume_model "$RESUME_MODEL")
fi

$PYTHON -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
  train_msrvtt.py --do_train --task_id msrvtt \
  --MSRVTT_traincsv "$MSRVTT_ROOT/MSRVTT_train.9k.csv" \
  --MSRVTT_trainjson "$MSRVTT_ROOT/MSRVTT_data.json" \
  --MSRVTT_train_des_path "$MSRVTT_ROOT/mydata/video_descriptions.txt" \
  --MSRVTT_csv "$MSRVTT_ROOT/MSRVTT_JSFUSION_test.csv" \
  --MSRVTT_features_path "$MSRVTT_ROOT/MSRVTT_Videos" \
  --qwen_model_path "$QWEN_MODEL_PATH" \
  --viclip_pt "$VICLIP_PT" \
  --output_dir "$OUTPUT_DIR" \
  "${EXTRA_ARGS[@]}" \
  --epochs 5 --batch_size 90 --n_display 50 \
  --lr 2e-5 --coef_lr 1.0 \
  --max_frames 8 --model_frames 8 --batch_size_val 36 \
  --num_thread_reader 8 --feature_framerate 2 --slice_framepos 2 \
  --warmup_proportion 0.1 --del_model 0
