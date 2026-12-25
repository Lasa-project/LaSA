#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
MSRVTT_ROOT=${MSRVTT_ROOT:-data/MSRVTT}
CKPT=${CKPT:-weights/LaSA.pth}
OUTPUT_DIR=${OUTPUT_DIR:-ckpts/pretrain}
TEST_CSV=${TEST_CSV:-$MSRVTT_ROOT/mydata/MSRVTT_JSFUSION_test_humanquery_1.csv}

$PYTHON eval_retrieval.py \
  --datatype msrvtt --eval_mode query --query_instruction on \
  --MSRVTT_csv "$TEST_CSV" \
  --MSRVTT_features_path "$MSRVTT_ROOT/MSRVTT_Videos" \
  --MSRVTT_des_path "$MSRVTT_ROOT/mydata/video_descriptions.txt" \
  --output_dir "$OUTPUT_DIR" --resume_model "$CKPT" \
  --qwen_model_path "${QWEN_MODEL_PATH:-qwen3emb/checkpoint}" \
  --viclip_pt "${VICLIP_PT:-viclip/ViClip-InternVid-10M-FLT.pth}" \
  --max_frames 12 --model_frames 12 --batch_size_val 18 --batch_size 64 \
  --num_thread_reader 8 --feature_framerate 2 --slice_framepos 2 --eval_frame_order 0
