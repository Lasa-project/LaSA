#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
MSVD_ROOT=${MSVD_ROOT:-data/MSVD}
CKPT=${CKPT:-weights/LaSA.pth}
OUTPUT_DIR=${OUTPUT_DIR:-ckpts/pretrain}

$PYTHON eval_retrieval.py \
  --datatype msvd --eval_mode query --query_instruction on \
  --MSVD_data_path "$MSVD_ROOT/multilang/MSVD_test.json" \
  --MSVD_features_path "$MSVD_ROOT/MSVD/YouTubeClips" \
  --MSVD_des_path "$MSVD_ROOT/qw25_MSVD_descriptions.jsonl" \
  --output_dir "$OUTPUT_DIR" --resume_model "$CKPT" \
  --qwen_model_path "${QWEN_MODEL_PATH:-qwen3emb/checkpoint}" \
  --viclip_pt "${VICLIP_PT:-viclip/ViClip-InternVid-10M-FLT.pth}" \
  --max_frames 12 --model_frames 12 --batch_size_val 48 --batch_size 64 \
  --num_thread_reader 8 --feature_framerate 2 --slice_framepos 2 --eval_frame_order 0
