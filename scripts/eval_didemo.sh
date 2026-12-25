#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
DIDEMO_ROOT=${DIDEMO_ROOT:-data/DiDeMo}
CKPT=${CKPT:-weights/LaSA.pth}
OUTPUT_DIR=${OUTPUT_DIR:-ckpts/pretrain}

$PYTHON eval_retrieval.py \
  --datatype didemo --eval_mode long --query_instruction on \
  --didemo_data_path "$DIDEMO_ROOT/multilang_qwenplus/DiDeMo_test.json" \
  --didemo_features_path "$DIDEMO_ROOT/video/test_c" \
  --didemo_des_path "$DIDEMO_ROOT/qw25_dedemo_test_descriptions.jsonl" \
  --output_dir "$OUTPUT_DIR" --resume_model "$CKPT" \
  --qwen_model_path "${QWEN_MODEL_PATH:-qwen3emb/checkpoint}" \
  --viclip_pt "${VICLIP_PT:-viclip/ViClip-InternVid-10M-FLT.pth}" \
  --max_frames 12 --model_frames 12 --batch_size_val 48 --batch_size 64 \
  --num_thread_reader 8 --feature_framerate 2 --slice_framepos 2 --eval_frame_order 0
