#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
COVR_R_ROOT=${COVR_R_ROOT:-data/CoVR-R}
CKPT=${CKPT:-weights/LaSA.pth}
OUTPUT_DIR=${OUTPUT_DIR:-ckpts/pretrain}
JSON_DIR=${JSON_DIR:-eval_results}
RUN_NAME=${RUN_NAME:-covr_r_qwen}

$PYTHON eval_covr.py \
  --task covr_r --resume_model "$CKPT" \
  --covr_r_metadata "$COVR_R_ROOT/metadata.jsonl" \
  --qwen_max_length 256 \
  --qwen_model_path "${QWEN_MODEL_PATH:-qwen3emb/checkpoint}" \
  --viclip_pt "${VICLIP_PT:-viclip/ViClip-InternVid-10M-FLT.pth}" \
  --output_dir "$OUTPUT_DIR" --json_dir "$JSON_DIR" --run_name "$RUN_NAME" \
  --max_frames 12 --model_frames 12 --batch_size_val 18 \
  --num_thread_reader 8 --feature_framerate 2 --slice_framepos 2 --eval_frame_order 0
