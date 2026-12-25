# LaSA: LLM-Anchored Semantic Alignment for Versatile Video-Text Retrieval

LaSA couples a Qwen3-Embedding text tower with a ViCLIP ViT-L/14 video tower for video-text retrieval. It is trained with contrastive query-video and caption-video objectives plus a KL consistency objective distilled from a frozen ViCLIP teacher.

## Repository Layout

```
train_pretrain.py   # pretraining on the constructed pretrain corpus
train_msrvtt.py     # MSRVTT fine-tuning
eval_retrieval.py   # MSRVTT / MSVD / DiDeMo evaluation
eval_covr.py        # CoVR / CoVR-R evaluation
scripts/            # training and evaluation shell scripts
mymodel/            # LaSA model (lasa.py)
pretrain/           # datasets, dataloader, losses
dataloaders/        # raw video loading
modules/            # optimizer
viclip/             # vision backbone, ViCLIP teacher and tokenizer
qwenemb/            # Qwen3-Embedding wrapper
data_generation/    # annotation construction prompts
data_processing/    # annotation generation and video preprocessing scripts
DATASETS.md         # dataset and weight manifest
requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Download the base models (paths overridable via `--qwen_model_path` / `--viclip_pt`):

- `qwen3emb/checkpoint` — [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- `viclip/ViClip-InternVid-10M-FLT.pth` — [ViCLIP](https://huggingface.co/OpenGVLab/ViCLIP)

Dataset layout is in [DATASETS.md](DATASETS.md); datasets and weights are not included in this repository. The released checkpoint (`weights/LaSA.pth`) and self-constructed annotations are available on HuggingFace: [LaSA-project/LaSA](https://huggingface.co/LaSA-project/LaSA) and [LaSA-project/LaSA-annotations](https://huggingface.co/datasets/LaSA-project/LaSA-annotations).

## Training

```bash
bash scripts/train_pretrain.sh                                # pretraining
RESUME_MODEL=weights/LaSA.pth bash scripts/train_msrvtt.sh    # MSRVTT fine-tuning
```

The scripts launch one process per GPU (default 3 GPUs) with `DistributedDataParallel`. Environment variables: `PRETRAIN_JSON`, `PRETRAIN_VIDEO`, `PRETRAIN_EXTRA`, `MSRVTT_ROOT`, `QWEN_MODEL_PATH`, `VICLIP_PT`, `OUTPUT_DIR`, `NPROC`, `CUDA_VISIBLE_DEVICES`. `PRETRAIN_EXTRA` takes comma-separated `jsonl::video_root` entries:

```bash
PRETRAIN_EXTRA="data/pretrain/30_60_s_youtube_correct.jsonl::data/pretrain/llava178k/30_60_s_youtube_c/split,data/pretrain/activitynet_query_correct.jsonl::data/pretrain/activitynet/output_videos,data/pretrain/continuetrain.jsonl::data/pretrain/activitynet/split_videos" \
bash scripts/train_pretrain.sh
```

## Evaluation

Evaluation uses 12 frames per video (`max_frames=12`, `model_frames=12`, `feature_framerate=2`, `slice_framepos=2`).

```bash
CKPT=weights/LaSA.pth bash scripts/eval_msrvtt.sh
CKPT=weights/LaSA.pth bash scripts/eval_msrvtt_human.sh
CKPT=weights/LaSA.pth bash scripts/eval_msrvtt_long.sh
CKPT=weights/LaSA.pth bash scripts/eval_msvd.sh
CKPT=weights/LaSA.pth bash scripts/eval_didemo.sh
CKPT=weights/LaSA.pth bash scripts/eval_covr.sh
CKPT=weights/LaSA.pth bash scripts/eval_covr_r.sh
```

`eval_retrieval.py` supports `--eval_mode query` (standard / human-like queries, Qwen query instruction, `--query_instruction on|off`) and `--eval_mode long` (long descriptions, `is_query=False`, `max_length=256`). `eval_covr.py` supports `--task covr` / `--task covr_r` and reports T2V / V2T / DSL T2V / DSL V2T.

## Data Construction

Prompts are in `data_generation/`; annotation generation and video preprocessing scripts are in `data_processing/`. See [data_processing/README.md](data_processing/README.md) for the full pipelines (`ffmpeg` / `ffprobe` required; `OPENAI_API_KEY` / `OPENAI_BASE_URL` only for LLM generation steps).

## License

The code in this repository is released under the Apache License 2.0 (see [LICENSE](LICENSE)). Third-party components retain their original licenses (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Datasets, annotations, and model weights are subject to their own terms of use.

## Notes

- `batch_size` / `batch_size_val` must be divisible by `NPROC`. For a single GPU, set `NPROC=1` or run `python train_pretrain.py` / `python train_msrvtt.py` directly.
- Both training scripts evaluate on MSRVTT after every epoch, so MSRVTT test data (`--MSRVTT_csv`, `--MSRVTT_features_path`) is required.
- The Qwen text tower is frozen by default in both training scripts; pass `--use_lora` to enable LoRA on it instead.
- Missing video files are skipped. Run `python -m data_processing.pretrain.count_data --input_jsonl ... --video_root ...` to count usable records before a full run.

## Acknowledgements

We thank the authors of [ViCLIP / InternVideo](https://github.com/OpenGVLab/InternVideo), [Qwen3-Embedding](https://github.com/QwenLM/Qwen3-Embedding), [CLIP4Clip](https://github.com/ArrowLuo/CLIP4Clip), and [OpenAI CLIP](https://github.com/openai/CLIP) for releasing their code and models, and the creators of MSR-VTT, MSVD, DiDeMo, CoVR / CoVR-R, ActivityNet, and LLaVA-Video-178K for making their data available.
