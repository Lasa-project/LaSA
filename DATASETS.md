# Dataset and Weight Manifest

Datasets and model weights are not included in this repository. Download the original data from the official sources and run the scripts under `data_processing/` to build the annotations and preprocess the videos. Self-constructed annotations are released at [LaSA-project/LaSA-annotations](https://huggingface.co/datasets/LaSA-project/LaSA-annotations), and the main checkpoint at [LaSA-project/LaSA](https://huggingface.co/LaSA-project/LaSA). The layout expected by the training and evaluation scripts is listed below.

## Model Weights

| Path | Source |
| --- | --- |
| `qwen3emb/checkpoint/` | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) |
| `viclip/ViClip-InternVid-10M-FLT.pth` | [OpenGVLab/ViCLIP](https://huggingface.co/OpenGVLab/ViCLIP) |
| `weights/LaSA.pth` | Released LaSA checkpoint ([LaSA-project/LaSA](https://huggingface.co/LaSA-project/LaSA)) |
| `ckpts/pretrain/LaSA_epoch*.pth`, `ckpts/msrvtt/LaSA_epoch*.pth` | Training outputs (written by the training scripts) |

## Pretraining Data

Videos total ~58 GB, placed under `data/pretrain/`:

- `pretrain_data.jsonl` + `videos/`
- `30_60_s_youtube_correct.jsonl` + `llava178k/30_60_s_youtube_c/split/`
- `activitynet_query_correct.jsonl` + `activitynet/output_videos/`
- `continuetrain.jsonl` + `activitynet/split_videos/`

The last three jsonl files are passed via `PRETRAIN_EXTRA` (see README). `continuetrain.jsonl` stores absolute video paths; rewrite the prefix to your video root.

## Evaluation Data

Videos total ~19 GB, placed under `data/`:

| Dataset | Directory | Files |
| --- | --- | --- |
| MSRVTT | `MSRVTT/` | `MSRVTT_Videos/`, `MSRVTT_JSFUSION_test.csv`, `MSRVTT_train.9k.csv`, `MSRVTT_data.json`, `mydata/video_descriptions.txt`, `mydata/MSRVTT_JSFUSION_test_humanquery_1.csv` |
| MSVD | `MSVD/` | `MSVD/YouTubeClips/`, `multilang/MSVD_test.json`, `qw25_MSVD_descriptions.jsonl` |
| DiDeMo | `DiDeMo/` | `video/test_c/`, `multilang_qwenplus/DiDeMo_test.json`, `qw25_dedemo_test_descriptions.jsonl` |
| CoVR | `CoVR/` | `dense-webvid8m-covr_test.csv`, `videos/` |
| CoVR-R | `CoVR-R/` | `metadata.jsonl`, `videos/` |

Optional multilingual MSRVTT / MSVD / DiDeMo annotations share the same schema. For CoVR-R, rewrite the `video` paths in `metadata.jsonl` to `data/CoVR-R/videos/`.

Source videos belong to their respective benchmarks and must be obtained from the official sources; do not redistribute them. Download links, licenses, and preprocessing steps are in [data_processing/README.md](data_processing/README.md).
