# Data Processing

Datasets are not distributed in this repository. Download the original data from the official sources below and run these scripts locally to build annotations and preprocessed videos. Respect each source dataset's license and terms of use.

## Requirements

- Python packages: `openai`, `pandas`, `transformers`, `torch`, `qwen-vl-utils`, `psutil`, `opencv-python`
- Command-line tools: `ffmpeg`, `ffprobe`
- API scripts read credentials from environment variables:

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
```

For a local OpenAI-compatible server, use `OPENAI_BASE_URL=http://HOST:PORT/v1` and `OPENAI_API_KEY=EMPTY`. Prompts are in `../data_generation/`. Scripts are invoked as `python -m data_processing.<group>.<script>`; see `--help` for arguments. `--model` examples: `deepseek-v3`, `qwen-vl-max-latest`, `qwen-plus`.

## Pretraining

Sources: [LLaVA-Video-178K](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K) (see [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT)) and [ActivityNet](https://huggingface.co/datasets/YimuWang/ActivityNet) (`v1-2_train.tar.gz.*`). Expected output layout: `data/pretrain/{pretrain_data.jsonl, 30_60_s_youtube_correct.jsonl, activitynet_query_correct.jsonl, continuetrain.jsonl, videos/}`.

- **Caption to queries**: `pretrain.json_to_jsonl` → `pretrain.caption_to_query` → `pretrain.parse_queries`. Merge the two `0_30_s_*` outputs into `pretrain_data.jsonl` with `pretrain.merge_jsonl --dedupe_field id`.
- **Video captioning**: `pretrain.video_description_api` (`--prompt concise|detailed|scene|long`) generates `name` / `caption` / `descriptions` records, which can be passed to `pretrain.caption_to_query` to build `30_60_s_youtube_correct.jsonl` and `activitynet_query_correct.jsonl`.
- **Video preprocessing**: `pretrain.split_video_30s --max_duration 30` splits long videos into up to 30-second clips; `pretrain.compress_video --fps 3 --size 224` resizes and re-encodes them (`--keep_aspect` preserves aspect ratio).
- **ActivityNet segments**: `pretrain.filter_activitynet_segments` keeps segments of at most 40 s (extends shorter than 6 s where possible); `pretrain.cut_segments` cuts the clips and writes `continuetrain.jsonl`. Description-based ActivityNet queries use `pretrain.split_video_30s` → `pretrain.video_description_api` → `pretrain.caption_to_query` → `pretrain.parse_queries`.
- **Utilities**: `pretrain.count_data`, `pretrain.check_duplicate_ids`, `pretrain.check_black_edges`.

## MSRVTT

Source: [MSR-VTT](https://www.microsoft.com/en-us/research/publication/msr-vtt-a-large-video-description-dataset-for-bridging-video-and-language/) (research use only; Microsoft Research License Terms). Place `MSRVTT_Videos/`, `MSRVTT_JSFUSION_test.csv`, `MSRVTT_train.9k.csv`, `MSRVTT_data.json` under `data/MSRVTT/`.

- **Long descriptions**: `pretrain.video_description_api --prompt long` → `msrvtt.descriptions_jsonl_to_txt` produces `mydata/video_descriptions.txt`; `msrvtt.description_txt_to_json` and `msrvtt.build_test_descriptions_jsonl` provide other formats.
- **Human-like queries**: `msrvtt.human_like_query` produces `mydata/MSRVTT_JSFUSION_test_humanquery_1.csv`.
- **Multilingual queries**: `msrvtt.translate_queries` (`--mode es_pt_ja_ko|five_lang|zh|ja`); `msrvtt.parse_translation_jsonl` parses existing raw translations; `msrvtt.csv_to_json` converts CSV to JSON.

## MSVD

Source: [MSVD](https://www.cs.utexas.edu/users/ml/clamp/videoDescription/) (research use only).

- `msvd.translate_captions` → `msvd.build_multilang_json` produces the multilingual test JSONs.
- Long descriptions: `pretrain.video_description_api --prompt long` (`name` / `caption` fields for `qw25_MSVD_descriptions.jsonl`).

## DiDeMo

Source: [Localizing Moments in Video with Natural Language](https://github.com/LisaAnne/LocalizingMoments) (annotations BSD-2-Clause; clips from Flickr YFCC100M under per-video Creative Commons licenses).

- `pretrain.compress_video` compresses `video/test` to `video/test_c` (3 fps, 224x224).
- `didemo.translate_captions` → `didemo.build_multilang_json` produces `multilang_qwenplus/DiDeMo_test.json`.
- `didemo.human_like_query` produces the human-like queries.
- `didemo.long_descriptions_local --model_path /path/to/Qwen2.5-VL` generates `qw25_dedemo_test_descriptions.jsonl`.
- Helpers: `didemo.strip_video_dir`, `didemo.jsonl_to_test_json`.

## CoVR and CoVR-R

Sources: [CoVR](https://github.com/lucas-ventura/CoVR) and [Dense-WebVid-CoVR](https://huggingface.co/datasets/omkarthawakar/Dense-WebVid-CoVR) (videos from WebVid, subject to WebVid/Shutterstock terms); [CoVR-R](https://huggingface.co/datasets/omkarthawakar/CoVR-R) (`merged_webvid_ss2.json` and `videos/`; the `ss2` subset comes from Something-Something V2 under its own research-use license).

- `covr.check_video_paths` checks the CoVR CSV against the video root.
- `covr.build_covr_r_metadata` builds CoVR-R `metadata.jsonl` from `merged_webvid_ss2.json`.

## Notes

- These scripts do not download datasets; obtain each dataset from its official source first.
- Keep original metadata and annotations under their own licenses; do not redistribute source videos or derived copies without permission.
- Parsing and assembly scripts are deterministic; LLM generation scripts are temperature-sampled, so re-running may produce different text. Inspect error JSONL outputs and retry or repair failed rows.
