# Dataset Generation Prompts

This directory contains the prompts used to build the annotations for pretraining and evaluation.

| File | Purpose |
| --- | --- |
| `caption_to_query.py` | Generate 5 diverse retrieval queries from a video caption (three prompt variants). |
| `video_description.py` | Generate concise and detailed video descriptions for retrieval, plus the activity caption prompt. |
| `long_video_description.py` | Generate structured multi-segment long video descriptions. |
| `human_like_query.py` | Rewrite factual captions into casual human-like search queries. |
| `multilingual_translation.py` | Translate English queries into Chinese, Japanese, Spanish, Portuguese, and Korean with JSON output. |

Each file exports prompt templates as string constants. Placeholders use Python `str.format` syntax.
