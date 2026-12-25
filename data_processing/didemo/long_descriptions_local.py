import argparse
import gc
import json
import logging
import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from data_generation.long_video_description import LONG_VIDEO_DESCRIPTION_PROMPT
from data_processing.common import read_jsonl


def process_video_with_fps(video_path, fps, model, processor, device, prompt, max_new_tokens):
    import torch
    import transformers
    from qwen_vl_utils import process_vision_info

    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": video_path, "fps": fps},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        if len(video_inputs) == 0:
            logging.info(f"Failed to process video inputs for {video_path} with fps={fps}")
            return None
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            fps=fps,
            padding=True,
            return_tensors="pt",
        ).to(device)
        seed = random.randint(0, 100000)
        transformers.set_seed(seed)
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6,
            top_p=0.9,
            top_k=50,
        )
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        caption = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].replace("\n", "").replace("*", "")
        torch.cuda.empty_cache()
        gc.collect()
        return caption
    except torch.cuda.OutOfMemoryError:
        logging.info(f"OOM on {video_path} fps={fps}")
        torch.cuda.empty_cache()
        gc.collect()
        return None
    except Exception as e:
        logging.info(f"Error processing {video_path} fps={fps}: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Generate long video descriptions with a local Qwen2.5-VL model")
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--fallback_fps", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--extensions", nargs="+", default=["mp4"])
    parser.add_argument("--log_file", type=str, default=None)
    args = parser.parse_args()

    logging.basicConfig(
        filename=args.log_file,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        filemode="a",
    )
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype="auto", device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(args.model_path)
    extensions = tuple("." + ext.lstrip(".").lower() for ext in args.extensions)
    videos = sorted(f for f in os.listdir(args.video_dir) if f.lower().endswith(extensions))
    processed_names = {row.get("name") for row in read_jsonl(args.output_jsonl) if row.get("name")}
    videos_to_process = [v for v in videos if v not in processed_names]
    print(f"Total videos: {len(videos)}, to process: {len(videos_to_process)}")
    with open(args.output_jsonl, "a", encoding="utf-8") as fout:
        for video_file in videos_to_process:
            video_path = os.path.join(args.video_dir, video_file)
            caption = process_video_with_fps(
                video_path,
                args.fps,
                model,
                processor,
                args.device,
                LONG_VIDEO_DESCRIPTION_PROMPT,
                args.max_new_tokens,
            )
            if caption is None:
                caption = process_video_with_fps(
                    video_path,
                    args.fallback_fps,
                    model,
                    processor,
                    args.device,
                    LONG_VIDEO_DESCRIPTION_PROMPT,
                    args.max_new_tokens,
                )
            if caption is None:
                logging.info(f"Skipping {video_file}: failed all fps")
                continue
            entry = {"name": video_file, "caption": caption}
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fout.flush()
            logging.info(f"Processed {video_file}")
    print("Done")


if __name__ == "__main__":
    main()
