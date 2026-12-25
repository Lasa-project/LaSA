import argparse
import concurrent.futures
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from data_generation.long_video_description import LONG_VIDEO_DESCRIPTION_PROMPT
from data_generation.video_description import (
    VIDEO_CAPTION_PROMPT,
    VIDEO_DESCRIPTION_PROMPT_CONCISE,
    VIDEO_DESCRIPTION_PROMPT_DETAILED,
)
from data_processing.common import (
    append_jsonl,
    encode_video_base64,
    get_client,
    get_completion_content,
    read_jsonl,
    video_completion,
)

PROMPTS = {
    "concise": VIDEO_DESCRIPTION_PROMPT_CONCISE,
    "detailed": VIDEO_DESCRIPTION_PROMPT_DETAILED,
    "scene": VIDEO_CAPTION_PROMPT,
    "long": LONG_VIDEO_DESCRIPTION_PROMPT,
}


def process_video(client, model, prompt, video_dir, video_file, num_descriptions, temperature, top_p):
    video_path = os.path.join(video_dir, video_file)
    try:
        base64_video = encode_video_base64(video_path)
        descriptions = []
        responses = []
        for _ in range(num_descriptions):
            response = video_completion(
                client,
                model,
                prompt,
                base64_video,
                temperature=temperature,
                top_p=top_p,
            )
            content = get_completion_content(response)
            descriptions.append(content)
            responses.append(response)
        return {
            "name": video_file,
            "caption": descriptions[0] if descriptions else None,
            "descriptions": descriptions,
            "responses": responses,
        }
    except Exception as e:
        print(f"Failed {video_file}: {e}")
        return {
            "name": video_file,
            "caption": None,
            "descriptions": None,
            "responses": None,
        }


def main():
    parser = argparse.ArgumentParser(description="Generate video descriptions with an OpenAI-compatible API")
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="detailed", choices=list(PROMPTS.keys()))
    parser.add_argument("--model", type=str, default="qwen-vl-max-latest")
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--num_descriptions", type=int, default=1)
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=["mp4", "webm", "avi", "mov", "mkv"],
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    processed = set()
    for row in read_jsonl(args.output):
        if row.get("name"):
            processed.add(row["name"])

    extensions = tuple("." + ext.lstrip(".").lower() for ext in args.extensions)
    videos = sorted(
        f
        for f in os.listdir(args.video_dir)
        if os.path.splitext(f)[1].lower() in extensions
    )
    videos = [v for v in videos if v not in processed]
    print(f"Total videos to process: {len(videos)}")

    client = get_client(base_url=args.base_url)
    prompt = PROMPTS[args.prompt]
    failed = []
    processed_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = [
            executor.submit(
                process_video,
                client,
                args.model,
                prompt,
                args.video_dir,
                video_file,
                args.num_descriptions,
                args.temperature,
                args.top_p,
            )
            for video_file in videos
        ]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            if result["caption"] is not None:
                append_jsonl(args.output, result)
                processed_count += 1
            else:
                failed.append(result["name"])
            if processed_count % 50 == 0 and processed_count > 0:
                print(f"Processed {processed_count}/{len(videos)}")
    print(f"Done. Success: {processed_count}, failed: {len(failed)}")
    if failed:
        print("Failed files:")
        for name in failed:
            print(name)


if __name__ == "__main__":
    main()
