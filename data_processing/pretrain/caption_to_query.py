import argparse
import concurrent.futures
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from data_generation.caption_to_query import (
    CAPTION_TO_QUERY_PROMPT_V1,
    CAPTION_TO_QUERY_PROMPT_V2,
    CAPTION_TO_QUERY_PROMPT_V3,
)
from data_processing.common import (
    append_jsonl,
    get_client,
    get_completion_content,
    read_jsonl,
    record_key,
    text_completion,
)

PROMPTS = {
    "v1": CAPTION_TO_QUERY_PROMPT_V1,
    "v2": CAPTION_TO_QUERY_PROMPT_V2,
    "v3": CAPTION_TO_QUERY_PROMPT_V3,
}


def get_caption(record):
    if "conversations" in record and isinstance(record["conversations"], list) and len(record["conversations"]) > 1:
        return record["conversations"][1].get("value")
    if record.get("caption") is not None:
        return record["caption"]
    return record.get("sentence")


def process_record(client, model, prompt_template, record, temperature, top_p):
    video_id = record_key(record)
    try:
        caption = get_caption(record)
        if caption is None:
            raise ValueError("missing caption")
        prompt = prompt_template.format(caption=caption)
        response = text_completion(
            client,
            model,
            prompt,
            temperature=temperature,
            top_p=top_p,
        )
        content = get_completion_content(response)
        entry = dict(record)
        entry.pop("conversations", None)
        entry["caption"] = caption
        entry["response"] = content
        return entry
    except Exception as e:
        print(f"Failed {video_id}: {e}")
        entry = dict(record)
        entry["caption"] = None
        entry["response"] = None
        return entry


def main():
    parser = argparse.ArgumentParser(description="Generate retrieval queries from video captions")
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="v3", choices=list(PROMPTS.keys()))
    parser.add_argument("--model", type=str, default="deepseek-v3")
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--max_workers", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.9)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)
    processed = set()
    for row in read_jsonl(args.output_jsonl):
        key = record_key(row)
        if key is not None:
            processed.add(key)

    records = []
    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            key = record_key(record)
            if key is not None and key in processed:
                continue
            records.append(record)
    print(f"Records to process: {len(records)}")

    client = get_client(base_url=args.base_url)
    prompt_template = PROMPTS[args.prompt]
    success = 0
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = [
            executor.submit(
                process_record,
                client,
                args.model,
                prompt_template,
                record,
                args.temperature,
                args.top_p,
            )
            for record in records
        ]
        for future in concurrent.futures.as_completed(futures):
            entry = future.result()
            if entry.get("response") is not None:
                append_jsonl(args.output_jsonl, entry)
                success += 1
            else:
                failed += 1
    print(f"Done. Success: {success}, failed: {failed}")


if __name__ == "__main__":
    main()
