import argparse
import concurrent.futures
import json
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from data_generation.human_like_query import HUMAN_LIKE_QUERY_PROMPT
from data_processing.common import extract_json_from_text, get_client, get_completion_content, text_completion


def fallback_human_query(response_content, original_caption):
    if not response_content:
        return original_caption
    patterns = [
        r'"human_query"\s*:\s*"([^"]+)"',
        r"'human_query'\s*:\s*'([^']+)'",
        r'human_query\s*:\s*"([^"]+)"',
    ]
    for pattern in patterns:
        match = re.search(pattern, response_content)
        if match:
            return match.group(1).strip()
    for line in response_content.strip().splitlines():
        if re.search(r"[A-Za-z]", line):
            return line.strip().strip('"')
    return original_caption


def process_record(client, model, record, temperature, top_p):
    try:
        caption = record["caption"]
        prompt = HUMAN_LIKE_QUERY_PROMPT.format(caption)
        response = text_completion(client, model, prompt, temperature=temperature, top_p=top_p)
        content = get_completion_content(response)
        parsed = extract_json_from_text(content)
        if isinstance(parsed, dict) and "human_query" in parsed:
            human_query = parsed["human_query"]
        else:
            human_query = fallback_human_query(content, caption)
        return {
            "video": record["video"],
            "caption": human_query,
            "source": record.get("source", "DiDeMo"),
        }
    except Exception as e:
        print(f"Failed {record.get('video')}: {e}")
        return None


def load_progress(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return set(json.load(f))
        except Exception:
            return set()
    return set()


def save_output(path, output_data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Generate human-like DiDeMo test queries")
    parser.add_argument("--input_json", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--progress_file", type=str, default=None)
    parser.add_argument("--model", type=str, default="deepseek-v3")
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--max_workers", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    args = parser.parse_args()

    progress_file = args.progress_file or args.output_json + ".progress.json"
    with open(args.input_json, "r", encoding="utf-8") as f:
        input_data = json.load(f)
    processed = load_progress(progress_file)
    output_data = []
    if os.path.exists(args.output_json):
        try:
            with open(args.output_json, "r", encoding="utf-8") as f:
                output_data = json.load(f)
            for item in output_data:
                processed.add(item.get("video"))
        except Exception:
            output_data = []
    records = [r for r in input_data if r["video"] not in processed]
    print(f"Total: {len(input_data)}, to process: {len(records)}")
    if not records:
        return
    client = get_client(base_url=args.base_url)
    failed = []
    processed_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(
                process_record,
                client,
                args.model,
                record,
                args.temperature,
                args.top_p,
            ): record["video"]
            for record in records
        }
        for future in concurrent.futures.as_completed(futures):
            video_key = futures[future]
            result = future.result()
            if result:
                output_data.append(result)
                processed.add(video_key)
                processed_count += 1
                if processed_count % 10 == 0:
                    save_output(args.output_json, output_data)
                    with open(progress_file, "w", encoding="utf-8") as pf:
                        json.dump(list(processed), pf, ensure_ascii=False)
            else:
                failed.append(video_key)
    save_output(args.output_json, output_data)
    with open(progress_file, "w", encoding="utf-8") as pf:
        json.dump(list(processed), pf, ensure_ascii=False)
    print(f"Done. Success: {len(processed)}, failed: {len(failed)}")


if __name__ == "__main__":
    main()
