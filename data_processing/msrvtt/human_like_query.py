import argparse
import concurrent.futures
import csv
import json
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from data_generation.human_like_query import HUMAN_LIKE_QUERY_PROMPT
from data_processing.common import extract_json_from_text, extract_field_from_text, get_client, get_completion_content, text_completion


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
        caption = record["sentence"]
        prompt = HUMAN_LIKE_QUERY_PROMPT.format(caption)
        response = text_completion(client, model, prompt, temperature=temperature, top_p=top_p)
        content = get_completion_content(response)
        parsed = extract_json_from_text(content)
        if isinstance(parsed, dict) and "human_query" in parsed:
            human_query = parsed["human_query"]
        else:
            human_query = fallback_human_query(content, caption)
        return {
            "key": record["key"],
            "vid_key": record.get("vid_key", ""),
            "video_id": record.get("video_id", ""),
            "sentence": human_query,
        }
    except Exception as e:
        print(f"Failed {record.get('key')}: {e}")
        return None


def load_progress(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return set(json.load(f))
        except Exception:
            return set()
    return set()


def save_progress(path, keys):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(keys), f, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description="Generate human-like MSRVTT test queries")
    parser.add_argument("--input_csv", type=str, required=True)
    parser.add_argument("--output_csv", type=str, required=True)
    parser.add_argument("--progress_file", type=str, default=None)
    parser.add_argument("--model", type=str, default="deepseek-v3")
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--max_workers", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    args = parser.parse_args()

    progress_file = args.progress_file or args.output_csv + ".progress.json"
    df_rows = []
    with open(args.input_csv, "r", encoding="utf-8") as f:
        df_rows = list(csv.DictReader(f))
    processed = load_progress(progress_file)
    if os.path.exists(args.output_csv):
        with open(args.output_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("key"):
                    processed.add(row["key"])
    records = [r for r in df_rows if r["key"] not in processed]
    print(f"Total: {len(df_rows)}, to process: {len(records)}")
    if not records:
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    client = get_client(base_url=args.base_url)
    failed = []
    with open(args.output_csv, "a", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=["key", "vid_key", "video_id", "sentence"])
        if fout.tell() == 0:
            writer.writeheader()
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
                ): record["key"]
                for record in records
            }
            for future in concurrent.futures.as_completed(futures):
                key = futures[future]
                try:
                    result = future.result()
                    if result:
                        writer.writerow(result)
                        fout.flush()
                        processed.add(key)
                        processed_count += 1
                        if processed_count % 10 == 0:
                            save_progress(progress_file, processed)
                    else:
                        failed.append(key)
                except Exception as e:
                    failed.append(key)
                    print(f"Write failed {key}: {e}")
    save_progress(progress_file, processed)
    print(f"Done. Success: {len(processed)}, failed: {len(failed)}")


if __name__ == "__main__":
    main()
