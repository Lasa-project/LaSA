import argparse
import concurrent.futures
import csv
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from data_generation.multilingual_translation import (
    CHINESE_TRANSLATION_PROMPT,
    JAPANESE_TRANSLATION_PROMPT,
    MULTILINGUAL_TRANSLATION_PROMPT_ES_PT_JA_KO,
    MULTILINGUAL_TRANSLATION_PROMPT_ZH_PT_ES_JA_KO,
)
from data_processing.common import (
    append_jsonl,
    extract_field_from_text,
    extract_json_from_text,
    get_client,
    get_completion_content,
    text_completion,
)

MODES = {
    "zh": (CHINESE_TRANSLATION_PROMPT, {"chinese": "chinese_text"}),
    "es_pt_ja_ko": (
        MULTILINGUAL_TRANSLATION_PROMPT_ES_PT_JA_KO,
        {
            "spanish": "spanish_text",
            "portuguese": "portuguese_text",
            "japanese": "japanese_text",
            "korean": "korean_text",
        },
    ),
    "ja": (JAPANESE_TRANSLATION_PROMPT, {"japanese": "japanese_text"}),
    "five_lang": (
        MULTILINGUAL_TRANSLATION_PROMPT_ZH_PT_ES_JA_KO,
        {
            "chinese": "chinese_text",
            "portuguese": "portuguese_text",
            "spanish": "spanish_text",
            "japanese": "japanese_text",
            "korean": "korean_text",
        },
    ),
}


def process_record(client, model, prompt_template, lang_fields, record, temperature, top_p):
    try:
        english = record["sentence"]
        prompt = prompt_template.format(english_input=english)
        response = text_completion(client, model, prompt, temperature=temperature, top_p=top_p)
        content = get_completion_content(response)
        parsed = extract_json_from_text(content)
        translations = {}
        for lang, field in lang_fields.items():
            value = None
            if isinstance(parsed, dict):
                value = parsed.get(field)
            if not value:
                value = extract_field_from_text(content, field)
            if not value:
                value = english
            translations[lang] = value
        return {"record": record, "content": content, "translations": translations}
    except Exception as e:
        print(f"Failed {record.get('key')}: {e}")
        return None


def load_progress(path):
    if path and os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return set(json.load(f))
        except Exception:
            return set()
    return set()


def save_progress(path, keys):
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(keys), f, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description="Translate MSRVTT query CSV into multiple languages")
    parser.add_argument("--input_csv", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--prefix", type=str, default="MSRVTT_JSFUSION_test")
    parser.add_argument("--mode", type=str, default="es_pt_ja_ko", choices=list(MODES.keys()))
    parser.add_argument("--raw_jsonl", type=str, default=None)
    parser.add_argument("--progress_file", type=str, default=None)
    parser.add_argument("--model", type=str, default="deepseek-v3")
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--max_workers", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.9)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    progress_file = args.progress_file or os.path.join(args.output_dir, f"translate_{args.mode}.progress.json")
    prompt_template, lang_fields = MODES[args.mode]
    with open(args.input_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    processed = load_progress(progress_file)
    for lang in lang_fields:
        out_path = os.path.join(args.output_dir, f"{args.prefix}_{lang}.csv")
        if os.path.exists(out_path):
            with open(out_path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("key"):
                        processed.add(row["key"])
    records = [r for r in rows if r["key"] not in processed]
    print(f"Total: {len(rows)}, to process: {len(records)}")
    if not records:
        return

    writers = {}
    files = {}
    for lang in lang_fields:
        out_path = os.path.join(args.output_dir, f"{args.prefix}_{lang}.csv")
        fout = open(out_path, "a", encoding="utf-8", newline="")
        writer = csv.DictWriter(fout, fieldnames=["key", "vid_key", "video_id", "sentence"])
        if fout.tell() == 0:
            writer.writeheader()
        writers[lang] = writer
        files[lang] = fout

    client = get_client(base_url=args.base_url)
    failed = []
    processed_count = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {
                executor.submit(
                    process_record,
                    client,
                    args.model,
                    prompt_template,
                    lang_fields,
                    record,
                    args.temperature,
                    args.top_p,
                ): record["key"]
                for record in records
            }
            for future in concurrent.futures.as_completed(futures):
                key = futures[future]
                result = future.result()
                if not result:
                    failed.append(key)
                    continue
                record = result["record"]
                for lang, value in result["translations"].items():
                    writers[lang].writerow(
                        {
                            "key": record["key"],
                            "vid_key": record.get("vid_key", ""),
                            "video_id": record.get("video_id", ""),
                            "sentence": value,
                        }
                    )
                    files[lang].flush()
                if args.raw_jsonl:
                    append_jsonl(
                        args.raw_jsonl,
                        {
                            "key": record["key"],
                            "vid_key": record.get("vid_key", ""),
                            "video_id": record.get("video_id", ""),
                            "sentence": result["content"],
                        },
                    )
                processed.add(key)
                processed_count += 1
                if processed_count % 10 == 0:
                    save_progress(progress_file, processed)
    finally:
        for f in files.values():
            f.close()
    save_progress(progress_file, processed)
    print(f"Done. Success: {len(processed)}, failed: {len(failed)}")


if __name__ == "__main__":
    main()
