import argparse
import csv
import json
import os
import re


def extract_field_from_json(content, field_name):
    try:
        data = json.loads(content)
        if field_name in data:
            return data[field_name]
    except Exception:
        pass
    patterns = [
        fr'"{field_name}"\s*:\s*"([^"]+)"',
        fr"'{field_name}'\s*:\s*'([^']+)'",
        fr'{field_name}\s*:\s*"([^"]+)"',
        fr"{field_name}\s*:\s*([^,\}}]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, content)
        if match:
            return match.group(1).strip()
    return None


def jsonl_to_multilang_csv(jsonl_path, output_dir, prefix="MSRVTT_JSFUSION_test"):
    os.makedirs(output_dir, exist_ok=True)
    lang_fields = {
        "spanish_text": "spanish",
        "portuguese_text": "portuguese",
        "japanese_text": "japanese",
        "korean_text": "korean",
    }
    writers = {}
    files = {}
    for field, lang in lang_fields.items():
        csv_path = os.path.join(output_dir, f"{prefix}_{lang}.csv")
        fout = open(csv_path, "w", newline="", encoding="utf-8-sig")
        writer = csv.DictWriter(fout, fieldnames=["key", "vid_key", "video_id", "sentence"])
        writer.writeheader()
        writers[field] = writer
        files[field] = fout
    try:
        with open(jsonl_path, "r", encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sentence = record.get("sentence", "")
                for field in lang_fields:
                    text = extract_field_from_json(sentence, field)
                    if text:
                        writers[field].writerow(
                            {
                                "key": record.get("key", ""),
                                "vid_key": record.get("vid_key", ""),
                                "video_id": record.get("video_id", ""),
                                "sentence": text,
                            }
                        )
    finally:
        for f in files.values():
            f.close()
    print(f"Parsed translations written to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Parse raw MSRVTT translation JSONL into per-language CSVs")
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--prefix", type=str, default="MSRVTT_JSFUSION_test")
    args = parser.parse_args()
    jsonl_to_multilang_csv(args.input_jsonl, args.output_dir, args.prefix)


if __name__ == "__main__":
    main()
