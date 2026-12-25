import argparse
import json
import os
import re


def txt_to_json(txt_file_path, json_file_path):
    results = []
    with open(txt_file_path, "r", encoding="utf-8") as txt_file:
        for line in txt_file:
            line = line.strip()
            if not line:
                continue
            match = re.match(r"^(\S+)\s+(.+)$", line)
            if match:
                results.append({"video": match.group(1), "caption": match.group(2).strip()})
    os.makedirs(os.path.dirname(os.path.abspath(json_file_path)), exist_ok=True)
    with open(json_file_path, "w", encoding="utf-8") as json_file:
        json.dump(results, json_file, ensure_ascii=False, indent=2)
    print(f"Converted {len(results)} records to {json_file_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert video_descriptions.txt to JSON")
    parser.add_argument("--input_txt", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    args = parser.parse_args()
    txt_to_json(args.input_txt, args.output_json)


if __name__ == "__main__":
    main()
