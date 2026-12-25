import argparse
import json
import os


def json_to_jsonl(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        data = [data]
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Converted {len(data)} records to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Convert a JSON array to JSONL")
    parser.add_argument("--input_json", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    args = parser.parse_args()
    json_to_jsonl(args.input_json, args.output_jsonl)


if __name__ == "__main__":
    main()
