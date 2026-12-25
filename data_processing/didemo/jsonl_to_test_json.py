import argparse
import json
import os


def jsonl_to_json(jsonl_file_path, json_file_path):
    result = []
    with open(jsonl_file_path, "r", encoding="utf-8") as jsonl_file:
        for line in jsonl_file:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"JSON decode error: {e}")
                continue
            if "name" in data:
                data["video"] = data.pop("name")
            result.append(data)
    os.makedirs(os.path.dirname(os.path.abspath(json_file_path)), exist_ok=True)
    with open(json_file_path, "w", encoding="utf-8") as json_file:
        json.dump(result, json_file, ensure_ascii=False, indent=2)
    print(f"Converted {len(result)} records to {json_file_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert description JSONL to test JSON with video field")
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    args = parser.parse_args()
    jsonl_to_json(args.input_jsonl, args.output_json)


if __name__ == "__main__":
    main()
