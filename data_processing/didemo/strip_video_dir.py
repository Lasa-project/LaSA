import argparse
import json
import os


def transform_item(item):
    output = dict(item)
    output["video"] = os.path.basename(item["video"])
    return output


def main():
    parser = argparse.ArgumentParser(description="Strip directory prefixes from video fields in JSON")
    parser.add_argument("--input_json", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    args = parser.parse_args()

    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        output = [transform_item(item) for item in data]
    else:
        output = transform_item(data)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"Saved {args.output_json}")


if __name__ == "__main__":
    main()
