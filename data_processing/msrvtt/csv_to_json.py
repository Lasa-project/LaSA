import argparse
import json
import os

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Convert MSRVTT query CSV to JSON")
    parser.add_argument("--input_csv", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--video_id_field", type=str, default="video_id")
    parser.add_argument("--sentence_field", type=str, default="sentence")
    parser.add_argument("--video_ext", type=str, default=".mp4")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    result = []
    for _, row in df.iterrows():
        video_file = f"{row[args.video_id_field]}{args.video_ext}"
        result.append({"video": video_file, "caption": row[args.sentence_field]})
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)
    print(f"Converted {len(result)} records to {args.output_json}")


if __name__ == "__main__":
    main()
