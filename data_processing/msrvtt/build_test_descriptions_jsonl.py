import argparse
import json
import os

import pandas as pd


def parse_video_descriptions(txt_file_path):
    video_descriptions = {}
    with open(txt_file_path, "r", encoding="utf-8") as file:
        for line_num, line in enumerate(file, 1):
            line = line.strip()
            if not line:
                continue
            first_space_index = line.find(" ")
            if first_space_index == -1:
                print(f"Warning: no space separator on line {line_num}: {line}")
                continue
            video_id_with_ext = line[:first_space_index]
            description = line[first_space_index + 1 :].strip()
            video_id = video_id_with_ext[:-4] if video_id_with_ext.endswith(".mp4") else video_id_with_ext
            video_descriptions[video_id] = description
    return video_descriptions


def create_testset_jsonl(csv_file_path, txt_file_path, output_jsonl_path):
    df = pd.read_csv(csv_file_path)
    video_descriptions = parse_video_descriptions(txt_file_path)
    os.makedirs(os.path.dirname(os.path.abspath(output_jsonl_path)), exist_ok=True)
    matched = 0
    missing = 0
    with open(output_jsonl_path, "w", encoding="utf-8") as outfile:
        for _, row in df.iterrows():
            video_id = row["video_id"]
            description = video_descriptions.get(video_id, "")
            if description:
                matched += 1
            else:
                missing += 1
            outfile.write(json.dumps({"video_id": video_id, "description": description}, ensure_ascii=False) + "\n")
    print(f"Total: {len(df)}, matched: {matched}, missing: {missing}")


def main():
    parser = argparse.ArgumentParser(description="Build MSRVTT test description JSONL")
    parser.add_argument("--csv_file", type=str, required=True)
    parser.add_argument("--txt_file", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    args = parser.parse_args()
    create_testset_jsonl(args.csv_file, args.txt_file, args.output_jsonl)


if __name__ == "__main__":
    main()
