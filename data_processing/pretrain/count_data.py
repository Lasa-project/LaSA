import argparse
import json
import os


def count_jsonl(jsonl_path, video_root=None, video_field="video", queries_field="queries"):
    raw_count = 0
    valid_count = 0
    dataset_count = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            raw_count += 1
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if video_root is not None and video_field in item:
                video_value = item[video_field]
                video_path = os.path.join(video_root, video_value) if not os.path.isabs(video_value) else video_value
                if not os.path.exists(video_path):
                    continue
            valid_count += 1
            queries = item.get(queries_field)
            if isinstance(queries, list):
                dataset_count += len(queries)
            else:
                dataset_count += 1
    return raw_count, valid_count, dataset_count


def main():
    parser = argparse.ArgumentParser(description="Count records and expanded query-video pairs in a JSONL file")
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--video_root", type=str, default=None)
    parser.add_argument("--video_field", type=str, default="video")
    parser.add_argument("--queries_field", type=str, default="queries")
    args = parser.parse_args()
    raw, valid, dataset = count_jsonl(
        args.input_jsonl,
        video_root=args.video_root,
        video_field=args.video_field,
        queries_field=args.queries_field,
    )
    print(f"raw={raw}, valid={valid}, expanded={dataset}")


if __name__ == "__main__":
    main()
