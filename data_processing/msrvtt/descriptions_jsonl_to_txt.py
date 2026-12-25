import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(description="Convert MSRVTT description JSONL to video_descriptions.txt")
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_txt", type=str, required=True)
    parser.add_argument("--name_field", type=str, default=None)
    parser.add_argument("--caption_field", type=str, default=None)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output_txt)), exist_ok=True)
    count = 0
    with open(args.input_jsonl, "r", encoding="utf-8") as fin, open(args.output_txt, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            name = item.get(args.name_field) if args.name_field else None
            caption = item.get(args.caption_field) if args.caption_field else None
            if not name:
                for key in ("name", "video_id", "video"):
                    if item.get(key):
                        name = item[key]
                        break
            if caption is None:
                for key in ("caption", "description", "descriptions"):
                    if item.get(key) is not None:
                        caption = item[key]
                        break
            if isinstance(caption, list):
                caption = caption[0] if caption else None
            if not name or caption is None:
                continue
            if "." not in name:
                name = name + ".mp4"
            fout.write(f"{name} {caption}\n")
            count += 1
    print(f"Wrote {count} descriptions to {args.output_txt}")


if __name__ == "__main__":
    main()
