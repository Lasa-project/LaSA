import argparse
import glob
import json
import os

TEMPLATE = (
    "Instruct: Given a reference video description and a modification instruction, "
    "retrieve the video matching the modified content.\n"
    "Reference: {ref}\n"
    "Modification: {edit}"
)


def resolve_video(videos_dir, video_id):
    base = os.path.basename(str(video_id))
    matches = sorted(glob.glob(os.path.join(videos_dir, base + ".*")))
    if matches:
        return matches[0]
    return os.path.join(videos_dir, base + ".mp4")


def main():
    parser = argparse.ArgumentParser(description="Build CoVR-R metadata.jsonl from merged_webvid_ss2.json")
    parser.add_argument("--source_json", type=str, required=True)
    parser.add_argument("--videos_dir", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    args = parser.parse_args()

    with open(args.source_json, "r", encoding="utf-8") as f:
        raw = json.load(f)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)
    index = 0
    count = 0
    with open(args.output_jsonl, "w", encoding="utf-8") as fout:
        for group in raw:
            for group_name, items in group.items():
                for item in items:
                    video_id1 = str(item["video_source"])
                    video_id2 = str(item["video_target"])
                    description1 = item["description_source"]
                    description2 = item["description_target"]
                    edit = item["modification_text"]
                    reasoned_text = item.get("reasoned_target_video_description__main", "")
                    text_normal = TEMPLATE.format(ref=description1, edit=edit)
                    text_reason = text_normal + "\nReference Reasoning: " + reasoned_text
                    record = {
                        "id": index,
                        "source": group_name,
                        "video_id1": video_id1,
                        "video_id2": video_id2,
                        "video": resolve_video(args.videos_dir, video_id2),
                        "description1": description1,
                        "description2": description2,
                        "edit": edit,
                        "reasoned_text": reasoned_text,
                        "text_normal": text_normal,
                        "text_reason": text_reason,
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    index += 1
                    count += 1
    print(f"Wrote {count} records to {args.output_jsonl}")


if __name__ == "__main__":
    main()
