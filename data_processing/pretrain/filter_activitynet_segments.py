import argparse
import json
import os
def collect_existing_videos(video_folders):
    existing_videos = {}
    for base_folder in video_folders:
        train_c_path = os.path.join(base_folder, "train_c")
        if os.path.exists(train_c_path):
            for item in os.listdir(train_c_path):
                item_path = os.path.join(train_c_path, item)
                if os.path.isfile(item_path):
                    existing_videos.setdefault(os.path.splitext(item)[0], base_folder)
    return existing_videos


def adjust_timestamp(timestamp, total_duration, min_duration):
    start, end = timestamp
    duration = end - start
    if duration >= min_duration:
        return timestamp, False
    needed_extension = min_duration - duration
    extension_front = min(needed_extension / 2, start)
    new_start = max(0, start - extension_front)
    extension_back = min(needed_extension - extension_front, total_duration - end)
    new_end = min(total_duration, end + extension_back)
    if new_end - new_start < min_duration:
        additional_front = min(min_duration - (new_end - new_start), new_start)
        new_start = max(0, new_start - additional_front)
    if new_end - new_start < min_duration:
        return None, True
    return [round(new_start, 2), round(new_end, 2)], True


def process_video_segments(input_jsonl_path, output_jsonl_path, video_folders, max_duration=40.0, min_duration=6.0):
    existing_videos = collect_existing_videos(video_folders)
    print(f"Found {len(existing_videos)} existing videos")
    segment_count = 0
    adjusted_count = 0
    os.makedirs(os.path.dirname(os.path.abspath(output_jsonl_path)), exist_ok=True)
    with open(input_jsonl_path, "r", encoding="utf-8") as infile, open(output_jsonl_path, "w", encoding="utf-8") as outfile:
        for line in infile:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            video_name = data["video_name"]
            if video_name not in existing_videos:
                continue
            total_duration = data["duration"]
            timestamps = data["timestamps"]
            sentences = data["sentences"]
            for timestamp, sentence in zip(timestamps, sentences):
                duration = timestamp[1] - timestamp[0]
                if duration > max_duration:
                    continue
                adjusted_timestamp, adjusted = adjust_timestamp(timestamp, total_duration, min_duration)
                if adjusted_timestamp is None:
                    continue
                if adjusted:
                    adjusted_count += 1
                found_folder = existing_videos.get(video_name)
                if not found_folder:
                    continue
                video_path = f"{found_folder}/train_c/{video_name}"
                entry = {
                    "video_path": video_path,
                    "timestamp": adjusted_timestamp,
                    "sentence": sentence,
                    "duration": round(adjusted_timestamp[1] - adjusted_timestamp[0], 2),
                    "original_video": video_name,
                    "original_timestamp": timestamp,
                    "adjusted": adjusted,
                }
                outfile.write(json.dumps(entry, ensure_ascii=False) + "\n")
                segment_count += 1
    print(f"Total segments: {segment_count}, adjusted: {adjusted_count}")


def main():
    parser = argparse.ArgumentParser(description="Build ActivityNet segment annotations from train.jsonl")
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--video_folders", nargs="+", type=str, required=True)
    parser.add_argument("--max_duration", type=float, default=40.0)
    parser.add_argument("--min_duration", type=float, default=6.0)
    args = parser.parse_args()
    process_video_segments(
        args.input_jsonl,
        args.output_jsonl,
        args.video_folders,
        max_duration=args.max_duration,
        min_duration=args.min_duration,
    )


if __name__ == "__main__":
    main()
