import argparse
import json
import os


def extract_test_videos_detailed(test_json_path, all_videos_json_path, output_json_path):
    with open(test_json_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    with open(all_videos_json_path, "r", encoding="utf-8") as f:
        all_videos_data = json.load(f)
    test_video_names = {item["video"] for item in test_data if "video" in item}
    extracted_data = []
    found_videos = set()
    for video_item in all_videos_data:
        if "video" in video_item and video_item["video"] in test_video_names:
            extracted_data.append(video_item)
            found_videos.add(video_item["video"])
    missing_videos = test_video_names - found_videos
    if missing_videos:
        print(f"Warning: {len(missing_videos)} test videos not found")
    os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(extracted_data, f, indent=2, ensure_ascii=False)
    print(f"Extracted {len(extracted_data)} test descriptions to {output_json_path}")


def main():
    parser = argparse.ArgumentParser(description="Extract test video descriptions from full description JSON")
    parser.add_argument("--test_json", type=str, required=True)
    parser.add_argument("--all_videos_json", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    args = parser.parse_args()
    extract_test_videos_detailed(args.test_json, args.all_videos_json, args.output_json)


if __name__ == "__main__":
    main()
