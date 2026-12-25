import argparse
import json
import os
from multiprocessing import Pool, cpu_count

import cv2
import numpy as np


def detect_black_borders(video_path, threshold=10, black_pixel_max=30, tolerance=5):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    all_top, all_bottom, all_left, all_right = [], [], [], []
    for _ in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        height, width = frame.shape[:2]
        top_black = 0
        for i in range(height):
            if np.all(frame[i, :] <= black_pixel_max):
                top_black += 1
            else:
                break
        bottom_black = 0
        for i in range(height - 1, -1, -1):
            if np.all(frame[i, :] <= black_pixel_max):
                bottom_black += 1
            else:
                break
        left_black = 0
        for j in range(width):
            if np.all(frame[:, j] <= black_pixel_max):
                left_black += 1
            else:
                break
        right_black = 0
        for j in range(width - 1, -1, -1):
            if np.all(frame[:, j] <= black_pixel_max):
                right_black += 1
            else:
                break
        all_top.append(top_black if top_black >= threshold else 0)
        all_bottom.append(bottom_black if bottom_black >= threshold else 0)
        all_left.append(left_black if left_black >= threshold else 0)
        all_right.append(right_black if right_black >= threshold else 0)
    cap.release()

    def is_consistent(values):
        if not values:
            return False
        return (max(values) - min(values)) <= tolerance

    top_consistent = is_consistent(all_top)
    bottom_consistent = is_consistent(all_bottom)
    left_consistent = is_consistent(all_left)
    right_consistent = is_consistent(all_right)
    has_top_bottom = top_consistent and bottom_consistent
    has_left_right = left_consistent and right_consistent
    if not has_top_bottom and not has_left_right:
        return None
    min_top = min(all_top) if has_top_bottom else 0
    min_bottom = min(all_bottom) if has_top_bottom else 0
    min_left = min(all_left) if has_left_right else 0
    min_right = min(all_right) if has_left_right else 0
    border_type = "top_bottom" if has_top_bottom else "left_right"
    return {
        "video_path": video_path,
        "border_type": border_type,
        "top_bottom_height": [min_top, min_bottom],
        "left_right_width": [min_left, min_right],
    }


def process_video(params):
    video_path, threshold, black_pixel_max, tolerance = params
    try:
        result = detect_black_borders(video_path, threshold, black_pixel_max, tolerance)
        return result if result else None
    except Exception as e:
        print(f"Failed: {video_path}, error: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Detect consistent black borders in videos")
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, default="black_borders.jsonl")
    parser.add_argument("--workers", type=int, default=cpu_count())
    parser.add_argument("--threshold", type=int, default=10)
    parser.add_argument("--black_pixel_max", type=int, default=30)
    parser.add_argument("--tolerance", type=int, default=5)
    parser.add_argument("--extensions", nargs="+", default=["mp4", "avi", "mov", "mkv", "flv", "webm"])
    args = parser.parse_args()

    video_exts = tuple("." + ext.lstrip(".").lower() for ext in args.extensions)
    video_files = []
    for root, _, files in os.walk(args.input_dir):
        for file in files:
            if file.lower().endswith(video_exts):
                video_files.append(os.path.join(root, file))
    print(f"Found {len(video_files)} videos")
    tasks = [(p, args.threshold, args.black_pixel_max, args.tolerance) for p in video_files]
    found = 0
    with Pool(args.workers) as pool, open(args.output_jsonl, "w", encoding="utf-8") as f_out:
        for i, result in enumerate(pool.imap_unordered(process_video, tasks), 1):
            if result:
                f_out.write(json.dumps(result, ensure_ascii=False) + "\n")
                found += 1
            if i % 100 == 0:
                print(f"Processed {i}/{len(tasks)}")
    print(f"Done. Videos with borders: {found}")


if __name__ == "__main__":
    main()
