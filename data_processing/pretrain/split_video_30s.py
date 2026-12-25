import argparse
import math
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed


def get_video_duration(path):
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return float(result.stdout)


def split_video_ffmpeg(input_path, output_dir, max_duration=30, reencode=True):
    try:
        duration = get_video_duration(input_path)
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        if duration <= max_duration:
            output_path = os.path.join(output_dir, f"{base_name}.mp4")
            if reencode:
                cmd = [
                    "ffmpeg",
                    "-i",
                    input_path,
                    "-c:v",
                    "libx264",
                    "-c:a",
                    "aac",
                    "-strict",
                    "experimental",
                    output_path,
                    "-y",
                ]
            else:
                cmd = ["ffmpeg", "-i", input_path, "-c", "copy", output_path, "-y"]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            num_parts = math.ceil(duration / max_duration)
            part_duration = duration / num_parts
            for i in range(num_parts):
                start = i * part_duration
                end = min((i + 1) * part_duration + 0.01, duration)
                output_path = os.path.join(output_dir, f"{base_name}_part{i + 1}.mp4")
                if reencode:
                    cmd = [
                        "ffmpeg",
                        "-i",
                        input_path,
                        "-ss",
                        str(start),
                        "-to",
                        str(end),
                        "-c:v",
                        "libx264",
                        "-c:a",
                        "aac",
                        "-strict",
                        "experimental",
                        output_path,
                        "-y",
                    ]
                else:
                    cmd = [
                        "ffmpeg",
                        "-i",
                        input_path,
                        "-ss",
                        str(start),
                        "-to",
                        str(end),
                        "-c",
                        "copy",
                        output_path,
                        "-y",
                    ]
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return input_path, None
    except Exception as e:
        return input_path, str(e)


def main():
    parser = argparse.ArgumentParser(description="Split long videos into clips of at most max_duration seconds")
    parser.add_argument("--input_folders", nargs="+", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_duration", type=float, default=30.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reencode", action="store_true")
    parser.add_argument("--extensions", nargs="+", default=["mp4", "mov", "avi", "mkv", "webm"])
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    extensions = tuple("." + ext.lstrip(".").lower() for ext in args.extensions)
    video_files = []
    for folder in args.input_folders:
        for name in os.listdir(folder):
            if name.lower().endswith(extensions):
                video_files.append(os.path.join(folder, name))
    print(f"Found {len(video_files)} videos")
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(split_video_ffmpeg, path, args.output_dir, args.max_duration, args.reencode)
            for path in video_files
        ]
        for future in as_completed(futures):
            path, error = future.result()
            if error:
                failures.append((path, error))
                print(f"Failed {path}: {error}")
    print(f"Done. Success: {len(video_files) - len(failures)}, failed: {len(failures)}")


if __name__ == "__main__":
    main()
