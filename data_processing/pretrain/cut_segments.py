import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed


def run_ffmpeg_task(data, output_dir, align_fps=None, fast_mode=False, timeout=300):
    try:
        original_video_path = data["video_path"]
        timestamp = data["timestamp"]
        sentence = data["sentence"]
        duration = data["duration"]
        original_video_name = data["original_video"]
        video_extensions = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
        original_video_file = None
        for ext in video_extensions:
            potential_path = f"{original_video_path}{ext}"
            if os.path.exists(potential_path):
                original_video_file = potential_path
                break
        if not original_video_file:
            return None, f"Video not found: {original_video_path}"
        start_time, end_time = timestamp
        if align_fps is not None and align_fps > 0:
            start_time = round(start_time * align_fps) / align_fps
            end_time = round(end_time * align_fps) / align_fps
        new_video_name = f"{original_video_name}_{start_time:.2f}_{end_time:.2f}"
        output_video_path = os.path.join(output_dir, f"{new_video_name}.mp4")
        if fast_mode:
            cmd = [
                "ffmpeg",
                "-ss",
                str(start_time),
                "-to",
                str(end_time),
                "-i",
                original_video_file,
                "-c",
                "copy",
                "-y",
                output_video_path,
            ]
        else:
            cmd = [
                "ffmpeg",
                "-ss",
                str(start_time),
                "-to",
                str(end_time),
                "-i",
                original_video_file,
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-y",
                output_video_path,
            ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if result.returncode == 0 and os.path.exists(output_video_path):
            new_data = {
                "video_path": output_video_path,
                "video_name": new_video_name,
                "timestamp": [start_time, end_time],
                "sentence": sentence,
                "duration": duration,
                "original_video": original_video_name,
                "original_timestamp": data.get("original_timestamp", timestamp),
                "adjusted": data.get("adjusted", False),
            }
            return new_data, None
        return None, f"FFmpeg failed for {original_video_name}: {result.stderr}"
    except subprocess.TimeoutExpired:
        return None, f"Timeout processing: {data.get('original_video', 'unknown')}"
    except Exception as e:
        return None, f"Error processing {data.get('original_video', 'unknown')}: {e}"


def main():
    parser = argparse.ArgumentParser(description="Cut video segments from annotation timestamps")
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--align_fps", type=float, default=3.0)
    parser.add_argument("--fast_mode", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)
    tasks = []
    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                tasks.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    print(f"Loaded {len(tasks)} tasks")
    success = 0
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor, open(args.output_jsonl, "w", encoding="utf-8") as fout:
        futures = [
            executor.submit(run_ffmpeg_task, data, args.output_dir, args.align_fps, args.fast_mode, args.timeout)
            for data in tasks
        ]
        for i, future in enumerate(as_completed(futures), 1):
            new_data, error = future.result()
            if new_data:
                fout.write(json.dumps(new_data, ensure_ascii=False) + "\n")
                success += 1
            else:
                failed += 1
                print(f"Failed: {error}")
            if i % 100 == 0:
                print(f"Progress {i}/{len(tasks)}")
    print(f"Done. Total: {len(tasks)}, success: {success}, failed: {failed}")


if __name__ == "__main__":
    main()
