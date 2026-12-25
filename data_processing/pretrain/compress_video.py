import argparse
import multiprocessing
import os
import shutil
import subprocess

try:
    from psutil import cpu_count
except ImportError:
    from multiprocessing import cpu_count


def compress_video(params):
    input_video_path, output_video_path, fps, size, crf, preset, keep_aspect, bad_log_path = params
    try:
        os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
        if keep_aspect:
            scale = (
                f"scale='if(gt(a,1),trunc(oh*a/2)*2,{size})':"
                f"'if(gt(a,1),{size},trunc(ow*a/2)*2)'"
            )
        else:
            scale = f"scale={size}:{size}"
        command = [
            "ffmpeg",
            "-y",
            "-err_detect",
            "ignore_err",
            "-i",
            input_video_path,
            "-vf",
            scale,
            "-r",
            str(fps),
            "-map",
            "0:v",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            output_video_path,
        ]
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        _, err = proc.communicate()
        if proc.returncode != 0:
            with open(bad_log_path, "a") as f:
                f.write(f"[ERROR] Failed to process {input_video_path}\n")
            return
        err_str = err.decode("utf-8", errors="ignore")
        if "error" in err_str.lower() or "corrupt" in err_str.lower():
            with open(bad_log_path, "a") as f:
                f.write(f"[WARNING] Bad frames detected in {input_video_path}\n")
        if not os.path.exists(output_video_path) or os.path.getsize(output_video_path) < 1024:
            shutil.copyfile(input_video_path, output_video_path)
            with open(bad_log_path, "a") as f:
                f.write(f"[INFO] Copied original file for {input_video_path}\n")
    except Exception as e:
        with open(bad_log_path, "a") as f:
            f.write(f"[EXCEPTION] {input_video_path}: {str(e)}\n")


def prepare_file_pairs(input_root, output_root, extensions):
    exts = {("." + ext.lstrip(".").lower()) for ext in extensions}
    pairs = []
    for root, _, files in os.walk(input_root):
        for name in files:
            if os.path.splitext(name)[1].lower() in exts:
                in_path = os.path.join(root, name)
                rel_path = os.path.relpath(root, input_root)
                out_dir = os.path.join(output_root, rel_path)
                out_path = os.path.join(out_dir, name)
                if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
                    pairs.append((in_path, out_path))
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Batch compress videos with bad frame handling")
    parser.add_argument("--input_root", type=str, required=True)
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--fps", type=int, default=3)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--crf", type=int, default=23)
    parser.add_argument("--preset", type=str, default="fast")
    parser.add_argument("--workers", type=int, default=cpu_count())
    parser.add_argument("--keep_aspect", action="store_true")
    parser.add_argument("--extensions", nargs="+", default=["mp4", "avi", "mov", "mkv", "flv", "webm"])
    args = parser.parse_args()

    os.makedirs(args.output_root, exist_ok=True)
    bad_log_path = os.path.join(args.output_root, "bad_videos.log")
    pairs = prepare_file_pairs(args.input_root, args.output_root, args.extensions)
    print(f"Videos to process: {len(pairs)}")
    pool = multiprocessing.Pool(args.workers)
    pool.map(
        compress_video,
        [
            (in_path, out_path, args.fps, args.size, args.crf, args.preset, args.keep_aspect, bad_log_path)
            for in_path, out_path in pairs
        ],
    )
    pool.close()
    pool.join()
    print("Compression finished. Log:", bad_log_path)


if __name__ == "__main__":
    main()
