import argparse
import os
from collections import Counter

import pandas as pd


def existing_video(video_root, video_id):
    for ext in (".mp4", ".webm", ".avi", ".mov", ".mkv"):
        if os.path.exists(os.path.join(video_root, video_id + ext)):
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Check CoVR CSV video paths and duplicates")
    parser.add_argument("--csv_file", type=str, required=True)
    parser.add_argument("--video_root", type=str, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.csv_file)
    print(f"Total rows: {len(df)}")
    for column in ("pth1", "pth2"):
        if column not in df.columns:
            print(f"Missing column: {column}")
            continue
        values = df[column].dropna().astype(str).tolist()
        counter = Counter(values)
        duplicates = {k: v for k, v in counter.items() if v > 1}
        missing = [v for v in set(values) if not existing_video(args.video_root, v)]
        print(f"{column}: unique={len(set(values))}, duplicates={len(duplicates)}, missing_files={len(missing)}")
        for value in missing[:10]:
            print(f"  missing: {value}")
    if "pth1" in df.columns and "pth2" in df.columns:
        common = set(df["pth1"].dropna().astype(str)) & set(df["pth2"].dropna().astype(str))
        print(f"Shared pth1/pth2 ids: {len(common)}")


if __name__ == "__main__":
    main()
