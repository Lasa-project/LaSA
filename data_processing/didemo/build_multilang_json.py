import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from data_processing.common import extract_json_from_text


def record_problem(pf, reason, video_id, raw_text, extra=None):
    data = {"reason": reason, "video_id": video_id, "raw_head": raw_text[:300]}
    if extra:
        data.update(extra)
    pf.write(json.dumps(data, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Build per-language DiDeMo test JSON files from raw translation outputs")
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--prefix", type=str, default="DiDeMo_test")
    parser.add_argument("--original_json", type=str, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    lang_dict = {
        "chinese": {},
        "portuguese": {},
        "spanish": {},
        "japanese": {},
        "korean": {},
    }
    required_keys = ["chinese_text", "portuguese_text", "spanish_text", "japanese_text", "korean_text"]
    problems_path = os.path.join(args.output_dir, "problems.jsonl")
    with open(args.input_jsonl, "r", encoding="utf-8") as f, open(problems_path, "a", encoding="utf-8") as pf:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            video_id = data.get("video_id")
            raw_output = data.get("model_output", "")
            output = extract_json_from_text(raw_output)
            if not isinstance(output, dict):
                record_problem(pf, "json_parse_fail", video_id, raw_output)
                continue
            missing = [k for k in required_keys if k not in output]
            if missing:
                record_problem(
                    pf,
                    "missing_key",
                    video_id,
                    raw_output,
                    extra={"missing_key": missing[0], "parsed_keys": list(output.keys())},
                )
                continue
            lang_dict["chinese"][video_id] = output["chinese_text"]
            lang_dict["portuguese"][video_id] = output["portuguese_text"]
            lang_dict["spanish"][video_id] = output["spanish_text"]
            lang_dict["japanese"][video_id] = output["japanese_text"]
            lang_dict["korean"][video_id] = output["korean_text"]

    video_path_mapping = {}
    if args.original_json and os.path.exists(args.original_json):
        with open(args.original_json, "r", encoding="utf-8") as f:
            original_data = json.load(f)
        for item in original_data:
            vid = os.path.splitext(os.path.basename(item["video"]))[0]
            video_path_mapping[vid] = item["video"]

    for lang, d in lang_dict.items():
        out_list = []
        for vid, caption in d.items():
            video_path = video_path_mapping.get(vid, f"test/{vid}.mp4")
            out_list.append({"video": video_path, "caption": caption, "source": "DiDeMo"})
        outfile = os.path.join(args.output_dir, f"{args.prefix}_{lang}.json")
        with open(outfile, "w", encoding="utf-8") as f:
            json.dump(out_list, f, ensure_ascii=False, indent=2)
        print(f"Saved {outfile} ({len(out_list)} videos)")


if __name__ == "__main__":
    main()
