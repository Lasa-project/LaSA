import argparse
import concurrent.futures
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from data_generation.multilingual_translation import MULTILINGUAL_TRANSLATION_PROMPT_ZH_PT_ES_JA_KO
from data_processing.common import get_client, get_completion_content, text_completion


def process_caption(client, model, record, caption_text, temperature, top_p):
    vid = record["video_id"]
    try:
        prompt = MULTILINGUAL_TRANSLATION_PROMPT_ZH_PT_ES_JA_KO.format(english_input=caption_text)
        response = text_completion(client, model, prompt, temperature=temperature, top_p=top_p)
        content = get_completion_content(response)
        return {"video_id": vid, "sentence": caption_text, "model_output": content}
    except Exception as e:
        print(f"Failed {vid}: {e}")
        return None


def load_progress(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return set(json.load(f))
        except Exception:
            return set()
    return set()


def main():
    parser = argparse.ArgumentParser(description="Translate MSVD test captions into five languages")
    parser.add_argument("--input_json", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--progress_file", type=str, default=None)
    parser.add_argument("--model", type=str, default="deepseek-v3")
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--max_workers", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--top_p", type=float, default=0.9)
    args = parser.parse_args()

    progress_file = args.progress_file or args.output_jsonl + ".progress.json"
    with open(args.input_json, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    processed = load_progress(progress_file)
    tasks = []
    for item in dataset:
        vid = item["video_id"]
        for idx, caption in enumerate(item["caption"]):
            key = f"{vid}__{idx}"
            if key not in processed:
                tasks.append((item, caption, key))
    print(f"Total captions to process: {len(tasks)}")
    if not tasks:
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)
    client = get_client(base_url=args.base_url)
    done = 0
    with open(args.output_jsonl, "a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            future_map = {
                executor.submit(
                    process_caption,
                    client,
                    args.model,
                    item,
                    caption,
                    args.temperature,
                    args.top_p,
                ): key
                for item, caption, key in tasks
            }
            for future in concurrent.futures.as_completed(future_map):
                key = future_map[future]
                result = future.result()
                if result:
                    fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                    fout.flush()
                    processed.add(key)
                done += 1
                if done % 20 == 0:
                    with open(progress_file, "w", encoding="utf-8") as pf:
                        json.dump(list(processed), pf, ensure_ascii=False)
                    print(f"Progress: {done}/{len(tasks)}")
    with open(progress_file, "w", encoding="utf-8") as pf:
        json.dump(list(processed), pf, ensure_ascii=False)
    print("Done")


if __name__ == "__main__":
    main()
