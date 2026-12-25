import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from data_processing.common import extract_last_json_block


def parse_queries(response_text):
    block = extract_last_json_block(response_text)
    if not block:
        return None, "cannot_parse"
    try:
        parsed = json.loads(block)
    except json.JSONDecodeError:
        return None, "cannot_parse"
    if not isinstance(parsed, dict):
        return None, "cannot_parse"
    queries = parsed.get("queries")
    if queries is None:
        queries = parsed.get("Queries")
    if queries is None:
        return None, "invalid_queries"
    if isinstance(queries, dict):
        keys = ["1", "2", "3", "4", "5"] if "1" in queries else [1, 2, 3, 4, 5]
        extracted = [queries.get(str(k)) if str(k) in queries else queries.get(k) for k in keys]
        if any(q is None for q in extracted):
            return None, "invalid_queries"
        extracted = [str(q) for q in extracted]
    elif isinstance(queries, list):
        extracted = [None if q is None else str(q) for q in queries]
    else:
        return None, "invalid_queries"
    if len(extracted) != 5 or any(q is None or q.strip() in ("", "None", "null") for q in extracted):
        return None, "invalid_queries"
    return extracted, None


def main():
    parser = argparse.ArgumentParser(description="Parse generated queries from raw API responses")
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--error_jsonl", type=str, default=None)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)
    if args.error_jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(args.error_jsonl)), exist_ok=True)
    valid_count = 0
    parse_errors = 0
    invalid_queries = 0
    with open(args.input_jsonl, "r", encoding="utf-8") as fin, open(args.output_jsonl, "w", encoding="utf-8") as fout:
        error_file = open(args.error_jsonl, "w", encoding="utf-8") if args.error_jsonl else None
        try:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    parse_errors += 1
                    if error_file:
                        error_file.write(line + "\n")
                    continue
                response = data.get("response")
                if not isinstance(response, str):
                    parse_errors += 1
                    if error_file:
                        error_file.write(line + "\n")
                    continue
                queries, reason = parse_queries(response)
                if reason == "cannot_parse":
                    parse_errors += 1
                    if error_file:
                        error_file.write(line + "\n")
                    continue
                if reason == "invalid_queries":
                    invalid_queries += 1
                    if error_file:
                        error_file.write(line + "\n")
                    continue
                data.pop("response", None)
                data["queries"] = queries
                fout.write(json.dumps(data, ensure_ascii=False) + "\n")
                valid_count += 1
        finally:
            if error_file:
                error_file.close()
    print(f"Valid: {valid_count}, parse errors: {parse_errors}, invalid queries: {invalid_queries}")


if __name__ == "__main__":
    main()
