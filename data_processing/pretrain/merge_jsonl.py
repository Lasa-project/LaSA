import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(description="Concatenate JSONL files")
    parser.add_argument("--inputs", nargs="+", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--dedupe_field", type=str, default=None)
    args = parser.parse_args()

    seen = set()
    written = 0
    skipped = 0
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fout:
        for path in args.inputs:
            with open(path, "r", encoding="utf-8") as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    if args.dedupe_field:
                        key = item.get(args.dedupe_field)
                        if key in seen:
                            skipped += 1
                            continue
                        seen.add(key)
                    fout.write(json.dumps(item, ensure_ascii=False) + "\n")
                    written += 1
    print(f"Wrote {written} records, skipped {skipped} duplicates to {args.output}")


if __name__ == "__main__":
    main()
