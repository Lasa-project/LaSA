import argparse
import json


def load_ids(jsonl_file, id_field="id"):
    ids = set()
    with open(jsonl_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if id_field in data:
                ids.add(data[id_field])
    return ids


def main():
    parser = argparse.ArgumentParser(description="Check duplicate ids across JSONL files")
    parser.add_argument("--inputs", nargs="+", type=str, required=True)
    parser.add_argument("--id_field", type=str, default="id")
    args = parser.parse_args()

    id_sets = [load_ids(path, args.id_field) for path in args.inputs]
    all_ids = set()
    duplicate_ids = set()
    for ids in id_sets:
        duplicate_ids |= all_ids & ids
        all_ids |= ids
    if duplicate_ids:
        print(f"Found {len(duplicate_ids)} duplicate ids:")
        for dup in sorted(duplicate_ids):
            print(dup)
    else:
        print("No duplicate ids")


if __name__ == "__main__":
    main()
