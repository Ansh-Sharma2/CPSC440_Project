import os
import re
import json
import argparse
from typing import List, Dict, Any


FNAME_RE = re.compile(r"epoch(\d+)_batch(\d+)_t(\d+)\.json$")


def parse_name(fname: str):
    m = FNAME_RE.match(fname)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def load_json_file(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing per-step JSON files")
    parser.add_argument("--output_file", type=str, required=True, help="Path to merged JSON output")
    args = parser.parse_args()

    files = [f for f in os.listdir(args.input_dir) if f.endswith(".json")]
    records: List[Dict[str, Any]] = []

    for fname in files:
        parsed = parse_name(fname)
        if parsed is None:
            continue

        epoch, batch_index, timestep = parsed
        path = os.path.join(args.input_dir, fname)

        obj = load_json_file(path)

        # Ensure required metadata is present even if filename is the source of truth
        obj["epoch"] = obj.get("epoch", epoch)
        obj["batch_index"] = obj.get("batch_index", batch_index)
        obj["timestep"] = obj.get("timestep", timestep)
        obj["source_file"] = fname

        records.append(obj)

    records.sort(key=lambda x: (x["epoch"], x["batch_index"], x["timestep"]))

    output = {
        "input_dir": args.input_dir,
        "num_records": len(records),
        "records": records,
    }

    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Wrote merged JSON with {len(records)} records to {args.output_file}")


if __name__ == "__main__":
    main()