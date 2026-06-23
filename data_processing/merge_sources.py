#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import argparse
from pathlib import Path
from tqdm import tqdm
import fnmatch
import sys

def collect_files(input_dir: Path, files=None, include=None, exclude=None):
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input dir not found: {input_dir}")

    candidates = []
    if files:  # Explicitly named files
        for f in files:
            p = input_dir / f
            if p.suffix != ".json":
                # Automatically append .json when written without an extension
                p = p.with_suffix(".json")
            candidates.append(p)
    else:
        # Use include patterns (or default to *.json)
        all_jsons = list(input_dir.glob("*.json"))
        if include:
            matched = []
            for pat in include:
                matched.extend([p for p in all_jsons if fnmatch.fnmatch(p.name, pat)])
        else:
            matched = all_jsons  # Without include, use all .json files in the directory

        # exclude filtering
        if exclude:
            def excluded(name):
                return any(fnmatch.fnmatch(name, pat) for pat in exclude)
            matched = [p for p in matched if not excluded(p.name)]

        # Deduplicate while preserving order
        seen = set()
        candidates = []
        for p in matched:
            if p not in seen:
                seen.add(p)
                candidates.append(p)

    # Existence check
    missing = [str(p) for p in candidates if not p.exists()]
    if missing:
        raise FileNotFoundError("These files do not exist:\n  " + "\n  ".join(missing))

    return candidates

def merge_json_files(files, output_path: Path, strict: bool = False):
    all_data = []
    for json_file in tqdm(files, desc="Merging JSON files"):
        try:
            with open(json_file, "r") as f:
                data = json.load(f)
            if isinstance(data, list):
                all_data.extend(data)
            elif isinstance(data, dict):
                all_data.append(data)  # Keep a single dict as one record
            else:
                print(f"[WARN] Unexpected top-level JSON type in {json_file}: {type(data)}")
        except Exception as e:
            msg = f"[ERROR] Failed to load {json_file}: {e}"
            if strict:
                raise RuntimeError(msg)
            else:
                print(msg)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)

    print(f"Merged {len(files)} files into {output_path}")
    print(f"Total entries: {len(all_data)}")

def main():
    parser = argparse.ArgumentParser(
        description="Merge selected JSON datasets under a directory."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/path/to/visreason/Exp/dataset-refine"),
        help="Directory (containing one or more .json datasets)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default="/path/to/visreason/Exp/dataset-refine/merged_selected_all.json",
        help="Output file path (default: <input-dir>/merged_selected.json)",
    )

    # Choose one of two: explicit filenames or wildcard include
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument(
        "--files",
        nargs="+",
        help="Explicitly specify the filenames to merge (relative to input-dir; the .json suffix may be omitted)",
    )
    group.add_argument(
        "--include",
        nargs="+",
        help="Select via wildcards (e.g. --include 'gqa*.json' 'textvqa_*.json')",
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        default=["merged_selected.json", "merged_selected_all_wo_cub.json"],
        help="(Optional) Exclude wildcards (e.g. --exclude '*debug*.json' 'ocr.json')",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Strict mode: exit with an error if any file fails to load (default: skip errors and continue)",
    )

    args = parser.parse_args()

    try:
        files = collect_files(
            input_dir=args.input_dir,
            files=args.files,
            include=args.include,
            exclude=args.exclude,
        )
        if not files:
            print("No files selected. Check --files / --include / --exclude.", file=sys.stderr)
            sys.exit(1)

        output_path = (
            args.output
            if args.output is not None
            else (args.input_dir / "merged_selected.json")
        )

        print("Selected files:")
        for p in files:
            print(" -", p.name)

        merge_json_files(files, output_path, strict=args.strict)

    except Exception as e:
        print(f"[FATAL] {e}", file=sys.stderr)
        sys.exit(2)

if __name__ == "__main__":
    main()
