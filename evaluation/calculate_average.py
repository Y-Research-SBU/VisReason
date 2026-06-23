#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Read several evaluation result TXT files (filenames you specify) from a given folder,
parse Graded and Avg from the Overall Statistics section,
compute the micro-average: sum(Avg_i * Graded_i) / sum(Graded_i),
and write the result to the txt specified by --output.

Usage example:
python micro_average.py \
  --input-dir /path/to/results_dir \
  --names a.report.txt b.report.txt c.report.txt \
  --output /path/to/summary.txt

Or read names from a list file (one per line; entries without an extension are treated as a "prefix" match):
python micro_average.py \
  --input-dir /path/to/results_dir \
  --names-file /path/to/list.txt \
  --output /path/to/summary.txt
"""

import argparse
import os
import re
from typing import List, Optional, Dict, Tuple

# Only need to parse the two fields Graded and Avg
OVERALL_RE = re.compile(
    r"==== Overall Statistics ====.*?Graded\s*:\s*(?P<graded>\d+).*?Avg\s*:\s*(?P<avg>[0-9]*\.?[0-9]+)",
    re.IGNORECASE | re.DOTALL
)


def parse_graded_avg(path: str) -> (int, float):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    m = OVERALL_RE.search(text)
    if not m:
        raise ValueError(f"Cannot parse Graded/Avg from: {path}")
    return int(m.group("graded")), float(m.group("avg"))


def load_names(names: Optional[List[str]], names_file: Optional[str]) -> List[str]:
    out: List[str] = []
    if names:
        out.extend(n.strip() for n in names if n and n.strip())
    if names_file:
        with open(names_file, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    out.append(s)
    # Deduplicate while preserving order
    seen = set()
    dedup = []
    for n in out:
        if n not in seen:
            dedup.append(n)
            seen.add(n)
    return dedup


def resolve_paths_by_prefix(input_dir: str, prefixes: List[str]) -> List[Tuple[str, str]]:
    """
    Collect files based on "prefix matching": a file is selected if its basename starts with any prefix.
    - Not recursive; only searches directly under input_dir
    - Matching is case-insensitive
    - Returns [(basename, abs_path), ...], sorted by basename
    """
    if not prefixes:
        raise FileNotFoundError("No prefixes provided")

    # Lowercase everything for case-insensitive matching
    pref_lowers = [p.lower() for p in prefixes]

    results: List[Tuple[str, str]] = []
    seen_paths = set()
    matched_prefixes = {p: False for p in pref_lowers}

    for name in os.listdir(input_dir):
        p = os.path.join(input_dir, name)
        if not os.path.isfile(p):
            continue
        base_lower = name.lower()
        for pref in pref_lowers:
            if base_lower.startswith(pref):
                if p not in seen_paths:
                    results.append((name, p))
                    seen_paths.add(p)
                matched_prefixes[pref] = True
                break  # A file matching any prefix is enough

    results.sort(key=lambda x: x[0].lower())

    # Friendly notice for prefixes that matched nothing (does not abort)
    unmatched = [prefixes[i] for i, pref in enumerate(
        pref_lowers) if not matched_prefixes[pref]]
    if unmatched:
        print(
            f"[WARN] No files matched these prefixes under {input_dir}: {unmatched}")

    if not results:
        raise FileNotFoundError(
            f"No files matched prefixes {prefixes} under: {input_dir}")

    return results

# all = ["cub", "docvqa", "gqa", "dude", "flickr30k", "openimages", "sroie", "textcap", "textvqa", "visual7w", "vsr"]
# text/doc = ["docvqa", "sroie", "textcap", "textvqa", "dude"]
# fine-grained = ["cub"]
# general vqa = ["visual7w", "flickr30k"]
# spatial relation reasoning = ["gqa", "openimages", "vsr"]
def main():
    ap = argparse.ArgumentParser(
        description="Compute micro-average from selected evaluation TXT files.")
    ap.add_argument("--input-dir", default="/path/to/visreason/Results/GPT_evaluated/MiniGPT-4",
                    help="Folder containing result TXT files")
    ap.add_argument("--names", nargs="*", default=["cub", "docvqa", "gqa", "dude", "flickr30k", "openimages", "sroie", "textcap", "textvqa", "visual7w", "vsr"],
                    help="Filename *prefixes* to include (space-separated). e.g., 'cub' matches 'cub.report.txt'")
    ap.add_argument("--names-file", default=None,
                    help="A text file with one filename prefix per line")
    ap.add_argument("--output", default="/path/to/visreason/Results/GPT_evaluated/MiniGPT-4/average_summary.txt",
                    help="Path to write the micro-average summary txt")
    args = ap.parse_args()

    wanted_prefixes = load_names(args.names, args.names_file)
    if not wanted_prefixes:
        raise SystemExit(
            "Please provide filename prefixes via --names or --names-file.")

    input_dir = os.path.abspath(args.input_dir)
    matched_files = resolve_paths_by_prefix(input_dir, wanted_prefixes)

    total_graded = 0
    weighted_sum = 0.0
    per_file = []  # (basename, path, graded, avg)

    for base, path in matched_files:
        graded, avg = parse_graded_avg(path)
        per_file.append((base, path, graded, avg))
        total_graded += graded
        weighted_sum += graded * avg

    if total_graded == 0:
        raise SystemExit("Total graded is zero. Nothing to average.")

    micro_avg = weighted_sum / total_graded

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write("==== Micro Average Summary ====\n")
        f.write(f"Input dir   : {input_dir}\n")
        f.write(f"Prefixes    : {', '.join(wanted_prefixes)}\n")
        f.write(f"Files       : {len(per_file)}\n\n")
        f.write("-- Per-file --\n")
        for base, path, graded, avg in per_file:
            f.write(
                f"{base}\n  path   : {path}\n  graded : {graded}\n  avg    : {avg:.6f}\n")
        f.write("\n-- Result --\n")
        f.write(f"Total graded     : {total_graded}\n")
        f.write(f"Micro average    : {micro_avg:.6f}\n")

    print(
        f"[OK] Matched {len(per_file)} files. Micro average: {micro_avg:.6f} (total graded={total_graded})")
    print(f"[OK] Wrote summary to: {args.output}")


if __name__ == "__main__":
    main()
