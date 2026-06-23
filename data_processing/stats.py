#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute the conversation round counts and text lengths (character counts) for the multiple Visual-CoT datasets.
- Round counts: up to round3; if roundX is missing or null, that round is treated as absent.
- Text length: the character length of description + reasoning for each round (averaged over the samples that contain that round).
- Output at both the per-dataset granularity and the overall summary granularity: the 1/2/3-round proportions, the average length per round, and the overall weighted-average length.

Input path template:
  /path/to/visreason/Datasets/Visual-CoT/train/{dataset}/merged_dataset_filtered.json

Two file formats are supported:
  1) JSON array (the entire file is a list)
  2) JSONL (one JSON object per line)

Usage examples:
  # Edit the DATASETS list in the script directly, then run
  python stats_visual_cot.py

  # Or use command-line arguments
  python stats_visual_cot.py \
      --root /path/to/visreason/Datasets/Visual-CoT/train \
      --datasets vsr,gqa,textvqa \
      --out /path/to/visreason/Datasets/Visual-CoT/train/round_stats.txt
"""

import os
import json
import argparse
from typing import Dict, Iterable, List, Tuple

# ========= You can list the datasets to compute statistics for directly here =========
DATASETS = [
    "cub",
    "textvqa",
    "docvqa",
    "dude",
    # "emotic",
    "flickr30k",
    "gqa",
    "openimages",
    "sroie",
    "textcap",
    "textvqa",
    "visual7w",
    "vsr"
]

DEFAULT_ROOT = "/path/to/Visual-CoT-Data/train"
DEFAULT_OUT = "/path/to/visreason/Exp/Results/round_stats.txt"


def iter_records(json_path: str) -> Iterable[Dict]:
    """
    Compatible with both JSON array and JSONL formats.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        # First peek at the leading non-whitespace character to decide whether it is an array
        head = f.read(2048)
        f.seek(0)
        first_non_ws = next((ch for ch in head if not ch.isspace()), "")
        if first_non_ws == "[":
            data = json.load(f)
            if not isinstance(data, list):
                raise ValueError(f"Expected a JSON array in: {json_path}")
            for obj in data:
                if isinstance(obj, dict):
                    yield obj
        else:
            # JSON Lines
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    yield obj


def round_exists(sample: Dict, idx: int) -> bool:
    """
    Determine whether round{idx} exists and is non-null.
    """
    key = f"round{idx}"
    return (key in sample) and (sample[key] is not None)


def concat_desc_reason(sample: Dict, idx: int) -> str:
    """
    Extract the description + reasoning of round{idx} (treated as empty strings if missing).
    Assumed structure: sample[f"round{idx}"]["r{idx}_answer"]["description"/"reasoning"].
    """
    key_round = f"round{idx}"
    key_ans = f"r{idx}_answer"
    desc = ""
    reas = ""
    r = sample.get(key_round, None)
    if isinstance(r, dict):
        ans = r.get(key_ans, {})
        if isinstance(ans, dict):
            d = ans.get("description", "")
            q = ans.get("reasoning", "")
            desc = d if isinstance(d, str) else ""
            reas = q if isinstance(q, str) else ""
    return (desc + " " + reas).strip()


def safe_len_chars(s: str) -> int:
    return len(s) if isinstance(s, str) else 0


def format_pct(numer: int, denom: int) -> str:
    if denom <= 0:
        return "0.00%"
    return f"{(numer / denom) * 100:.2f}%"


def process_dataset(dataset: str, root: str):
    """
    Process a single dataset and return:
      dist: percentage distribution and total count (as strings) -> {"1_round": "...%", "2_rounds": "...%", "3_rounds": "...%", "total": "N"}
      avg_per_round: average length and sample count per round -> {1: (avg_len, cnt), 2: (...), 3: (...)}
      overall_avg_len: the sample-count-weighted average length across all rounds (characters)
      overall_sum_len: the total length across all rounds (used as the global weighting numerator)
      overall_cnt: the total count across all rounds (used as the global weighting denominator)
      buckets: the number of samples with exactly 1/2/3 rounds -> {1: n1, 2: n2, 3: n3}
      total: the total number of samples in the dataset (including 0-round samples)
      sum_len: the total length per round -> {1: L1, 2: L2, 3: L3}
      cnt_len: the count per round -> {1: C1, 2: C2, 3: C3}
    """
    path = os.path.join(root, dataset, "merged_dataset_filtered.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Not found: {path}")

    total = 0
    # Running count of whether each round is present (not "exactly how many rounds")
    cnt_rounds_present = {1: 0, 2: 0, 3: 0}
    # Number of samples with exactly 1/2/3 rounds
    buckets = {1: 0, 2: 0, 3: 0}
    # Running length sum and count per round (counted only when that round exists)
    sum_len = {1: 0, 2: 0, 3: 0}
    cnt_len = {1: 0, 2: 0, 3: 0}

    for sample in iter_records(path):
        total += 1

        rounds_present = 0
        for i in (1, 2, 3):
            if round_exists(sample, i):
                rounds_present += 1
                cnt_rounds_present[i] += 1
                text = concat_desc_reason(sample, i)
                sum_len[i] += safe_len_chars(text)
                cnt_len[i] += 1

        if rounds_present in (1, 2, 3):
            buckets[rounds_present] += 1
        # If rounds_present == 0, the sample is counted in total but not in any of the 1/2/3 buckets

    # Round-count proportions (relative to total)
    dist = {
        "1_round": format_pct(buckets[1], total),
        "2_rounds": format_pct(buckets[2], total),
        "3_rounds": format_pct(buckets[3], total),
        "total": str(total),
    }

    # Average length per round
    avg_per_round = {}
    for i in (1, 2, 3):
        c = cnt_len[i]
        avg = (sum_len[i] / c) if c > 0 else 0.0
        avg_per_round[i] = (avg, c)

    # Dataset overall: weighted by the sample count of each round
    overall_sum_len = sum(sum_len[i] for i in (1, 2, 3))
    overall_cnt = sum(cnt_len[i] for i in (1, 2, 3))
    overall_avg_len = (overall_sum_len / overall_cnt) if overall_cnt > 0 else 0.0

    return (
        dist,
        avg_per_round,
        overall_avg_len,
        overall_sum_len,
        overall_cnt,
        buckets,
        total,
        sum_len,
        cnt_len,
    )


def main():
    parser = argparse.ArgumentParser(description="Compute the round-count distribution and per-round text length (characters) for each dataset, and produce a global summary")
    parser.add_argument("--root", type=str, default=DEFAULT_ROOT,
                        help=f"Data root directory (default: {DEFAULT_ROOT})")
    parser.add_argument("--datasets", type=str, default="",
                        help="Comma-separated dataset names (if not provided, the DATASETS list in the script is used)")
    parser.add_argument("--out", type=str, default=DEFAULT_OUT,
                        help=f"Output TXT file path (default: {DEFAULT_OUT})")
    args = parser.parse_args()

    if args.datasets.strip():
        datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    else:
        datasets = DATASETS[:]

    if not datasets:
        raise ValueError("Please fill in the dataset names in the DATASETS list in the script, or specify them with --datasets.")

    lines: List[str] = []
    lines.append("=== Visual-CoT data statistics (round-count distribution & per-round text length) ===\n")

    # Global accumulators (across all datasets)
    global_total = 0
    global_buckets = {1: 0, 2: 0, 3: 0}
    global_sum_len_per_round = {1: 0, 2: 0, 3: 0}
    global_cnt_len_per_round = {1: 0, 2: 0, 3: 0}
    global_sum_len = 0
    global_cnt = 0

    for ds in datasets:
        try:
            (dist, avg_per_round, overall_avg_len, ds_sum_len, ds_cnt,
             ds_buckets, ds_total, ds_sum_len_per_round, ds_cnt_len_per_round) = process_dataset(ds, args.root)
        except FileNotFoundError as e:
            lines.append(f"[{ds}] File not found: {e}\n")
            continue
        except Exception as e:
            lines.append(f"[{ds}] Statistics failed: {repr(e)}\n")
            continue

        # Accumulate into the global totals
        global_total += ds_total
        global_sum_len += ds_sum_len
        global_cnt += ds_cnt
        for k in (1, 2, 3):
            global_buckets[k] += ds_buckets.get(k, 0)
            global_sum_len_per_round[k] += ds_sum_len_per_round.get(k, 0)
            global_cnt_len_per_round[k] += ds_cnt_len_per_round.get(k, 0)

        # Write the result for this dataset
        lines.append(f"Dataset: {ds}")
        lines.append(f"Total samples: {dist['total']}")
        lines.append("Conversation round-count distribution (as a percentage of all samples):")
        lines.append(f"  1 round: {dist['1_round']}")
        lines.append(f"  2 rounds: {dist['2_rounds']}")
        lines.append(f"  3 rounds: {dist['3_rounds']}")
        lines.append("Average character length of description+reasoning per round (counting only the samples that contain that round):")
        for i in (1, 2, 3):
            avg_len, count = avg_per_round[i]
            lines.append(f"  round{i}: average {avg_len:.2f} (sample count {count})")
        lines.append(f"Weighted average (weighted by the sample count of each round): {overall_avg_len:.2f}")
        lines.append("")  # Empty line

    # ===== Summary across all datasets =====
    def pct(n, d):
        return f"{(n / d) * 100:.2f}%" if d > 0 else "0.00%"

    global_avg_per_round = {}
    for k in (1, 2, 3):
        c = global_cnt_len_per_round[k]
        avg_len = (global_sum_len_per_round[k] / c) if c > 0 else 0.0
        global_avg_per_round[k] = (avg_len, c)

    global_avg_len = (global_sum_len / global_cnt) if global_cnt > 0 else 0.0

    lines.append("=== Summary (all datasets) ===")
    lines.append(f"Total samples: {global_total}")
    lines.append("Conversation round-count distribution (as a percentage of all samples):")
    lines.append(f"  1 round: {pct(global_buckets[1], global_total)}")
    lines.append(f"  2 rounds: {pct(global_buckets[2], global_total)}")
    lines.append(f"  3 rounds: {pct(global_buckets[3], global_total)}")
    lines.append("Average character length of description+reasoning per round (counting only the samples that contain that round):")
    for i in (1, 2, 3):
        avg_len, count = global_avg_per_round[i]
        lines.append(f"  round{i}: average {avg_len:.2f} (sample count {count})")
    lines.append(f"Weighted average (weighted by the sample count of each round): {global_avg_len:.2f}")

    # Write to file
    out_path = os.path.abspath(args.out)
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Statistics complete, written to: {out_path}")


if __name__ == "__main__":
    main()
