#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clean the predicted_answer field in JSON/JSONL files:
- Remove HTML tags, brackets, and miscellaneous symbols
- Automatically extract option letters such as A/B/C/D (case-insensitive)
- For content without an option, keep the cleaned plain text

Examples:
  "<p>B</p> {<63><1><100><95>}"  ->  "B"
  "(A) rubber"                   ->  "A"
  "Answer: Option D (leather)"   ->  "D"
"""

import os
import re
import json
import argparse
from typing import Any, Dict, Iterable

def iter_items(path: str):
    """Read a JSON or JSONL file."""
    if path.lower().endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)
    else:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            for item in data:
                yield item
        else:
            yield data

def extract_option_letter(text: str) -> str:
    """
    Try to extract the first option letter (A/B/C/D) that appears; takes priority over other cleaning logic.
    Supports multiple formats:
      "(A)", "A)", "A.", "A :", "Option A", "Answer: A", etc.
    """
    if not text:
        return ""
    # Common pattern matching (case-insensitive)
    patterns = [
        r"\boption\s*([A-Da-d])\b",
        r"\banswer\s*[:\-]?\s*([A-Da-d])\b",
        r"\(([A-Da-d])\)",
        r"\b([A-Da-d])[\)\.\:\-]\b",
        r"\b([A-Da-d])\b"
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    return ""

def clean_predicted(text: str) -> str:
    """Comprehensively clean the predicted_answer content."""
    if not text:
        return ""

    t = text

    # Remove HTML tags
    t = re.sub(r"<[^>]+>", " ", t)

    # Remove the clutter inside curly/square/round brackets
    t = re.sub(r"\{.*?\}", " ", t)
    t = re.sub(r"\[.*?\]", " ", t)
    t = re.sub(r"\(.*?\)", " ", t)

    # Remove special characters
    t = re.sub(r"[^A-Za-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()

    # Prefer extracting an A/B/C/D option
    opt = extract_option_letter(text)
    if opt:
        return opt

    # Otherwise return the cleaned text (e.g. when the model answer is not an option)
    return t.strip()

def main():
    parser = argparse.ArgumentParser(description="Clean predicted_answer fields in JSON/JSONL files and extract option letters.")
    parser.add_argument("--input", default="/path/to/visreason/Results/MiniGPT-4/vstar_results.json", help="Path to input .json or .jsonl file")
    parser.add_argument("--output", default="/path/to/visreason/Results/MiniGPT-4/vstar_results_cleaned.json", help="Path to output cleaned file (default: <input>.cleaned.json)")
    args = parser.parse_args()

    input_path = args.input
    output_path = args.output or os.path.splitext(input_path)[0] + ".cleaned.json"

    print(f"Cleaning: {input_path} -> {output_path}")
    items = list(iter_items(input_path))

    cleaned_items = []
    for obj in items:
        if not isinstance(obj, dict):
            continue
        pa = obj.get("predicted_answer", "")
        obj["predicted_answer"] = clean_predicted(str(pa))
        cleaned_items.append(obj)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(cleaned_items, f, ensure_ascii=False, indent=2)

    print(f"Done. Cleaned {len(cleaned_items)} items saved to {output_path}")

if __name__ == "__main__":
    main()
