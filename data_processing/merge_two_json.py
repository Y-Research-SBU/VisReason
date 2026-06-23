#!/usr/bin/env python3
"""
merge_json.py — Deep-merge two JSON files.

Rules (defaults):
- dict + dict: recursively merge; keys in file B override file A when values conflict.
- list + list: concatenate (or make unique with --array unique).
- scalars (number/string/bool/null): value from file B wins (configurable).
- type mismatch (e.g., dict vs list): file B wins (configurable).

Usage:
  python merge_json.py a.json b.json -o merged.json
  python merge_json.py a.json b.json --array unique --scalar a
  cat a.json | python merge_json.py - b.json

Options:
  --array {concat,unique,a,b}   Strategy for lists (default: concat)
  --scalar {a,b,error}          Strategy for scalar conflicts (default: b)
  --mismatch {a,b,error}        Strategy when types differ (default: b)
  -o, --output FILE             Output file (default: stdout)
  --indent N                    Pretty-print indent (default: 2)
  --no-pretty                   Minify output
"""

import argparse
import json
import sys
from typing import Any, Iterable

def load_json(path: str) -> Any:
    try:
        data = sys.stdin.read() if path == "-" else open(path, "r", encoding="utf-8").read()
        return json.loads(data)
    except json.JSONDecodeError as e:
        where = "stdin" if path == "-" else path
        sys.exit(f"[error] Failed to parse JSON from {where}: {e}")
    except OSError as e:
        sys.exit(f"[error] Failed to read {path}: {e}")

def unique_list(items: Iterable[Any]) -> list:
    """
    Make a list unique while preserving order.
    For dicts/lists, uniqueness is based on a JSON-serialized fingerprint.
    """
    seen = set()
    out = []
    for it in items:
        try:
            key = json.dumps(it, sort_keys=True, ensure_ascii=False)
        except TypeError:
            # Fallback for non-serializable entries (rare in JSON): use repr
            key = repr(it)
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out

def deep_merge(a: Any, b: Any, array_strategy: str, scalar_strategy: str, mismatch_strategy: str) -> Any:
    # Both dicts -> recursive merge
    if isinstance(a, dict) and isinstance(b, dict):
        result = dict(a)  # shallow copy
        for k, vb in b.items():
            if k in result:
                result[k] = deep_merge(result[k], vb, array_strategy, scalar_strategy, mismatch_strategy)
            else:
                result[k] = vb
        return result

    # Both lists -> resolve per strategy
    if isinstance(a, list) and isinstance(b, list):
        if array_strategy == "concat":
            return a + b
        elif array_strategy == "unique":
            return unique_list(list(a) + list(b))
        elif array_strategy == "a":
            return a
        elif array_strategy == "b":
            return b
        else:
            raise ValueError(f"Unknown array strategy: {array_strategy}")

    # Both scalars (or non-dict/list JSON values)
    scalar_like = (not isinstance(a, (dict, list))) and (not isinstance(b, (dict, list)))
    if scalar_like:
        if scalar_strategy == "a":
            return a
        elif scalar_strategy == "b":
            return b
        elif scalar_strategy == "error":
            raise TypeError(f"Scalar conflict: {a!r} vs {b!r}")
        else:
            raise ValueError(f"Unknown scalar strategy: {scalar_strategy}")

    # Type mismatch
    if mismatch_strategy == "a":
        return a
    elif mismatch_strategy == "b":
        return b
    elif mismatch_strategy == "error":
        raise TypeError(f"Type mismatch: {type(a).__name__} vs {type(b).__name__}")
    else:
        raise ValueError(f"Unknown mismatch strategy: {mismatch_strategy}")

def main():
    p = argparse.ArgumentParser(description="Deep-merge two JSON files.", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--file_a", default="/path/to/visreason/Exp/dataset/merged_dataset_baseline.json", help="First JSON file path or '-' for stdin")
    p.add_argument("--file_b", default="/path/to/visreason/Exp/dataset/gqa.json", help="Second JSON file path")
    p.add_argument("-o", "--output", default="/path/to/visreason/Exp/dataset/merged_dataset_all.json", help="Output file (default: stdout)")
    p.add_argument("--array", choices=["concat", "unique", "a", "b"], default="concat", help="List merge strategy (default: concat)")
    p.add_argument("--scalar", choices=["a", "b", "error"], default="b", help="Scalar conflict strategy (default: b)")
    p.add_argument("--mismatch", choices=["a", "b", "error"], default="b", help="Type mismatch strategy (default: b)")
    p.add_argument("--indent", type=int, default=2, help="Pretty-print indent (default: 2)")
    p.add_argument("--no-pretty", action="store_true", help="Minify output (ignore --indent)")
    args = p.parse_args()

    a = load_json(args.file_a)
    b = load_json(args.file_b)

    try:
        merged = deep_merge(a, b, args.array, args.scalar, args.mismatch)
    except (TypeError, ValueError) as e:
        sys.exit(f"[error] {e}")

    indent = None if args.no_pretty else args.indent
    out_text = json.dumps(merged, ensure_ascii=False, indent=indent)

    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(out_text + ("\n" if not out_text.endswith("\n") else ""))
        except OSError as e:
            sys.exit(f"[error] Failed to write {args.output}: {e}")
    else:
        # Write to stdout
        sys.stdout.write(out_text)
        if not out_text.endswith("\n"):
            sys.stdout.write("\n")

if __name__ == "__main__":
    main()
