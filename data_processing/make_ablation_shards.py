#!/usr/bin/env python3
"""Create ablation JSONL shards by removing one dataset from existing shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def belongs_to_dataset(example: dict, dataset: str) -> bool:
    markers = (
        f"/cot_image_data/{dataset}/",
        f"/Cropped_imgs/{dataset}/",
    )
    return any(any(marker in image for marker in markers) for image in example.get("images", []))


def dump(out_dir: Path, part: int, rows: list[str]) -> None:
    if not rows:
        return
    path = out_dir / f"part-{part:05d}.jsonl"
    path.write_text("\n".join(rows), encoding="utf-8")
    print(f"Wrote {path} {len(rows)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-shards", type=Path, required=True)
    parser.add_argument("--output-shards", type=Path, required=True)
    parser.add_argument("--remove-dataset", required=True)
    parser.add_argument("--max-lines", type=int, default=20_000)
    args = parser.parse_args()

    args.output_shards.mkdir(parents=True, exist_ok=True)
    for old in args.output_shards.glob("part-*.jsonl"):
        old.unlink()

    kept = removed = part = 0
    rows: list[str] = []
    for shard in sorted(args.input_shards.glob("part-*.jsonl")):
        with shard.open("r", encoding="utf-8") as reader:
            for line in reader:
                line = line.rstrip("\n")
                if not line:
                    continue
                example = json.loads(line)
                if belongs_to_dataset(example, args.remove_dataset):
                    removed += 1
                    continue
                rows.append(json.dumps(example, ensure_ascii=False))
                kept += 1
                if len(rows) >= args.max_lines:
                    dump(args.output_shards, part, rows)
                    part += 1
                    rows = []

    dump(args.output_shards, part, rows)
    print(f"Done. kept={kept} removed={removed} dataset={args.remove_dataset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
