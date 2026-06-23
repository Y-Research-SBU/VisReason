#!/usr/bin/env python3
"""Convert Visual-CoT ShareGPT shards to InternVL SFT JSONL.

Input rows are expected to look like the current LLaMA-Factory shards:
{"messages": [{"role": "user", "content": "<image> ..."}, ...], "images": [...]}

Output rows follow the InternVL chat format:
{"id": "...", "image": [...], "conversations": [{"from": "human", "value": ...}, ...]}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


ROLE_MAP = {
    "user": "human",
    "assistant": "gpt",
}


def iter_input_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.suffix.lower() in {".jsonl", ".json"})
        if files:
            return files
    raise FileNotFoundError(f"No .json or .jsonl files found under {path}")


def iter_records(path: Path) -> Iterable[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    for item in data:
        yield item


def strip_system_prefix(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """InternVL's public format has human/gpt turns only.

    The current dataset uses a fixed system message that mostly defines the crop
    tool protocol. Keeping the actual user prompt and assistant outputs preserves
    the training behavior while matching InternVL's loader.
    """
    return [msg for msg in messages if msg.get("role") != "system"]


def validate_image_placeholders(conversations: list[dict[str, str]], images: list[str], source: str) -> None:
    count = sum(turn["value"].count("<image>") for turn in conversations)
    if count != len(images):
        raise ValueError(
            f"{source}: found {count} <image> placeholders but {len(images)} image paths. "
            "InternVL requires these counts to match."
        )


def convert_record(item: dict[str, Any], idx: int, source: str, keep_system: bool) -> dict[str, Any]:
    raw_messages = item.get("messages")
    if not isinstance(raw_messages, list):
        raise ValueError(f"{source}: missing list field 'messages'")

    messages = raw_messages if keep_system else strip_system_prefix(raw_messages)
    conversations: list[dict[str, str]] = []
    for msg in messages:
        role = msg.get("role")
        if role == "system":
            # Optional compatibility path. InternVL does not have a system role,
            # so fold it into a human turn only if the caller explicitly asks.
            mapped_role = "human"
        else:
            mapped_role = ROLE_MAP.get(role)
        if mapped_role is None:
            raise ValueError(f"{source}: unsupported role {role!r}")

        content = msg.get("content")
        if not isinstance(content, str):
            raise ValueError(f"{source}: message content must be a string")
        conversations.append({"from": mapped_role, "value": content})

    images = item.get("images", [])
    if isinstance(images, str):
        image_field: str | list[str] = images
        image_list = [images]
    elif isinstance(images, list):
        image_list = [str(path) for path in images]
        image_field = image_list[0] if len(image_list) == 1 else image_list
    else:
        raise ValueError(f"{source}: field 'images' must be a string or list")

    validate_image_placeholders(conversations, image_list, source)

    output: dict[str, Any] = {
        "id": item.get("id", f"vcot-{idx:08d}"),
        "image": image_field,
        "conversations": conversations,
    }
    if "width" in item:
        output["width"] = item["width"]
    if "height" in item:
        output["height"] = item["height"]
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path, help="Input shard file or directory.")
    parser.add_argument("--output", required=True, type=Path, help="Output InternVL JSONL path.")
    parser.add_argument(
        "--meta-output",
        type=Path,
        default=None,
        help="Optional InternVL meta JSON path to write next to the JSONL.",
    )
    parser.add_argument("--dataset-name", default="visual_cot_refine", help="Dataset key in the meta JSON.")
    parser.add_argument(
        "--root",
        default="/",
        help="Image root for InternVL. Use '/' when image paths are absolute.",
    )
    parser.add_argument("--max-dynamic-patch", type=int, default=6)
    parser.add_argument("--repeat-time", type=int, default=1)
    parser.add_argument("--keep-system", action="store_true", help="Fold system prompts into human turns.")
    args = parser.parse_args()

    files = iter_input_files(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with args.output.open("w", encoding="utf-8") as out:
        for file in files:
            for item in iter_records(file):
                source = f"{file}:{count + 1}"
                converted = convert_record(item, count, source, args.keep_system)
                out.write(json.dumps(converted, ensure_ascii=False) + "\n")
                count += 1

    if args.meta_output:
        args.meta_output.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            args.dataset_name: {
                "root": args.root,
                "annotation": str(args.output),
                "data_augment": False,
                "max_dynamic_patch": args.max_dynamic_patch,
                "repeat_time": args.repeat_time,
                "length": count,
            }
        }
        args.meta_output.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps({"output": str(args.output), "count": count}, ensure_ascii=False))


if __name__ == "__main__":
    main()
