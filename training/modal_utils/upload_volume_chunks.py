#!/usr/bin/env python3
"""Upload a local directory to a Modal Volume in bounded file batches."""

from __future__ import annotations

import argparse
import os
import posixpath
import sys
import time
from pathlib import Path

import modal


def iter_files(root: Path):
    for dirpath, _, filenames in os.walk(root):
        filenames.sort()
        for filename in filenames:
            local_path = Path(dirpath) / filename
            rel_path = local_path.relative_to(root)
            yield local_path, rel_path


def upload_chunk(volume, chunk, local_root: Path, remote_parent: str, force: bool, retries: int):
    remote_root = posixpath.join(remote_parent.rstrip("/"), local_root.name)
    for attempt in range(1, retries + 1):
        try:
            with volume.batch_upload(force=force) as batch:
                for local_path, rel_path in chunk:
                    remote_path = posixpath.join(remote_root, rel_path.as_posix())
                    batch.put_file(str(local_path), remote_path)
            return
        except Exception as exc:  # Modal raises transport errors for 504s.
            if attempt == retries:
                raise
            print(
                f"Chunk failed on attempt {attempt}/{retries}: {exc}. Retrying in 10s.",
                flush=True,
                file=sys.stderr,
            )
            time.sleep(10)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("volume_name")
    parser.add_argument("local_dir", type=Path)
    parser.add_argument("remote_parent")
    parser.add_argument("--chunk-size", type=int, default=10_000)
    parser.add_argument("--skip-files", type=int, default=0)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--no-force", action="store_true")
    args = parser.parse_args()

    local_dir = args.local_dir.resolve()
    if not local_dir.is_dir():
        raise SystemExit(f"Not a directory: {local_dir}")

    volume = modal.Volume.from_name(args.volume_name)
    chunk = []
    chunk_index = 0
    total = 0

    skipped = 0
    for local_path, rel_path in iter_files(local_dir):
        if skipped < args.skip_files:
            skipped += 1
            continue
        chunk.append((local_path, rel_path))
        if len(chunk) == args.chunk_size:
            start = total + 1
            total += len(chunk)
            print(
                f"Uploading {local_dir.name} chunk {chunk_index}: files {start}-{total}",
                flush=True,
            )
            upload_chunk(volume, chunk, local_dir, args.remote_parent, not args.no_force, args.retries)
            if args.sleep_seconds:
                time.sleep(args.sleep_seconds)
            chunk = []
            chunk_index += 1

    if chunk:
        start = total + 1
        total += len(chunk)
        print(
            f"Uploading {local_dir.name} chunk {chunk_index}: files {start}-{total}",
            flush=True,
        )
        upload_chunk(volume, chunk, local_dir, args.remote_parent, not args.no_force, args.retries)
        if args.sleep_seconds:
            time.sleep(args.sleep_seconds)

    print(f"Uploaded {total} files from {local_dir} to {args.volume_name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
