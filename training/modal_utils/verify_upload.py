#!/usr/bin/env python3
"""Verify Visual-CoT file counts in the split Modal volumes."""

from __future__ import annotations

import modal
from modal.volume import FileEntryType


EXPECTED = {
    "visreason": {
        "gqa": 148_854,
        "openimages": 218_770,
    },
    "visreason-part2": {
        "cub": 11_788,
        "docvqa": 12_767,
        "dude": 7_171,
        "emotic": 23_189,
        "flickr30k": 31_784,
        "infographicsvqa": 5_485,
        "sroie": 1_059,
        "textvqa": 25_119,
        "v7w": 47_301,
        "visual7w": 47_301,
        "vizwiz": 31_704,
        "vsr": 6_940,
    },
}


def main() -> int:
    base = "/Dataset/cot_images_tar_split/cot_image_data"
    ok = True
    for volume_name, dirs in EXPECTED.items():
        volume = modal.Volume.from_name(volume_name)
        for dirname, expected_count in dirs.items():
            entries = volume.listdir(f"{base}/{dirname}", recursive=True)
            count = sum(1 for entry in entries if entry.type == FileEntryType.FILE)
            status = "OK" if count == expected_count else "MISMATCH"
            print(f"{volume_name} {dirname}: {count}/{expected_count} {status}", flush=True)
            ok = ok and count == expected_count
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
