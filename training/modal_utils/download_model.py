#!/usr/bin/env python3
"""Download Qwen2.5-VL-7B-Instruct into the visreason Modal volume."""

from __future__ import annotations

import os
from pathlib import Path

import modal


MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_DIR = "/vol/Models/Qwen2.5-VL-7B-Instruct"

volume = modal.Volume.from_name("visreason")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install("huggingface_hub[hf_transfer]==0.30.2")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

app = modal.App("download-qwen25-vl-7b", image=image)


@app.function(volumes={"/vol": volume}, timeout=60 * 60 * 4)
def download_model():
    from huggingface_hub import snapshot_download

    target = Path(MODEL_DIR)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(target),
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    volume.commit()
    return sorted(os.listdir(target))


@app.local_entrypoint()
def main():
    files = download_model.remote()
    print(f"Downloaded {MODEL_ID} to {MODEL_DIR}")
    print(f"{len(files)} top-level entries: {files}")
