#!/usr/bin/env python3
"""Modal training entrypoint for the Visual-CoT baseline SFT run.

Run locally with:
    modal run training/modal_train_qwen2_5_vl.py

Optional environment overrides:
    MODAL_GPU="H100:1"
    RUN_NAME="cof-sft-7b-32rank-lora-shards-wo-cub-1epoch"
    NUM_EPOCHS="1.0"
    PER_DEVICE_BATCH_SIZE="3"
    GRAD_ACCUM_STEPS="4"
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import textwrap
import time
from pathlib import Path
from typing import Any

import modal


GPU = os.environ.get("MODAL_GPU", "H200:4")
CPU = int(os.environ.get("MODAL_CPU", "64"))
MEMORY = int(os.environ.get("MODAL_MEMORY", "262144"))
RUN_NAME = os.environ.get("RUN_NAME", "cof-sft-7b-32rank-lora-shards-wo-cub-1epoch")
NUM_EPOCHS = os.environ.get("NUM_EPOCHS", "1.0")
PER_DEVICE_BATCH_SIZE = os.environ.get("PER_DEVICE_BATCH_SIZE", "3")
GRAD_ACCUM_STEPS = os.environ.get("GRAD_ACCUM_STEPS", "4")
DATASET_SHARDS_NAME = os.environ.get("DATASET_SHARDS_NAME", "shards_wo_cub")
OUTPUT_NAME = os.environ.get("OUTPUT_NAME", "Qwen2.5-VL-7B-SFT-shards-wo-cub-1epoch")
DETACH_TRAIN = os.environ.get("DETACH_TRAIN", "0").lower() in {"1", "true", "yes"}
FLASH_ATTN = os.environ.get("FLASH_ATTN", "fa2")
PREPROCESSING_NUM_WORKERS = os.environ.get("PREPROCESSING_NUM_WORKERS", "32")
DATALOADER_NUM_WORKERS = os.environ.get("DATALOADER_NUM_WORKERS", "8")
MATERIALIZE_IMAGES = os.environ.get("MATERIALIZE_IMAGES", "1").lower() not in {"0", "false", "no"}
IMAGE_PREPROCESS_WORKERS = int(os.environ.get("IMAGE_PREPROCESS_WORKERS", "96"))
IMAGE_PREPROCESS_MAX_PIXELS = int(os.environ.get("IMAGE_PREPROCESS_MAX_PIXELS", "262144"))
IMAGE_PREPROCESS_QUALITY = int(os.environ.get("IMAGE_PREPROCESS_QUALITY", "92"))

MODEL_DIR = "/mnt/visreason/Models/Qwen2.5-VL-7B-Instruct"
OUTPUT_DIR = f"/mnt/visreason/Exp/Model/{OUTPUT_NAME}"
LOG_DIR = "/mnt/visreason/Exp/logs"
CONFIG_DIR = "/root/visreason_configs"
PREPROCESSED_DATASET_ROOT = "/mnt/visreason/cache/preprocessed_datasets"
PREPROCESSED_IMAGE_ROOT = "/mnt/visreason/cache/preprocessed_images"

ORIG_IMAGE_ROOT = (
    "/path/to/hf_cache/hub/"
    "datasets--deepcs233--Visual-CoT/cot_images_tar_split/cot_image_data"
)
CROP_ROOT = "/path/to/visreason/Exp/Cropped_imgs"

vol_visreason = modal.Volume.from_name("visreason")
vol_visreason_part2 = modal.Volume.from_name("visreason-part2")
vol_crops_gqa = modal.Volume.from_name("visreason-crops-gqa")
vol_crops_a = modal.Volume.from_name("visreason-crops-a")
vol_crops_b = modal.Volume.from_name("visreason-crops-b")

LOCAL_SITE_PACKAGES = "/path/to/Cache/conda/envs/llamafactory/lib/python3.10/site-packages"
LOCAL_LLAMAFACTORY = f"{LOCAL_SITE_PACKAGES}/llamafactory"
LOCAL_LLAMAFACTORY_DIST = f"{LOCAL_SITE_PACKAGES}/llamafactory-0.9.3.dev0.dist-info"
LOCAL_FLASH_ATTN = f"{LOCAL_SITE_PACKAGES}/flash_attn"
LOCAL_FLASH_ATTN_DIST = f"{LOCAL_SITE_PACKAGES}/flash_attn-2.5.8.dist-info"
LOCAL_FLASH_ATTN_SO = f"{LOCAL_SITE_PACKAGES}/flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.10")
    .apt_install("git", "build-essential", "ninja-build")
    .run_commands(
        "python -m pip install --upgrade pip wheel setuptools",
        "pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128",
        "pip install transformers==4.49.0 datasets==3.2.0 accelerate==1.2.1 peft==0.12.0 trl==0.9.6 deepspeed==0.16.9 bitsandbytes==0.47.0 tokenizers==0.21.4 huggingface-hub==0.34.4 safetensors==0.5.3 sentencepiece==0.2.1 protobuf==6.32.0 numpy==1.26.4 pillow==11.3.0 einops==0.8.1 av==15.0.0",
        "pip install llamafactory==0.9.3",
    )
    .add_local_dir(LOCAL_LLAMAFACTORY, "/tmp/local_llamafactory/llamafactory", copy=True)
    .add_local_dir(LOCAL_LLAMAFACTORY_DIST, "/tmp/local_llamafactory/llamafactory-0.9.3.dev0.dist-info", copy=True)
    .add_local_dir(LOCAL_FLASH_ATTN, "/tmp/local_flash_attn/flash_attn", copy=True)
    .add_local_dir(LOCAL_FLASH_ATTN_DIST, "/tmp/local_flash_attn/flash_attn-2.5.8.dist-info", copy=True)
    .add_local_file(LOCAL_FLASH_ATTN_SO, "/tmp/local_flash_attn/flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so", copy=True)
    .run_commands(
        "python -c \"import pathlib, shutil, site; sp=pathlib.Path(site.getsitepackages()[0]); shutil.rmtree(sp/'llamafactory', ignore_errors=True); [shutil.rmtree(p, ignore_errors=True) for p in sp.glob('llamafactory-*.dist-info')]; shutil.copytree('/tmp/local_llamafactory/llamafactory', sp/'llamafactory'); shutil.copytree('/tmp/local_llamafactory/llamafactory-0.9.3.dev0.dist-info', sp/'llamafactory-0.9.3.dev0.dist-info')\"",
        "python -c \"import pathlib, shutil, site; sp=pathlib.Path(site.getsitepackages()[0]); shutil.rmtree(sp/'flash_attn', ignore_errors=True); [shutil.rmtree(p, ignore_errors=True) for p in sp.glob('flash_attn-*.dist-info')]; shutil.copytree('/tmp/local_flash_attn/flash_attn', sp/'flash_attn'); shutil.copytree('/tmp/local_flash_attn/flash_attn-2.5.8.dist-info', sp/'flash_attn-2.5.8.dist-info'); shutil.copy2('/tmp/local_flash_attn/flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so', sp/'flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so')\"",
        "python -c \"import pathlib, site; p=pathlib.Path(site.getsitepackages()[0])/'flash_attn/layers/rotary.py'; s=p.read_text(); old='    return ApplyRotaryEmb.apply(\\n        x, cos, sin, interleaved, inplace, seqlen_offsets, cu_seqlens, max_seqlen\\n    )\\n'; new='    if cos.dtype != x.dtype:\\n        cos = cos.to(dtype=x.dtype)\\n    if sin.dtype != x.dtype:\\n        sin = sin.to(dtype=x.dtype)\\n' + old; assert old in s; p.write_text(s.replace(old, new, 1))\"",
        "python -c \"import llamafactory; print('llamafactory', llamafactory.__version__)\"",
        "python -c \"import flash_attn; print('flash_attn', flash_attn.__version__)\"",
    )
)

app = modal.App("visreason-sft-baseline-two-epochs", image=image)


def _force_symlink(src: str, dst: str) -> None:
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists() or dst_path.is_symlink():
        if dst_path.is_symlink() or dst_path.is_file():
            dst_path.unlink()
        else:
            raise RuntimeError(f"Refusing to replace non-symlink directory: {dst}")
    dst_path.symlink_to(src)


def prepare_paths() -> None:
    """Recreate absolute paths embedded in the jsonl shards via symlinks."""
    Path(ORIG_IMAGE_ROOT).mkdir(parents=True, exist_ok=True)
    Path(CROP_ROOT).mkdir(parents=True, exist_ok=True)

    orig_visreason = ["gqa", "openimages"]
    orig_part2 = [
        "cub",
        "docvqa",
        "dude",
        "emotic",
        "flickr30k",
        "infographicsvqa",
        "sroie",
        "textvqa",
        "v7w",
        "visual7w",
        "vizwiz",
        "vsr",
    ]
    for name in orig_visreason:
        _force_symlink(
            f"/mnt/visreason/Dataset/cot_images_tar_split/cot_image_data/{name}",
            f"{ORIG_IMAGE_ROOT}/{name}",
        )
    for name in orig_part2:
        _force_symlink(
            f"/mnt/visreason_part2/Dataset/cot_images_tar_split/cot_image_data/{name}",
            f"{ORIG_IMAGE_ROOT}/{name}",
        )

    crop_map = {
        "visreason_crops_gqa": ["gqa", "textvqa", "cub", "sroie", "vsr"],
        "visreason_crops_a": ["flickr30k", "docvqa", "visual7w"],
        "visreason_crops_b": ["openimages", "textcap", "dude"],
    }
    for mount_name, names in crop_map.items():
        for name in names:
            _force_symlink(
                f"/mnt/{mount_name}/Dataset/Cropped_imgs/{name}",
                f"{CROP_ROOT}/{name}",
            )

    # Preserve the old dataset-refine absolute path for tools that inspect it.
    _force_symlink(
        "/mnt/visreason/Dataset/dataset-refine",
        "/path/to/visreason/Exp/dataset-refine",
    )


def write_configs(
    dataset_shards_name: str,
    output_dir: str,
    run_name: str,
    num_epochs: str,
    per_device_batch_size: str,
    grad_accum_steps: str,
    flash_attn: str,
    preprocessing_num_workers: str,
    dataloader_num_workers: str,
) -> str:
    config_dir = Path(CONFIG_DIR)
    config_dir.mkdir(parents=True, exist_ok=True)

    dataset_info = {
        "baseline": {
            "file_name": dataset_shards_name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "system_tag": "system",
                "user_tag": "user",
                "assistant_tag": "assistant",
            },
        }
    }
    (config_dir / "dataset_info.json").write_text(json.dumps(dataset_info, indent=2), encoding="utf-8")

    ds_config = {
        "train_batch_size": "auto",
        "train_micro_batch_size_per_gpu": "auto",
        "gradient_accumulation_steps": "auto",
        "gradient_clipping": "auto",
        "zero_allow_untested_optimizer": True,
        "fp16": {
            "enabled": "auto",
            "loss_scale": 0,
            "loss_scale_window": 1000,
            "initial_scale_power": 16,
            "hysteresis": 2,
            "min_loss_scale": 1,
        },
        "bf16": {"enabled": "auto"},
        "zero_optimization": {
            "stage": 2,
            "offload_optimizer": {"device": "none"},
            "offload_param": {"device": "none"},
            "allgather_partitions": True,
            "allgather_bucket_size": 5e8,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 5e8,
            "contiguous_gradients": True,
            "round_robin_gradients": True,
        },
    }
    (config_dir / "ds_z2_offload_config.json").write_text(json.dumps(ds_config, indent=2), encoding="utf-8")

    train_yaml = textwrap.dedent(
        f"""
        model_name_or_path: {MODEL_DIR}
        trust_remote_code: true
        flash_attn: {flash_attn}
        use_cache: false
        image_max_pixels: 262144
        image_min_pixels: 12544
        deepspeed: {CONFIG_DIR}/ds_z2_offload_config.json

        stage: sft
        do_train: true
        finetuning_type: lora
        lora_rank: 32
        lora_target: all
        freeze_vision_tower: true
        freeze_multi_modal_projector: false
        freeze_language_model: false

        dataset: baseline
        dataset_dir: {CONFIG_DIR}
        template: qwen2_vl
        cutoff_len: 8192
        overwrite_cache: true
        preprocessing_num_workers: {preprocessing_num_workers}
        dataloader_num_workers: {dataloader_num_workers}
        dataloader_pin_memory: true
        dataloader_prefetch_factor: 4
        dataloader_persistent_workers: true

        output_dir: {output_dir}
        logging_steps: 10
        report_to: none
        plot_loss: true
        overwrite_output_dir: true
        save_only_model: true
        save_strategy: steps
        save_steps: 50
        run_name: {run_name}
        save_safetensors: true
        save_total_limit: 3

        log_level: info
        logging_first_step: true
        logging_nan_inf_filter: true

        per_device_train_batch_size: {per_device_batch_size}
        gradient_accumulation_steps: {grad_accum_steps}
        optim: adamw_torch_fused
        learning_rate: 1.0e-5
        num_train_epochs: {num_epochs}
        lr_scheduler_type: cosine
        warmup_ratio: 0.01
        bf16: true
        ddp_find_unused_parameters: false
        ddp_bucket_cap_mb: 256
        ddp_timeout: 180000000
        gradient_checkpointing: true
        gradient_checkpointing_kwargs: '{{"use_reentrant": false}}'
        group_by_length: true
        packing: true
        remove_unused_columns: false
        max_grad_norm: 1.0
        dataloader_drop_last: true
        """
    ).strip()
    train_config = str(config_dir / "sft_lora-7b-baseline-two-epochs-modal.yaml")
    Path(train_config).write_text(train_yaml + "\n", encoding="utf-8")
    return train_config


def _dataset_source_path(dataset_shards_name: str) -> Path:
    path = Path(dataset_shards_name)
    if path.is_absolute():
        return path
    return Path("/mnt/visreason/Dataset/dataset-refine") / dataset_shards_name


def _iter_jsonl_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.suffix.lower() in {".jsonl", ".json"})
        if files:
            return files
    raise FileNotFoundError(f"No json/jsonl shard files found under {path}")


def _safe_cache_name(image_path: str) -> Path:
    import hashlib

    digest = hashlib.sha1(image_path.encode("utf-8")).hexdigest()
    suffix = Path(image_path).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        suffix = ".jpg"
    return Path(digest[:2]) / f"{digest}{suffix}"


def _resize_one_image(args: tuple[str, str, int, int]) -> tuple[str, str, str]:
    src, cache_root, max_pixels, quality = args
    dst = Path(cache_root) / _safe_cache_name(src)
    try:
        if dst.exists():
            return src, str(dst), "cached"

        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        with Image.open(src) as image:
            width, height = image.size
            if width * height <= max_pixels:
                return src, src, "unchanged"

            scale = math.sqrt(max_pixels / float(width * height))
            new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            image.thumbnail(new_size, Image.Resampling.LANCZOS)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if image.mode not in {"RGB", "L"}:
                image = image.convert("RGB")
            save_kwargs: dict[str, Any] = {}
            if dst.suffix.lower() in {".jpg", ".jpeg"}:
                save_kwargs.update({"quality": quality, "optimize": True})
                if image.mode != "RGB":
                    image = image.convert("RGB")
            image.save(dst, **save_kwargs)
            return src, str(dst), f"resized:{width}x{height}->{image.size[0]}x{image.size[1]}"
    except Exception as exc:
        return src, src, f"error:{type(exc).__name__}:{exc}"


def materialize_dataset(dataset_shards_name: str, output_name: str) -> str:
    """Rewrite dataset shards so pathological large images are read from a thumbnail cache."""
    source = _dataset_source_path(dataset_shards_name)
    files = _iter_jsonl_files(source)
    target = Path(PREPROCESSED_DATASET_ROOT) / output_name / f"maxpix-{IMAGE_PREPROCESS_MAX_PIXELS}" / source.name
    target.mkdir(parents=True, exist_ok=True)

    image_paths: set[str] = set()
    for file in files:
        with file.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                images = item.get("images") or []
                if isinstance(images, str):
                    images = [images]
                image_paths.update(str(path) for path in images if path)

    if image_paths:
        import multiprocessing as mp

        worker_count = min(IMAGE_PREPROCESS_WORKERS, os.cpu_count() or 1, len(image_paths))
        print(
            f"Materializing {len(image_paths)} unique images with {worker_count} workers "
            f"(max_pixels={IMAGE_PREPROCESS_MAX_PIXELS})",
            flush=True,
        )
        with mp.Pool(worker_count) as pool:
            results = list(
                pool.imap_unordered(
                    _resize_one_image,
                    (
                        (path, PREPROCESSED_IMAGE_ROOT, IMAGE_PREPROCESS_MAX_PIXELS, IMAGE_PREPROCESS_QUALITY)
                        for path in sorted(image_paths)
                    ),
                    chunksize=64,
                )
            )
    else:
        results = []

    replacements = {src: dst for src, dst, status in results if status != "unchanged" and not status.startswith("error:")}
    resized = sum(1 for _, _, status in results if status.startswith("resized:"))
    errors = [f"{src}: {status}" for src, _, status in results if status.startswith("error:")]
    print(
        f"Image materialization complete: {resized} resized, {len(replacements) - resized} cached, "
        f"{len(errors)} errors",
        flush=True,
    )
    if errors:
        print("First image materialization errors:", errors[:10], flush=True)

    for file in files:
        rel = file.relative_to(source) if source.is_dir() else Path(file.name)
        out_file = target / rel
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("r", encoding="utf-8") as src_handle, out_file.open("w", encoding="utf-8") as dst_handle:
            for line in src_handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                images = item.get("images")
                if isinstance(images, str):
                    item["images"] = replacements.get(images, images)
                elif isinstance(images, list):
                    item["images"] = [replacements.get(str(path), path) for path in images]
                dst_handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    return str(target)


@app.function(
    gpu=GPU,
    cpu=CPU,
    memory=MEMORY,
    timeout=60 * 60 * 24,
    volumes={
        "/mnt/visreason": vol_visreason,
        "/mnt/visreason_part2": vol_visreason_part2,
        "/mnt/visreason_crops_gqa": vol_crops_gqa,
        "/mnt/visreason_crops_a": vol_crops_a,
        "/mnt/visreason_crops_b": vol_crops_b,
    },
)
def train(
    dataset_shards_name: str = DATASET_SHARDS_NAME,
    output_name: str = OUTPUT_NAME,
    run_name: str = RUN_NAME,
    num_epochs: str = NUM_EPOCHS,
    per_device_batch_size: str = PER_DEVICE_BATCH_SIZE,
    grad_accum_steps: str = GRAD_ACCUM_STEPS,
):
    env = os.environ.copy()
    env.update(
        {
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,max_split_size_mb:128",
            "PYTORCH_ENABLE_CUDA_SDPA": "1",
            "HF_HOME": "/mnt/visreason/cache/huggingface",
            "HF_DATASETS_CACHE": "/mnt/visreason/cache/huggingface",
            "DISABLE_VERSION_CHECK": "1",
            "FORCE_TORCHRUN": "1",
            "DS_BUILD_OPS": "0",
            "DS_SKIP_CUDA_CHECK": "1",
            "OPENBLAS_NUM_THREADS": "12",
            "NUMEXPR_NUM_THREADS": "12",
            "OMP_NUM_THREADS": "12",
            "MKL_NUM_THREADS": "12",
            "TOKENIZERS_PARALLELISM": "false",
            "NCCL_DEBUG": "WARN",
            "NCCL_IB_DISABLE": "1",
            "NCCL_P2P_LEVEL": "NVL",
            "NCCL_NVLS_ENABLE": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "29515",
        }
    )

    output_dir = f"/mnt/visreason/Exp/Model/{output_name}"
    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    prepare_paths()
    dataset_source = str(_dataset_source_path(dataset_shards_name))
    if MATERIALIZE_IMAGES:
        dataset_source = materialize_dataset(dataset_shards_name, output_name)
        vol_visreason.commit()
    train_config = write_configs(
        dataset_shards_name=dataset_source,
        output_dir=output_dir,
        run_name=run_name,
        num_epochs=num_epochs,
        per_device_batch_size=per_device_batch_size,
        grad_accum_steps=grad_accum_steps,
        flash_attn=FLASH_ATTN,
        preprocessing_num_workers=PREPROCESSING_NUM_WORKERS,
        dataloader_num_workers=DATALOADER_NUM_WORKERS,
    )

    log_file = f"{LOG_DIR}/{output_name}.log"
    cmd = ["llamafactory-cli", "train", train_config]
    print("Running:", " ".join(cmd), flush=True)
    print("Log:", log_file, flush=True)

    with open(log_file, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        assert proc.stdout is not None
        last_log_commit = time.monotonic()
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
            now = time.monotonic()
            if now - last_log_commit >= 60:
                vol_visreason.commit()
                last_log_commit = now
        return_code = proc.wait()

    vol_visreason.commit()
    if return_code != 0:
        raise RuntimeError(f"Training failed with exit code {return_code}; see {log_file}")
    return {"output_dir": output_dir, "log_file": log_file}


@app.local_entrypoint()
def main():
    kwargs = {
        "dataset_shards_name": DATASET_SHARDS_NAME,
        "output_name": OUTPUT_NAME,
        "run_name": RUN_NAME,
        "num_epochs": NUM_EPOCHS,
        "per_device_batch_size": PER_DEVICE_BATCH_SIZE,
        "grad_accum_steps": GRAD_ACCUM_STEPS,
    }
    if DETACH_TRAIN:
        call = train.spawn(**kwargs)
        print({"spawned_call": repr(call)})
    else:
        print(train.remote(**kwargs))
