#!/usr/bin/env python3
"""Modal entrypoint for InternVL2.5-8B LoRA SFT on the Visual-CoT shards.

Run locally with:
    modal run training/modal_train_internvl.py

Useful overrides:
    MODAL_GPU="H200:5"
    MODEL_DIR="/mnt/visreason/Exp/Model/InternVL2_5-8B-SFT-shards-1epoch-lora"
    DATASET_SHARDS_NAME="shards_all"
    NUM_EPOCHS="1"
    PER_DEVICE_BATCH_SIZE="2"
    TOTAL_BATCH_SIZE="15"
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import modal


GPU = os.environ.get("MODAL_GPU", "H200:5")
CPU = int(os.environ.get("MODAL_CPU", "64"))
MEMORY = int(os.environ.get("MODAL_MEMORY", "262144"))
MODEL_DIR = os.environ.get("MODEL_DIR", "/mnt/visreason/Exp/Model/InternVL2_5-8B-SFT-shards-1epoch-lora")
HF_MODEL_ID = os.environ.get("HF_MODEL_ID", "OpenGVLab/InternVL2_5-8B")
ALLOW_HF_MODEL_FALLBACK = os.environ.get("ALLOW_HF_MODEL_FALLBACK", "0").lower() in {"1", "true", "yes"}
DATASET_SHARDS_NAME = os.environ.get("DATASET_SHARDS_NAME", "shards_all")
OUTPUT_NAME = os.environ.get("OUTPUT_NAME", "InternVL2_5-8B-SFT-shards-all-phase2-lora")
RUN_NAME = os.environ.get("RUN_NAME", "internvl2_5-8b-vcot-shards-all-phase2-lora")
NUM_EPOCHS = os.environ.get("NUM_EPOCHS", "1")
PER_DEVICE_BATCH_SIZE = int(os.environ.get("PER_DEVICE_BATCH_SIZE", "3"))
TOTAL_BATCH_SIZE = int(os.environ.get("TOTAL_BATCH_SIZE", "15"))
LEARNING_RATE = os.environ.get("LEARNING_RATE", "4e-5")
LORA_RANK = int(os.environ.get("LORA_RANK", "16"))
MAX_DYNAMIC_PATCH = int(os.environ.get("MAX_DYNAMIC_PATCH", "6"))
SAVE_STEPS = os.environ.get("SAVE_STEPS", "200")
SAVE_TOTAL_LIMIT = os.environ.get("SAVE_TOTAL_LIMIT", "3")
DETACH_TRAIN = os.environ.get("DETACH_TRAIN", "0").lower() in {"1", "true", "yes"}
MATERIALIZE_IMAGES = os.environ.get("MATERIALIZE_IMAGES", "1").lower() not in {"0", "false", "no"}
IMAGE_PREPROCESS_WORKERS = int(os.environ.get("IMAGE_PREPROCESS_WORKERS", "48"))
IMAGE_PREPROCESS_MAX_PIXELS = int(os.environ.get("IMAGE_PREPROCESS_MAX_PIXELS", "1048576"))
IMAGE_PREPROCESS_QUALITY = int(os.environ.get("IMAGE_PREPROCESS_QUALITY", "92"))
DATALOADER_NUM_WORKERS = os.environ.get("DATALOADER_NUM_WORKERS", "8")

OUTPUT_DIR = f"/mnt/visreason/Exp/Model/{OUTPUT_NAME}"
LOG_DIR = "/mnt/visreason/Exp/logs"
INTERNVL_DATA_ROOT = "/mnt/visreason/cache/internvl_datasets"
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
LOCAL_FLASH_ATTN = f"{LOCAL_SITE_PACKAGES}/flash_attn"
LOCAL_FLASH_ATTN_DIST = f"{LOCAL_SITE_PACKAGES}/flash_attn-2.5.8.dist-info"
LOCAL_FLASH_ATTN_SO = f"{LOCAL_SITE_PACKAGES}/flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.10")
    .apt_install("git", "build-essential", "ninja-build", "libgl1", "libglib2.0-0")
    .run_commands(
        "python -m pip install --upgrade pip wheel setuptools",
        "pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128",
        "pip install 'accelerate<1' bitsandbytes==0.47.0 datasets==3.2.0 decord deepspeed==0.16.9 einops==0.6.1 einops-exts==0.0.4 huggingface_hub imageio numpy==1.26.4 opencv-python-headless orjson peft==0.10.0 pycocoevalcap pyyaml 'scikit-learn>=1.2.2' scipy sentencepiece==0.1.99 shortuuid tensorboardX termcolor timm==0.9.12 tokenizers==0.15.1 tqdm transformers==4.37.2 yacs pillow==11.3.0",
        "git clone --depth 1 https://github.com/OpenGVLab/InternVL.git /opt/InternVL",
        "cd /opt/InternVL/internvl_chat && pip install -e . --no-deps",
    )
    .add_local_dir(LOCAL_FLASH_ATTN, "/tmp/local_flash_attn/flash_attn", copy=True)
    .add_local_dir(LOCAL_FLASH_ATTN_DIST, "/tmp/local_flash_attn/flash_attn-2.5.8.dist-info", copy=True)
    .add_local_file(LOCAL_FLASH_ATTN_SO, "/tmp/local_flash_attn/flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so", copy=True)
    .run_commands(
        "python -c \"import pathlib, shutil, site; sp=pathlib.Path(site.getsitepackages()[0]); shutil.rmtree(sp/'flash_attn', ignore_errors=True); [shutil.rmtree(p, ignore_errors=True) for p in sp.glob('flash_attn-*.dist-info')]; shutil.copytree('/tmp/local_flash_attn/flash_attn', sp/'flash_attn'); shutil.copytree('/tmp/local_flash_attn/flash_attn-2.5.8.dist-info', sp/'flash_attn-2.5.8.dist-info'); shutil.copy2('/tmp/local_flash_attn/flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so', sp/'flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so')\"",
        "python -c \"from flash_attn.flash_attn_interface import flash_attn_varlen_func; import flash_attn, datasets; print('flash_attn', flash_attn.__version__); print('datasets', datasets.__version__)\"",
    )
)

app = modal.App("visreason-internvl2-5-8b-lora", image=image)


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
    Path(ORIG_IMAGE_ROOT).mkdir(parents=True, exist_ok=True)
    Path(CROP_ROOT).mkdir(parents=True, exist_ok=True)

    for name in ["gqa", "openimages"]:
        _force_symlink(
            f"/mnt/visreason/Dataset/cot_images_tar_split/cot_image_data/{name}",
            f"{ORIG_IMAGE_ROOT}/{name}",
        )
    for name in [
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
    ]:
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

    _force_symlink(
        "/mnt/visreason/Dataset/dataset-refine",
        "/path/to/visreason/Exp/dataset-refine",
    )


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
        with Image.open(src) as image_obj:
            width, height = image_obj.size
            if width * height <= max_pixels:
                return src, src, "unchanged"

            scale = math.sqrt(max_pixels / float(width * height))
            new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            image_obj.thumbnail(new_size, Image.Resampling.LANCZOS)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if image_obj.mode not in {"RGB", "L"}:
                image_obj = image_obj.convert("RGB")
            save_kwargs: dict[str, Any] = {}
            if dst.suffix.lower() in {".jpg", ".jpeg"}:
                save_kwargs.update({"quality": quality, "optimize": True})
                if image_obj.mode != "RGB":
                    image_obj = image_obj.convert("RGB")
            image_obj.save(dst, **save_kwargs)
            return src, str(dst), f"resized:{width}x{height}->{image_obj.size[0]}x{image_obj.size[1]}"
    except Exception as exc:
        return src, src, f"error:{type(exc).__name__}:{exc}"


def materialize_dataset(dataset_shards_name: str, output_name: str) -> str:
    source = _dataset_source_path(dataset_shards_name)
    files = _iter_jsonl_files(source)
    target = Path(PREPROCESSED_DATASET_ROOT) / output_name / source.name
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
        print(f"Materializing {len(image_paths)} unique images with {worker_count} workers", flush=True)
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
    errors = [f"{src}: {status}" for src, _, status in results if status.startswith("error:")]
    print(f"Image materialization complete: {len(replacements)} replacements, {len(errors)} errors", flush=True)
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


def _iter_records(file: Path):
    if file.suffix.lower() == ".jsonl":
        with file.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
        return
    data = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in {file}")
    yield from data


def convert_to_internvl(dataset_source: str, output_name: str) -> str:
    source = Path(dataset_source)
    files = _iter_jsonl_files(source)
    out_dir = Path(INTERNVL_DATA_ROOT) / output_name
    out_dir.mkdir(parents=True, exist_ok=True)
    annotation = out_dir / "train.jsonl"
    meta_path = out_dir / "meta.json"

    count = 0
    with annotation.open("w", encoding="utf-8") as out:
        for file in files:
            for item in _iter_records(file):
                messages = [msg for msg in item["messages"] if msg.get("role") != "system"]
                conversations = []
                for msg in messages:
                    role = msg.get("role")
                    if role == "user":
                        from_role = "human"
                    elif role == "assistant":
                        from_role = "gpt"
                    else:
                        raise ValueError(f"Unsupported role {role!r} in {file}")
                    conversations.append({"from": from_role, "value": msg["content"]})

                images = item.get("images") or []
                if isinstance(images, str):
                    image_list = [images]
                    image_field: str | list[str] = images
                else:
                    image_list = [str(path) for path in images]
                    image_field = image_list[0] if len(image_list) == 1 else image_list
                placeholder_count = sum(turn["value"].count("<image>") for turn in conversations)
                if placeholder_count != len(image_list):
                    raise ValueError(
                        f"{file}: sample {count} has {placeholder_count} <image> placeholders "
                        f"but {len(image_list)} images"
                    )

                out.write(
                    json.dumps(
                        {
                            "id": item.get("id", f"vcot-{count:08d}"),
                            "image": image_field,
                            "conversations": conversations,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                count += 1

    meta = {
        "visual_cot_refine": {
            "root": "/",
            "annotation": str(annotation),
            "data_augment": False,
            "max_dynamic_patch": MAX_DYNAMIC_PATCH,
            "repeat_time": 1,
            "length": count,
        }
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote InternVL data: {annotation} ({count} samples)", flush=True)
    return str(meta_path)


def write_deepspeed_config() -> str:
    path = Path(INTERNVL_DATA_ROOT) / "zero_stage1_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "zero_optimization": {
            "stage": 1,
            "allgather_partitions": True,
            "allgather_bucket_size": 1e9,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 1e9,
            "contiguous_gradients": True,
        },
        "fp16": {
            "enabled": "auto",
            "auto_cast": True,
            "loss_scale": 0,
            "initial_scale_power": 32,
            "loss_scale_window": 1000,
            "hysteresis": 2,
            "min_loss_scale": 1,
        },
        "bf16": {"enabled": "auto"},
        "optimizer": {
            "type": "AdamW",
            "params": {"lr": "auto", "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": "auto"},
        },
        "gradient_accumulation_steps": "auto",
        "gradient_clipping": "auto",
        "steps_per_print": 2000,
        "train_batch_size": "auto",
        "train_micro_batch_size_per_gpu": "auto",
        "wall_clock_breakdown": True,
    }
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return str(path)


def _gpu_count() -> int:
    raw = str(GPU)
    if ":" in raw:
        try:
            return int(raw.rsplit(":", 1)[1])
        except ValueError:
            return 1
    return int(os.environ.get("GPUS", "1"))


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
    num_epochs: str = NUM_EPOCHS,
    per_device_batch_size: int = PER_DEVICE_BATCH_SIZE,
    total_batch_size: int = TOTAL_BATCH_SIZE,
):
    prepare_paths()
    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
    output_dir = f"/mnt/visreason/Exp/Model/{output_name}"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    dataset_source = str(_dataset_source_path(dataset_shards_name))
    if MATERIALIZE_IMAGES:
        dataset_source = materialize_dataset(dataset_shards_name, output_name)
        vol_visreason.commit()
    meta_path = convert_to_internvl(dataset_source, output_name)
    ds_config = write_deepspeed_config()

    gpus = _gpu_count()
    grad_accum = max(1, total_batch_size // max(1, per_device_batch_size * gpus))
    if Path(MODEL_DIR).exists():
        model_path = MODEL_DIR
    elif ALLOW_HF_MODEL_FALLBACK:
        model_path = HF_MODEL_ID
    else:
        raise FileNotFoundError(
            f"MODEL_DIR does not exist: {MODEL_DIR}. Refusing to fall back to {HF_MODEL_ID}; "
            "set ALLOW_HF_MODEL_FALLBACK=1 only if you intentionally want to train from base."
        )

    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": f"/opt/InternVL/internvl_chat:{env.get('PYTHONPATH', '')}",
            "HF_HOME": "/mnt/visreason/cache/huggingface",
            "HF_DATASETS_CACHE": "/mnt/visreason/cache/huggingface",
            "TOKENIZERS_PARALLELISM": "true",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "34229",
            "LAUNCHER": "pytorch",
            "TF_CPP_MIN_LOG_LEVEL": "3",
            "NCCL_DEBUG": "WARN",
            "NCCL_IB_DISABLE": "1",
            "NCCL_P2P_LEVEL": "NVL",
            "NCCL_NVLS_ENABLE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,max_split_size_mb:128",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        }
    )

    cmd = [
        "torchrun",
        "--nnodes=1",
        "--node_rank=0",
        "--master_addr=127.0.0.1",
        f"--nproc_per_node={gpus}",
        "--master_port=34229",
        "/opt/InternVL/internvl_chat/internvl/train/internvl_chat_finetune.py",
        "--model_name_or_path",
        model_path,
        "--conv_style",
        "internvl2_5",
        "--use_fast_tokenizer",
        "False",
        "--output_dir",
        output_dir,
        "--meta_path",
        meta_path,
        "--overwrite_output_dir",
        "True",
        "--force_image_size",
        "448",
        "--max_dynamic_patch",
        str(MAX_DYNAMIC_PATCH),
        "--down_sample_ratio",
        "0.5",
        "--drop_path_rate",
        "0.0",
        "--freeze_llm",
        "True",
        "--freeze_mlp",
        "True",
        "--freeze_backbone",
        "True",
        "--use_llm_lora",
        str(LORA_RANK),
        "--vision_select_layer",
        "-1",
        "--dataloader_num_workers",
        str(DATALOADER_NUM_WORKERS),
        "--bf16",
        "True",
        "--num_train_epochs",
        str(num_epochs),
        "--per_device_train_batch_size",
        str(per_device_batch_size),
        "--gradient_accumulation_steps",
        str(grad_accum),
        "--evaluation_strategy",
        "no",
        "--save_strategy",
        "steps",
        "--save_steps",
        str(SAVE_STEPS),
        "--save_total_limit",
        str(SAVE_TOTAL_LIMIT),
        "--learning_rate",
        str(LEARNING_RATE),
        "--weight_decay",
        "0.05",
        "--warmup_ratio",
        "0.03",
        "--lr_scheduler_type",
        "cosine",
        "--logging_steps",
        "1",
        "--max_seq_length",
        "8192",
        "--do_train",
        "True",
        "--grad_checkpoint",
        "True",
        "--group_by_length",
        "True",
        "--dynamic_image_size",
        "True",
        "--use_thumbnail",
        "True",
        "--ps_version",
        "v2",
        "--deepspeed",
        ds_config,
        "--report_to",
        "tensorboard",
        "--run_name",
        RUN_NAME,
    ]

    log_file = f"{LOG_DIR}/{output_name}.log"
    print("Running:", " ".join(cmd), flush=True)
    print("Log:", log_file, flush=True)
    with open(log_file, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd,
            cwd="/opt/InternVL/internvl_chat",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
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
    return {"output_dir": output_dir, "log_file": log_file, "meta_path": meta_path}


@app.local_entrypoint()
def main():
    kwargs = {
        "dataset_shards_name": DATASET_SHARDS_NAME,
        "output_name": OUTPUT_NAME,
        "num_epochs": NUM_EPOCHS,
        "per_device_batch_size": PER_DEVICE_BATCH_SIZE,
        "total_batch_size": TOTAL_BATCH_SIZE,
    }
    if DETACH_TRAIN:
        call = train.spawn(**kwargs)
        print({"spawned_call": repr(call)})
    else:
        print(train.remote(**kwargs))
