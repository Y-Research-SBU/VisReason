#!/bin/bash
# Launch LoRA SFT with LLaMA-Factory.
#   Usage: bash training/launch_sft.sh [CONFIG_YAML]
#   Default config: training/configs/qwen2_5_vl_lora_sft.yaml
#   For the VisReason-Pro (GQA) stage, pass training/configs/qwen2_5_vl_lora_sft_pro.yaml
set -e

CONFIG="${1:-training/configs/qwen2_5_vl_lora_sft.yaml}"

# Point these at your own Hugging Face cache / log location.
export HF_HOME="${HF_HOME:-/path/to/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME}"
LOG_FOLDER="${LOG_FOLDER:-./logs}"
mkdir -p "$LOG_FOLDER"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128
export PYTORCH_ENABLE_CUDA_SDPA=1
export DISABLE_VERSION_CHECK=1
export PYTHONPATH=./src:$PYTHONPATH

# GPUs to use (edit to match your machine).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# DeepSpeed: skip JIT-building ops / CUDA checks.
export DS_BUILD_OPS=0
export DS_SKIP_CUDA_CHECK=1
export FORCE_TORCHRUN=1

# Keep BLAS / tokenizer threads from oversubscribing CPUs (give the DataLoader room).
export OPENBLAS_NUM_THREADS=12
export NUMEXPR_NUM_THREADS=12
export OMP_NUM_THREADS=12
export MKL_NUM_THREADS=12
export TOKENIZERS_PARALLELISM=false

# NCCL over NVLink (single-node; H100/H200).
export NCCL_DEBUG=WARN
export NCCL_P2P_LEVEL=NVL
export NCCL_NVLS_ENABLE=1
export NCCL_IB_DISABLE=1            # single node: don't use InfiniBand
export CUDA_DEVICE_MAX_CONNECTIONS=1
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29515

LOG_FILE="$LOG_FOLDER/train-$(basename "${CONFIG%.yaml}").log"
echo "Config: $CONFIG"
echo "Log:    $LOG_FILE"
llamafactory-cli train "$CONFIG" > "$LOG_FILE" 2>&1 &
TRAIN_PID=$!
echo "Training started with PID: $TRAIN_PID  (tail -f $LOG_FILE)"
wait
echo "Finished training."
