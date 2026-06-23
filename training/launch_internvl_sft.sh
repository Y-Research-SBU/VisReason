#!/bin/bash
# Local InternVL2.5-8B LoRA SFT (baseline) on the VisReason shards.
#
# Prerequisites:
#   1. Clone the InternVL repo and install it (in a dedicated env — see training/README.md):
#        git clone https://github.com/OpenGVLab/InternVL
#        cd InternVL/internvl_chat && pip install -e . --no-deps
#   2. Prepare the data with data_processing/convert_to_internvl.py, which writes the
#      InternVL SFT jsonl and a meta.json registry. Point META_PATH at that meta.json.
#
# Override any of the variables below via the environment.
set -e

INTERNVL_REPO="${INTERNVL_REPO:-/path/to/InternVL}"
MODEL="${MODEL:-OpenGVLab/InternVL2_5-8B}"
META_PATH="${META_PATH:-/path/to/internvl_meta.json}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/InternVL2_5-8B-VisReason-lora}"
DS_CONFIG="${DS_CONFIG:-training/configs/internvl_zero_stage1.json}"

GPUS="${GPUS:-1}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-3}"
GRAD_ACCUM="${GRAD_ACCUM:-5}"        # total batch = PER_DEVICE * GRAD_ACCUM * GPUS (default 3*5*1 = 15)
NUM_EPOCHS="${NUM_EPOCHS:-1}"

mkdir -p "$OUTPUT_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128
export NCCL_P2P_LEVEL=NVL
export NCCL_IB_DISABLE=1
export CUDA_DEVICE_MAX_CONNECTIONS=1

torchrun --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 \
    --nproc_per_node="$GPUS" --master_port=34229 \
    "$INTERNVL_REPO/internvl_chat/internvl/train/internvl_chat_finetune.py" \
    --model_name_or_path "$MODEL" \
    --conv_style internvl2_5 \
    --use_fast_tokenizer False \
    --output_dir "$OUTPUT_DIR" \
    --meta_path "$META_PATH" \
    --overwrite_output_dir True \
    --force_image_size 448 \
    --max_dynamic_patch 6 \
    --down_sample_ratio 0.5 \
    --drop_path_rate 0.0 \
    --freeze_llm True \
    --freeze_mlp True \
    --freeze_backbone True \
    --use_llm_lora 16 \
    --vision_select_layer -1 \
    --dataloader_num_workers 8 \
    --bf16 True \
    --num_train_epochs "$NUM_EPOCHS" \
    --per_device_train_batch_size "$PER_DEVICE_BATCH_SIZE" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --evaluation_strategy no \
    --save_strategy steps \
    --save_steps 200 \
    --save_total_limit 3 \
    --learning_rate 4e-5 \
    --weight_decay 0.05 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --max_seq_length 8192 \
    --do_train True \
    --grad_checkpoint True \
    --group_by_length True \
    --dynamic_image_size True \
    --use_thumbnail True \
    --ps_version v2 \
    --deepspeed "$DS_CONFIG" \
    --report_to tensorboard
