# Training

Local LoRA supervised fine-tuning of **Qwen2.5-VL-7B-Instruct** (our model) and an
**InternVL2.5-8B** baseline, on your own GPUs. Qwen uses
[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory); InternVL uses the upstream
[InternVL](https://github.com/OpenGVLab/InternVL) trainer.

Set up the **training** conda env first (see the top-level `README.md` → Environment;
`torch 2.8`, `transformers 4.49`, LLaMA-Factory installed). Before launching, edit
`model_name_or_path` / `output_dir` in the configs and `CUDA_VISIBLE_DEVICES` /
`HF_HOME` / `LOG_FOLDER` in `launch_sft.sh` (or pass them as env vars).

## Qwen2.5-VL — two-stage recipe

```bash
# Stage 1 — VisReason (LoRA from the base model, 2 epochs)
bash launch_sft.sh configs/qwen2_5_vl_lora_sft.yaml

# Stage 2 — VisReason-Pro (continue from the stage-1 adapter on the depth-grounded GQA subset)
bash launch_sft.sh configs/qwen2_5_vl_lora_sft_pro.yaml

# Merge the adapter into the base weights for inference / release
llamafactory-cli export configs/merge_lora.yaml
```
`launch_sft.sh` runs `llamafactory-cli train` with the single-node NCCL/CUDA env; set
`CUDA_VISIBLE_DEVICES` to use multiple GPUs.

## InternVL2.5-8B baseline

The InternVL trainer needs a **separate** env (`transformers==4.37.2`) and the InternVL repo:

```bash
conda create -n visreason-internvl python=3.10 -y && conda activate visreason-internvl
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install "accelerate<1" deepspeed==0.16.9 peft==0.10.0 timm==0.9.12 \
    tokenizers==0.15.1 transformers==4.37.2 einops einops-exts decord \
    sentencepiece==0.1.99 pillow==11.3.0 numpy==1.26.4 opencv-python-headless yacs
git clone https://github.com/OpenGVLab/InternVL
cd InternVL/internvl_chat && pip install -e . --no-deps && cd -

# Prepare InternVL-format data (writes the jsonl + meta.json):
python ../data_processing/convert_to_internvl.py   # set paths inside / via args

# Train (set INTERNVL_REPO, META_PATH, GPUS, etc. as env vars):
INTERNVL_REPO=./InternVL META_PATH=/path/to/internvl_meta.json GPUS=8 \
    bash launch_internvl_sft.sh
```

## Files

| Path | Purpose |
|---|---|
| `launch_sft.sh` | Local launcher: `llamafactory-cli train <config>` with single-node NCCL/CUDA env. |
| `launch_internvl_sft.sh` | Local launcher: `torchrun … internvl_chat_finetune.py` for the InternVL baseline. |
| `configs/qwen2_5_vl_lora_sft.yaml` | Qwen LoRA config (rank 32, lr 1e-5, 2 epochs, ZeRO-2). |
| `configs/qwen2_5_vl_lora_sft_pro.yaml` | VisReason-Pro continuation (resumes from the stage-1 adapter). |
| `configs/merge_lora.yaml` | LoRA→base merge/export config. |
| `configs/ds_z2_offload.json` | DeepSpeed ZeRO-2 + CPU-offload config (Qwen). |
| `configs/internvl_zero_stage1.json` | DeepSpeed ZeRO-1 config (InternVL). |
| `configs/dataset_info.json` | LLaMA-Factory dataset registry (points at the `shards/` dir from data processing). |
