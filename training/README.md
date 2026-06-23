# Training

LoRA supervised fine-tuning of **Qwen2.5-VL-7B-Instruct** (and an **InternVL2.5-8B**
baseline) with [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). Runs either on
[Modal](https://modal.com) (the `modal_train_*.py` entrypoints) or locally (`launch_sft.sh`).

## Two-stage recipe

1. **VisReason** — LoRA SFT from the base model on the full VisReason data:
   ```bash
   bash launch_sft.sh training/configs/qwen2_5_vl_lora_sft.yaml
   ```
2. **VisReason-Pro** — continue from the stage-1 adapter on the depth-grounded GQA subset:
   ```bash
   bash launch_sft.sh training/configs/qwen2_5_vl_lora_sft_pro.yaml
   ```
3. **Merge** the adapter into the base weights for inference/release:
   ```bash
   llamafactory-cli export training/configs/merge_lora.yaml
   ```

## Files

| Path | Purpose |
|---|---|
| `modal_train_qwen2_5_vl.py` | Modal entrypoint: builds the image, materializes images, runs `llamafactory-cli train` (Qwen2.5-VL-7B LoRA). |
| `modal_train_internvl.py` | Modal entrypoint: InternVL2.5-8B LoRA SFT (ShareGPT→InternVL conversion inline). |
| `launch_sft.sh` | Local launcher (`llamafactory-cli train <config>`), with NCCL/CUDA env for single-node multi-GPU. |
| `configs/qwen2_5_vl_lora_sft.yaml` | Qwen LoRA config (rank 32, lr 1e-5, 2 epochs, ZeRO-2). |
| `configs/qwen2_5_vl_lora_sft_pro.yaml` | VisReason-Pro continuation (resumes from the stage-1 adapter). |
| `configs/merge_lora.yaml` | LoRA→base merge/export config. |
| `configs/ds_z2_offload.json` | DeepSpeed ZeRO-2 + CPU-offload config. |
| `configs/dataset_info.json` | LLaMA-Factory dataset registry (points at the `shards/` dir from data processing). |
| `modal_utils/` | Helpers to download the base model and stage data into Modal volumes, verify uploads, and mirror training logs. |

The Modal scripts assume Modal Volumes named `visreason`, `visreason-part2`, and
`visreason-crops-*`, mounted at `/mnt/visreason*`. Adjust the volume names / mount points
and the `/path/to/...` placeholders for your setup.
