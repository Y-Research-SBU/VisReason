# VisReason

Code for **VisReason: A Large-Scale Dataset for Visual Chain-of-Thought Reasoning** (ECCV 2026) —
data processing, training, and evaluation for spatially-grounded, multi-round visual
Chain-of-Thought reasoning with multimodal LLMs.

| Resource | Link |
|---|---|
| 📊 Dataset | [Y-Research-Group/VisReason](https://huggingface.co/datasets/Y-Research-Group/VisReason) |
| 🤖 Model — VisReason | [Y-Research-Group/VisReason-Qwen2.5-VL-7B](https://huggingface.co/Y-Research-Group/VisReason-Qwen2.5-VL-7B) |
| 🤖 Model — VisReason-Pro | [Y-Research-Group/VisReason-Pro-Qwen2.5-VL-7B](https://huggingface.co/Y-Research-Group/VisReason-Pro-Qwen2.5-VL-7B) |

## Download (models & data)

```bash
pip install -U "huggingface_hub[cli]"

# Dataset (annotations only — see the dataset card for how to obtain the source images)
huggingface-cli download Y-Research-Group/VisReason \
    --repo-type dataset --local-dir ./data/VisReason

# Fine-tuned checkpoints (merged, ready for inference)
huggingface-cli download Y-Research-Group/VisReason-Qwen2.5-VL-7B \
    --local-dir ./models/VisReason-Qwen2.5-VL-7B
huggingface-cli download Y-Research-Group/VisReason-Pro-Qwen2.5-VL-7B \
    --local-dir ./models/VisReason-Pro-Qwen2.5-VL-7B
```

Both models are standard merged `Qwen2.5-VL-7B-Instruct` checkpoints — load them with
`transformers` (`Qwen2_5_VLForConditionalGeneration` + the Qwen2.5-VL processor) or serve
with vLLM, exactly like the base model. They produce a multi-round visual CoT: reasoning in
`<think>…</think>`, an optional `image_zoom_in_tool` call with a **ratio-based** `bbox_2d`
(`[x1,y1,x2,y2]` in `[0,1]`) to crop the current view, and the final answer in
`<answer>…</answer>`. See `evaluation/inference/` for ready-to-run loaders.

## What's in this repo

```
VisReason/
├── data_processing/   # turn raw annotations into training shards
├── training/          # LoRA SFT of Qwen2.5-VL-7B / InternVL2.5-8B (LLaMA-Factory, via Modal or locally)
└── evaluation/        # run the fine-tuned model on VisReason val + benchmarks, then LLM-judge scoring
```

This repo covers the **downstream pipeline**: it takes the released VisReason annotations
(`<split>/<source>/dataset.json`), precomputes zoom-in crops, converts them to the
chat/tool-calling training format, shards them, fine-tunes the model, and evaluates it.

> **Note — the annotation *generation* pipeline is not included here.** The code that
> *creates* the multi-round visual-CoT annotations (GPT-4.1 annotator + monocular depth +
> segmentation) was run on separate infrastructure and is out of scope for this release.
> This repo starts from the already-generated annotations.

## Setup

```bash
pip install -r requirements.txt
```
- Python ≥ 3.10.
- **Training** additionally needs [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)
  (and [InternVL](https://github.com/OpenGVLab/InternVL) for the InternVL path), plus
  [Modal](https://modal.com) if you use the `modal_*` entrypoints.
- **Evaluation** needs `vllm` and the checkpoints above.

> **Paths:** scripts use placeholder paths like `/path/to/visreason`, `/path/to/hf_cache`,
> and (in the Modal scripts) `/mnt/visreason*` volume mounts. Replace these with your own
> locations, or pass the corresponding CLI args / environment variables.

## 1. Data processing

Turn the downloaded annotations into LLaMA-Factory training shards (set the in/out paths in
each script or pass them as args — see [`data_processing/README.md`](data_processing/README.md)):

```bash
python data_processing/crop_rounds.py          # precompute per-round zoom-in crops
python data_processing/convert_to_messages.py  # → ShareGPT messages + tool calls (standard sources)
python data_processing/convert_gqa_pro.py      # → VisReason-Pro variant (depth-grounded GQA)
python data_processing/merge_sources.py        # merge per-source json into one
python data_processing/make_shards.py          # → shards/part-*.jsonl (LLaMA-Factory input)
# optional: python data_processing/convert_to_internvl.py   # → InternVL SFT jsonl
```
Register the shard directory in `training/configs/dataset_info.json` (the `file_name` field).

## 2. Training

LoRA SFT of Qwen2.5-VL-7B with [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory).
Edit `model_name_or_path` / `output_dir` in the configs first. See
[`training/README.md`](training/README.md) for the Modal entrypoints and InternVL path.

```bash
# Stage 1 — VisReason (LoRA from the base model, 2 epochs)
bash training/launch_sft.sh training/configs/qwen2_5_vl_lora_sft.yaml

# Stage 2 — VisReason-Pro (continue from the stage-1 adapter on the depth-grounded GQA subset)
bash training/launch_sft.sh training/configs/qwen2_5_vl_lora_sft_pro.yaml

# Merge the LoRA adapter back into the base weights for inference
llamafactory-cli export training/configs/merge_lora.yaml
```
`Y-Research-Group/VisReason-Qwen2.5-VL-7B` is the stage-1 merge; `…-Pro-…` is the stage-2 merge.

## 3. Evaluation

Run the (merged) model with vLLM, then grade with the LLM judge. Pass `--model_path` to point
at your checkpoint (defaults are placeholders). See [`evaluation/README.md`](evaluation/README.md).

```bash
# Inference on the VisReason validation sets (per source)
python evaluation/inference/inference_visreason_val.py \
    --model_path ./models/VisReason-Pro-Qwen2.5-VL-7B \
    --val_root ./data/VisReason/val \
    --output_dir ./results/visreason_val

# Benchmarks (each takes --model_path): MME / POPE / V* / grounding
python evaluation/inference/inference_mme.py   --model_path ./models/VisReason-Pro-Qwen2.5-VL-7B
python evaluation/inference/inference_pope.py  --model_path ./models/VisReason-Pro-Qwen2.5-VL-7B
python evaluation/inference/inference_vstar.py --model_path ./models/VisReason-Pro-Qwen2.5-VL-7B
python evaluation/inference/inference_bbox.py  --model_path ./models/VisReason-Pro-Qwen2.5-VL-7B

# Score open-ended answers with the LLM judge, then aggregate
export THIRD_PARTY_API_KEY=sk-...        # your OpenAI-compatible key
python evaluation/gpt_judge.py --input-dir ./results/visreason_val --output-dir ./results/graded
python evaluation/calculate_average.py --input-dir ./results/graded
```

## License

Released under the MIT License (see `LICENSE`). The VisReason dataset and model weights have
their own terms — see their Hugging Face pages.

## Citation

```bibtex
@inproceedings{visreason2026,
  title     = {VisReason: A Large-Scale Dataset for Visual Chain-of-Thought Reasoning},
  author    = {Lingxiao Li and Yifan Wang and Xinyan Gao and Chen Tang and Xiangyu Yue and Chenyu You},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```
