# VisReason

Code for **VisReason: A Large-Scale Dataset for Visual Chain-of-Thought Reasoning** (ECCV 2026) —
data processing, training, and evaluation for spatially-grounded, multi-round visual
Chain-of-Thought reasoning with multimodal LLMs.

| Resource | Link |
|---|---|
| 📊 Dataset | [Y-Research-Group/VisReason](https://huggingface.co/datasets/Y-Research-Group/VisReason) |
| 🤖 Model (VisReason) | [Y-Research-Group/VisReason-Qwen2.5-VL-7B](https://huggingface.co/Y-Research-Group/VisReason-Qwen2.5-VL-7B) |
| 🤖 Model (VisReason-Pro) | [Y-Research-Group/VisReason-Pro-Qwen2.5-VL-7B](https://huggingface.co/Y-Research-Group/VisReason-Pro-Qwen2.5-VL-7B) |

## What's in this repo

```
VisReason/
├── data_processing/   # turn raw annotations into training shards
├── training/          # LoRA SFT of Qwen2.5-VL-7B / InternVL2.5-8B (LLaMA-Factory, via Modal or locally)
└── evaluation/        # run the fine-tuned model on VisReason val + benchmarks, then LLM-judge scoring
```

This repo covers the **downstream pipeline**: it takes the released VisReason annotations
(`merged_dataset.json` per source — see the [dataset](https://huggingface.co/datasets/Y-Research-Group/VisReason)),
precomputes zoom-in crops, converts them to the chat/tool-calling training format, shards
them, fine-tunes the model, and evaluates it.

> **Note — the annotation *generation* pipeline is not included here.** The code that
> *creates* the multi-round visual-CoT annotations (GPT-4.1 annotator + monocular depth +
> segmentation) was run on separate infrastructure and is out of scope for this release.
> This repo starts from the already-generated annotations.

## Pipeline overview

**1. Data processing** (`data_processing/`)
```
merged_dataset.json  ──crop_rounds──▶  per-round zoom crops
                     ──convert_to_messages / convert_gqa_pro──▶  ShareGPT messages + tool calls
                     ──merge_sources──▶  one combined json
                     ──make_shards──▶  shards/part-*.jsonl   (LLaMA-Factory input)
                     ──convert_to_internvl (optional)──▶  InternVL SFT jsonl
```

**2. Training** (`training/`) — LoRA SFT with [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory),
runnable on [Modal](https://modal.com) (`modal_train_*.py`) or locally (`launch_sft.sh` + a
config in `configs/`). `merge_lora.yaml` merges the adapter back into the base weights.

**3. Evaluation** (`evaluation/`) — `inference/` runs the fine-tuned model (vLLM) on the
VisReason val sets and on MME / POPE / V* / grounding; `gpt_judge.py` grades open-ended
answers with an LLM judge; `calculate_average.py` aggregates the per-dataset scores.

## Setup

- Python ≥ 3.10.
- `pip install -r requirements.txt`
- **Training** additionally needs [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)
  (and, for the InternVL path, [InternVL](https://github.com/OpenGVLab/InternVL)) installed,
  plus [Modal](https://modal.com) if you use the `modal_*` entrypoints.
- **Evaluation** needs `vllm` and the base/fine-tuned checkpoints.

### Paths

Scripts use placeholder paths like `/path/to/visreason`, `/path/to/hf_cache`, and (in the
Modal scripts) `/mnt/visreason*` volume mounts. **Search-and-replace these for your own
environment**, or pass the corresponding CLI args / environment variables. No script writes
outside the paths you configure.

### Secrets

`evaluation/gpt_judge.py` calls an OpenAI-compatible Chat Completions endpoint. Provide your
key via `--api-key` or the `THIRD_PARTY_API_KEY` env var, and (optionally) override the
endpoint with `THIRD_PARTY_API_BASE`. No keys are committed to this repo.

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
