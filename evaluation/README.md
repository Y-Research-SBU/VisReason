# Evaluation

Runs the fine-tuned VisReason model and scores it. Inference uses
[vLLM](https://github.com/vllm-project/vllm); open-ended answers are graded by an LLM judge.

## Inference (`inference/`)

Each script loads a checkpoint (set `--model_path`) and runs one benchmark. They emit the
model's multi-round visual-CoT (`<think>` / `image_zoom_in_tool` / `<answer>`) and the
parsed prediction.

| Script | Benchmark |
|---|---|
| `inference_visreason_val.py` | VisReason validation sets (per source). |
| `inference_mme.py` | MME. |
| `inference_pope.py` | POPE. |
| `inference_vstar.py` | V\* (V-star). |
| `inference_bbox.py` | Grounding / bounding-box IoU (VisReason-Pro model). |
| `inference_bbox_baseline.py` | Grounding / bounding-box IoU (VisReason base model). |

## Scoring

| Script | Purpose |
|---|---|
| `gpt_judge.py` | LLM-judge similarity scoring of predictions vs. gold answers (OpenAI-compatible endpoint). Set `THIRD_PARTY_API_KEY` (and optionally `THIRD_PARTY_API_BASE`), or pass `--api-key`. |
| `clear_json.py` | Normalize `predicted_answer` fields (strip tags, extract option letters) before judging. |
| `calculate_average.py` | Aggregate the per-source graded scores into a micro-average. |

> Only the evaluation harness for **VisReason's own model** is included here. Baseline
> models (InternVL, LLaVA-NeXT, CoF, MiniGPT, Visual-CoT) were evaluated with their
> respective upstream repositories.
