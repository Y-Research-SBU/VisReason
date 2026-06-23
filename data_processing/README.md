# Data processing

Turns the released VisReason annotations (`merged_dataset.json` per source) into
LLaMA-Factory training shards. Run the steps in order; every script takes its input/output
paths as constants near the top or as CLI args — set them for your environment.

| Step | Script | Purpose |
|---|---|---|
| 1 | `crop_rounds.py` | Precompute the per-round zoom-in crops + final crop from each example's bounding boxes (parallel over all sources). |
| 2a | `convert_to_messages.py` | Convert `merged_dataset.json` of the standard sources into the ShareGPT `messages` + `images` tool-calling format. |
| 2b | `convert_gqa_pro.py` | VisReason-Pro / GQA variant: same conversion but injects per-object ratio bounding boxes and depth cues into the `<think>` rationale. |
| 3 | `merge_sources.py` | Merge the per-source converted JSON files into one combined dataset (`--include`/`--exclude` globs). |
| 4 | `make_shards.py` | Shard the combined dataset into `shards/part-NNNNN.jsonl` (the path registered in `training/configs/dataset_info.json`). |
| 4b | `make_ablation_shards.py` | Rebuild shards with one source removed, for leave-one-out ablations. |
| 5 (optional) | `convert_to_internvl.py` | Convert the ShareGPT shards into InternVL SFT JSONL (`conversations` format) for the InternVL training path. |

Utilities: `merge_two_json.py` (generic deep merge of two JSON files), `stats.py`
(per-source / per-round counts).

The tool-calling format: each turn wraps reasoning in `<think>…</think>`, optionally emits
one `image_zoom_in_tool` call with a ratio-based `bbox_2d` (`[x1,y1,x2,y2]` in `[0,1]`), and
ends with `<answer>…</answer>`.
