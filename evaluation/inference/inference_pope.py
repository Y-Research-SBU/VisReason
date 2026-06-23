#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import base64
import json
import os
import re
from dataclasses import asdict
from io import BytesIO
from typing import List, Tuple, Optional, Dict

from PIL import Image
from tqdm import tqdm
from vllm import LLM, EngineArgs, SamplingParams

# If you have already wrapped smart_resize, you can keep this as is; otherwise replace it with your existing implementation
from qwen_vl_utils import smart_resize


# ===================== Prompts (VisualCoT-pro style) =====================
SYSTEM_PROMPT = """You are a helpful assistant.

# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name":"image_zoom_in_tool","description":"Zoom in on a specific region of an image by cropping it based on a RATIO-BASED bounding box (bbox_2d). IMPORTANT: All coordinates must be ratios between 0 and 1, not absolute pixel values.","parameters":{"properties":{"bbox_2d":{"type":"array","items":{"type":"number"}, "minItems":4,"maxItems":4,"description":"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner. IMPORTANT: x1 < x2 and y1 < y2, and all values MUST be ratios between 0 and 1 (not pixel coordinates)."}},"required":["bbox_2d"], "type":"object" },"args_format": "Format the arguments as a JSON object."}}
</tools>

## STRICT FORMATTING
- Always wrap private reasoning in <think>...</think>.
- If you need to zoom, output EXACTLY ONE <tool_call>...</tool_call> (and DO NOT output <answer> in that same step).
- If you do NOT need to zoom, output BOTH <think>...</think> and <answer>...</answer> in the same step, in that order.
- Output nothing outside these tags.

## DECISION RULE (when to call the tool)
Call the zoom tool ONLY IF at least one is true:
1) The target text/object is too small/low-resolution or partially occluded to identify confidently.
2) Counting/attribute verification requires isolating a region to avoid ambiguity.
3) Multiple candidate regions exist and you must disambiguate by inspecting a specific area.

DO NOT call the tool when:
- The answer is clearly visible/readable in the current view.
- The question is answerable from global context (scene type, obvious color/shape).
- The question is purely reasoning over already-visible content (no extra pixels needed).

## OUTPUT STYLE
- Be concise and answer exactly the question.
- Never mix <answer> with <tool_call> in the same step.
"""

FIRST_ROUND_PROMPT = """ Answer the question by first thinking. If a tighter crop is required, call image_zoom_in_tool once. If the current view is already sufficient, produce your reasoning and the final answer in the same step.

Formatting (must follow strictly):
- Always include <think>...</think>.
- If zooming: output exactly one <tool_call>...</tool_call> and NOTHING ELSE in this step.
- If NOT zooming: output <think>...</think> immediately followed by <answer>...</answer>.
- Do not mix <answer> with <tool_call> in the same step.
- Your final answer MUST be exactly one of: Yes or No.
"""

LATER_ROUND_PROMPT = """Think first. If a tighter crop is required, call image_zoom_in_tool once on the CURRENT view (the result of the previous crop). If the area is already sufficient, produce your reasoning and the final answer in the same step.

Formatting (must follow strictly):
- Always include <think>...</think>.
- If zooming: output exactly one <tool_call>...</tool_call> and NOTHING ELSE in this step.
- If NOT zooming: output <think>...</think> immediately followed by <answer>...</answer>.
- Do not mix <answer> with <tool_call> in the same step.
- Your final answer MUST be exactly one of: Yes or No.
"""

MAX_ROUND_NUMBER = 6


# ===================== Model & Image utils =====================
def load_7b_model(model_path: str) -> LLM:
    engine_args = EngineArgs(
        model=model_path,
        max_model_len=32768,
        limit_mm_per_prompt={"image": 6},
        disable_mm_preprocessor_cache=True,
        tensor_parallel_size=1,
        trust_remote_code=True,
    )
    return LLM(**asdict(engine_args))


def resize_image(original_image, factor=28, min_pixels=4 * 28 * 28, max_pixels=896*896):
    """
    Resize an image or image size tuple to meet pixel count constraints while preserving aspect ratio.
    Returns PIL.Image or (w, h).
    """
    if isinstance(original_image, Image.Image):
        ow, oh = original_image.size
        nh, nw = smart_resize(
            height=oh, width=ow,
            factor=factor, min_pixels=min_pixels, max_pixels=max_pixels
        )
        return original_image.resize((nw, nh), Image.Resampling.LANCZOS)
    elif isinstance(original_image, tuple):
        ow, oh = original_image
        nh, nw = smart_resize(
            height=oh, width=ow,
            factor=factor, min_pixels=min_pixels, max_pixels=max_pixels
        )
        return (nw, nh)
    else:
        raise TypeError(f"Unsupported type for resize_image: {type(original_image)}")


def encode_pil_image_to_base64(pil_image, *, fmt="JPEG", quality=90):
    img = pil_image.convert("RGB")
    buf = BytesIO()
    if fmt.upper() == "JPEG":
        img.save(buf, format="JPEG", quality=quality, optimize=True, subsampling=0)
    else:
        from PIL import PngImagePlugin
        pnginfo = PngImagePlugin.PngInfo()
        img.save(buf, format="PNG", optimize=True, pnginfo=pnginfo)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def check_ratio_bbox_format(bbox: List[float]) -> Tuple[bool, str]:
    if not isinstance(bbox, list): return False, "bbox must be a list."
    if len(bbox) != 4: return False, f"bbox must have four elements: {bbox}"
    if not all(isinstance(v, (int, float)) for v in bbox): return False, "bbox must be numeric."
    x0, y0, x1, y1 = bbox
    if not (0 <= x0 < 1 and 0 <= y0 < 1 and 0 < x1 <= 1 and 0 < y1 <= 1): return False, "bbox values ∈ [0,1]"
    if x1 <= x0 or y1 <= y0: return False, "x1>x0 and y1>y0 required."
    return True, "ok"


def find_ratio_bboxes(outputs_string: str, enlarge_factor=1.0) -> Optional[List[float]]:
    m = re.search(r"<tool_call>(.*?)</tool_call>", outputs_string, re.DOTALL)
    if not m: return None
    try:
        tool = json.loads(m.group(1).strip())
        x0, y0, x1, y1 = tool["arguments"]["bbox_2d"]
    except Exception as e:
        print(f"[WARNING] parse tool_call failed: {e}")
        return None

    valid, _ = check_ratio_bbox_format([x0, y0, x1, y1])
    if not valid: return None

    # optional enlarge
    if enlarge_factor and enlarge_factor != 1.0:
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        bw, bh = (x1 - x0) * enlarge_factor, (y1 - y0) * enlarge_factor
        x0, y0 = max(0.0, cx - bw / 2.0), max(0.0, cy - bh / 2.0)
        x1, y1 = min(1.0, cx + bw / 2.0), min(1.0, cy + bh / 2.0)
        if not (x1 > x0 and y1 > y0):  # fallback
            return [tool["arguments"]["bbox_2d"][0], tool["arguments"]["bbox_2d"][1],
                    tool["arguments"]["bbox_2d"][2], tool["arguments"]["bbox_2d"][3]]
    return [x0, y0, x1, y1]


def map_ratio_to_abs(parent_abs_box, ratio_box):
    px1, py1, px2, py2 = parent_abs_box
    W, H = px2 - px1, py2 - py1
    rx1, ry1, rx2, ry2 = ratio_box
    return [px1 + rx1 * W, py1 + ry1 * H, px1 + rx2 * W, py1 + ry2 * H]


def do_crop(image_state: dict, decoded_text: str,
            scaleup_factor: int = 1, enlarge_factor: float = 1.0,
            min_pixels: int = 4 * 28 * 28) -> dict:
    base_img = image_state['base_img']
    ratio_box = find_ratio_bboxes(decoded_text, enlarge_factor)
    if ratio_box is None: return image_state

    parent_abs_bbox = image_state['abs_bbox']
    abs_bbox = map_ratio_to_abs(parent_abs_bbox, ratio_box)
    abs_bbox = [int(round(abs_bbox[0])), int(round(abs_bbox[1])),
                int(round(abs_bbox[2])), int(round(abs_bbox[3]))]

    W, H = base_img.size
    abs_bbox[0] = max(0, min(abs_bbox[0], W))
    abs_bbox[2] = max(0, min(abs_bbox[2], W))
    abs_bbox[1] = max(0, min(abs_bbox[1], H))
    abs_bbox[3] = max(0, min(abs_bbox[3], H))

    try:
        image_zoom_in = base_img.crop(abs_bbox)
        resize_img_size = (image_zoom_in.size[0] * scaleup_factor,
                           image_zoom_in.size[1] * scaleup_factor)
        new_w, new_h = resize_image(resize_img_size, min_pixels=min_pixels)
        image_zoom_in = image_zoom_in.resize((new_w, new_h), Image.Resampling.LANCZOS).convert("RGB").copy()
    except Exception as e:
        print(f"[ERROR] cropping failed: {e}")
        return image_state

    image_state['img'] = image_zoom_in
    image_state['abs_bbox'] = abs_bbox
    return image_state


# ===================== POPE data & evaluation =====================
def resolve_pope_image_path(image_name: str, image_root: str, coco_root: str) -> str:
    """
    image_name may look like:
      - '/images/000000046207.jpg'  -> join(image_root, 'images/000000046207.jpg')
      - '/coco/train2017/000000046207.jpg' -> join(coco_root, 'train2017/000000046207.jpg')
      - or it may already be a relative/absolute path; join with fallbacks
    """
    name = image_name.lstrip("/")  # strip leading slash so os.path.join works
    if name.startswith("coco/"):
        rel = name.split("/", 1)[1]  # 'train2017/xxx.jpg'
        cand = os.path.join(coco_root, rel)
        if os.path.isfile(cand):
            return cand
        # Handle the case where coco_root itself points to the 'coco' directory
        cand2 = os.path.join(coco_root, name.replace("coco/", ""))
        if os.path.isfile(cand2):
            return cand2
    elif name.startswith("images/"):
        cand = os.path.join(image_root, name)  # <image_root>/images/xxx.jpg
        if os.path.isfile(cand):
            return cand
        # Handle the case where image_root is directly the images directory
        cand2 = os.path.join(image_root, os.path.basename(name))
        if os.path.isfile(cand2):
            return cand2

    # Fallback: try joining against both root directories
    cand3 = os.path.join(image_root, name)
    if os.path.isfile(cand3):
        return cand3
    cand4 = os.path.join(coco_root, name)
    if os.path.isfile(cand4):
        return cand4

    # Last resort: try the original path
    if os.path.isfile(image_name):
        return image_name

    raise FileNotFoundError(f"POPE image not found for image_name='{image_name}'. "
                            f"Tried: {cand3}, {cand4}")


def load_pope_cases(json_path: str) -> List[Dict]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Expected fields: image_id, image_name, target_object, query, label in {"Yes","No"}
    return data


def extract_answer_text(text: str) -> str:
    """Prefer extracting <answer>...</answer>; if missing, fall back to the entire text."""
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def normalize_yesno(ans: str) -> Optional[str]:
    """
    Normalize the answer to 'Yes' / 'No'; return None when it cannot be determined.
    """
    if ans is None:
        return None
    s = ans.strip().lower()
    # Strictest: exactly yes/no
    if re.fullmatch(r"yes", s):
        return "Yes"
    if re.fullmatch(r"no", s):
        return "No"
    # Looser: an explicit yes/no word appears
    if re.search(r"\byes\b", s):
        return "Yes"
    if re.search(r"\bno\b", s):
        return "No"
    # Other common synonyms (extend as needed)
    if re.fullmatch(r"true|correct|exist[s]?", s):
        return "Yes"
    if re.fullmatch(r"false|incorrect|not\s+exist[s]?", s):
        return "No"
    return None


def run_pope_eval(llm: LLM, json_path: str, image_root: str, coco_root: str, output_path: str):
    sampling = SamplingParams(max_tokens=256, temperature=0.0)
    cases = load_pope_cases(json_path)

    results = []
    tp = tn = fp = fn = 0

    for case in tqdm(cases, desc=f"Evaluating POPE ({os.path.basename(json_path)})"):
        q = case["query"]
        gt = case["label"]  # "Yes"/"No"
        image_name = case["image_name"]

        img_path = resolve_pope_image_path(image_name, image_root, coco_root)
        img = resize_image(Image.open(img_path).convert("RGB"))
        base64_img = encode_pil_image_to_base64(img)

        # Message flow: system -> user (image + first-round prompt)
        message = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}},
                {"type": "text", "text": f"Question: {q}{FIRST_ROUND_PROMPT}"},
            ]},
        ]

        round_idx = 1
        image_state = {"base_img": img, "img": img, "abs_bbox": [0, 0, *img.size]}

        while round_idx <= MAX_ROUND_NUMBER:
            out = llm.chat(message, sampling)
            text = out[0].outputs[0].text

            if "<tool_call>" in text:
                # Enter the cropping branch
                image_state = do_crop(image_state, text, scaleup_factor=1, enlarge_factor=1.0)
                base64_img = encode_pil_image_to_base64(image_state["img"])
                message.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
                message.append({"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}},
                    {"type": "text", "text": LATER_ROUND_PROMPT},
                ]})
                round_idx += 1
            else:
                # No crop or already sufficient: should contain <think> + <answer>
                message.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
                raw = extract_answer_text(text)
                pred = normalize_yesno(raw)
                # Robustness: if the model did not return only Yes/No as instructed, record the raw text
                if pred is None:
                    pred = raw

                # Statistics
                if pred in ("Yes", "No"):
                    if gt == "Yes":
                        if pred == "Yes": tp += 1
                        else: fn += 1
                    else:  # gt == "No"
                        if pred == "No": tn += 1
                        else: fp += 1

                results.append({
                    "image_id": case.get("image_id"),
                    "image_name": image_name,
                    "target_object": case.get("target_object"),
                    "query": q,
                    "label": gt,
                    "img_path": img_path,
                    "predicted_answer": pred,
                    "round_num": round_idx
                })
                break

    # Summary metrics
    total = len(results)
    correct = tp + tn
    acc = correct / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    summary = {
        "total": total,
        "correct": correct,
        "accuracy": acc,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision_yes": precision,
        "recall_yes": recall,
        "f1_yes": f1
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False)

    print("\n[POPE] Summary")
    print(f"  total     : {total}")
    print(f"  correct   : {correct}")
    print(f"  accuracy  : {acc:.4f}")
    print(f"  TP/TN/FP/FN: {tp}/{tn}/{fp}/{fn}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1        : {f1:.4f}")
    print(f"[Done] Saved to {output_path}")


# ===================== CLI =====================
def main():
    parser = argparse.ArgumentParser(description="POPE benchmark evaluation (VisualCoT-pro style prompts)")
    parser.add_argument("--model-path", type=str, default="/path/to/visreason/Model/Qwen2.5-VL-7B-SFT-gqa-two-epochs-refine-merged",
                        help="Path to Qwen2.5-VL (merged or base) for vLLM.")
    parser.add_argument("--json-path", type=str, default="/path/to/visreason/Datasets/POPE/POPEv2/dataset/annotations.json",
                        help="Path to POPE json file (a list of entries).")
    parser.add_argument("--image-root", type=str, default="/path/to/visreason/Datasets/POPE/POPEv2/dataset/images",
                        help="Root for paths starting with /images/ ...")
    parser.add_argument("--coco-root", type=str, default="/path/to/Datasets",
                        help="Root for paths starting with /coco/train2017/ ...")
    parser.add_argument("--output-path", type=str, default="/path/to/visreason/Results/vcot-pro-all-refine/pope_val_results.json",
                        help="Where to write the evaluation json.")
    args = parser.parse_args()

    llm = load_7b_model(args.model_path)
    run_pope_eval(llm, args.json_path, args.image_root, args.coco_root, args.output_path)


if __name__ == "__main__":
    main()
