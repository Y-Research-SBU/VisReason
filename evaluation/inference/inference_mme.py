import argparse
import base64
import json
import os
import re
from dataclasses import asdict
from io import BytesIO
from glob import glob
from typing import List, Tuple  # NEW

import pandas as pd
from PIL import Image
from tqdm import tqdm
from vllm import LLM, EngineArgs, SamplingParams

from qwen_vl_utils import smart_resize

# ===================== Prompts (match VisualCoT-pro) =====================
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

FIRST_ROUND_PROMPT = """Answer the question by first thinking. If a tighter crop is required, call image_zoom_in_tool once. If the current view is already sufficient, produce your reasoning and the final answer in the same step.

Formatting (must follow strictly):
- Always include <think>...</think>.
- If zooming: output exactly one <tool_call>...</tool_call> and NOTHING ELSE in this step.
- If NOT zooming: output <think>...</think> immediately followed by <answer>...</answer>.
- Do not mix <answer> with <tool_call> in the same step.
"""

LATER_ROUND_PROMPT = """Think first. If a tighter crop is required, call image_zoom_in_tool once on the CURRENT view (the result of the previous crop). If the area is already sufficient, produce your reasoning and the final answer in the same step.

Formatting (must follow strictly):
- Always include <think>...</think>.
- If zooming: output exactly one <tool_call>...</tool_call> and NOTHING ELSE in this step.
- If NOT zooming: output <think>...</think> immediately followed by <answer>...</answer>.
- Do not mix <answer> with <tool_call> in the same step.
"""

MAX_ROUND_NUMBER = 6

# ===================== Utils =====================
def extract_answer(text: str) -> str:
    """Prefer extracting <answer>...</answer>; if missing, fall back to the raw text (for robustness)."""
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL)
    return m.group(1).strip() if m else text.strip()

def resize_image(original_image, factor=28, min_pixels=4 * 28 * 28, max_pixels=896*896):
    """
    Resize an image or image size tuple to meet pixel count constraints while preserving aspect ratio.
    Returns PIL.Image or (w, h).
    """
    if isinstance(original_image, Image.Image):
        original_width, original_height = original_image.size
        new_height, new_width = smart_resize(
            height=original_height,
            width=original_width,
            factor=factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels
        )
        return original_image.resize((new_width, new_height), Image.Resampling.LANCZOS)

    elif isinstance(original_image, tuple):
        original_width, original_height = original_image
        new_height, new_width = smart_resize(
            height=original_height,
            width=original_width,
            factor=factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels
        )
        return (new_width, new_height)

    else:
        raise TypeError(f"Unsupported type for resize_image: {type(original_image)}")

def encode_pil_image_to_base64(pil_image, *, fmt="JPEG", quality=90):
    """Re-encode a PIL image (default JPEG) in-memory and return base64 string."""
    img = pil_image.convert("RGB")
    buf = BytesIO()
    if fmt.upper() == "JPEG":
        img.save(buf, format="JPEG", quality=quality, optimize=True, subsampling=0)
    else:
        from PIL import PngImagePlugin
        pnginfo = PngImagePlugin.PngInfo()
        img.save(buf, format="PNG", optimize=True, pnginfo=pnginfo)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def load_7b_model(model_path: str):
    """Single-GPU vLLM engine: tensor_parallel_size fixed to 1."""
    engine_args = EngineArgs(
        model=model_path,
        max_model_len=32768,
        limit_mm_per_prompt={"image": 6},
        disable_mm_preprocessor_cache=True,
        tensor_parallel_size=1,        # single GPU
        trust_remote_code=True,        # keep consistent with the single-GPU script
        # add if needed: dtype="float16"/"bfloat16"
    )
    engine_args = asdict(engine_args)
    llm = LLM(**engine_args)
    return llm

def check_ratio_bbox_format(bbox: List[float]) -> Tuple[bool, str]:
    if not isinstance(bbox, list):
        return False, "[WARNING] Bounding box must be a list."
    if len(bbox) != 4:
        return False, f"[WARNING] Bounding box must contain 4 elements: {bbox}"
    if not all(isinstance(coord, (int, float)) for coord in bbox):
        return False, f"[WARNING] All bounding box elements must be numeric: {bbox}"

    x0, y0, x1, y1 = bbox
    if not (0 <= x0 < 1 and 0 <= y0 < 1 and 0 < x1 <= 1 and 0 < y1 <= 1):
        return False, "[WARNING] Ratio based bounding box values must be within zero and one."
    if x1 <= x0 or y1 <= y0:
        return False, f"[WARNING] Invalid bounding box coordinates: x1 must be > x0 and y1 must be > y0: {bbox}"
    return True, "Bounding box format is valid."

def find_ratio_bboxes(outputs_string: str, enlarge_factor=1.0):
    tool_call_pattern = r"<tool_call>(.*?)</tool_call>"
    tool_call_match = re.search(tool_call_pattern, outputs_string, re.DOTALL)
    if not tool_call_match:
        return None

    tool_call_content = tool_call_match.group(1).strip()
    try:
        tool_call_data = json.loads(tool_call_content)
        bbox_content = tool_call_data["arguments"]["bbox_2d"]
        x0, y0, x1, y1 = bbox_content
    except Exception as e:
        print(f"[WARNING] Failed to parse tool_call JSON: {e}")
        return None

    is_valid, _ = check_ratio_bbox_format([x0, y0, x1, y1])
    if not is_valid:
        print(f"[WARNING] Invalid bbox: {[x0, y0, x1, y1]}")
        return None

    if enlarge_factor and enlarge_factor != 1.0:
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        bw = (x1 - x0) * enlarge_factor
        bh = (y1 - y0) * enlarge_factor
        x0 = max(0.0, cx - bw / 2.0)
        y0 = max(0.0, cy - bh / 2.0)
        x1 = min(1.0, cx + bw / 2.0)
        y1 = min(1.0, cy + bh / 2.0)
        if not (x1 > x0 and y1 > y0):
            return [bbox_content[0], bbox_content[1], bbox_content[2], bbox_content[3]]

    return [x0, y0, x1, y1]

def map_ratio_to_abs(parent_abs_box, ratio_box):
    px1, py1, px2, py2 = parent_abs_box
    W = px2 - px1
    H = py2 - py1
    rx1, ry1, rx2, ry2 = ratio_box
    return [px1 + rx1 * W, py1 + ry1 * H, px1 + rx2 * W, py1 + ry2 * H]

def do_crop(
    image_state: dict,
    decoded_text: str,
    scaleup_factor: int = 1,
    enlarge_factor: float = 1.0,
    min_pixels: int = 4 * 28 * 28
) -> dict:
    """
    Crop using the CURRENT view's absolute bbox (image_state['abs_bbox']) as parent,
    so the ratio box is interpreted on the current view (iterative zoom).
    """
    base_img = image_state['base_img']

    ratio_bbox_zoom_in = find_ratio_bboxes(decoded_text, enlarge_factor)
    if ratio_bbox_zoom_in is None:
        return image_state

    parent_abs_bbox = image_state['abs_bbox']
    abs_bbox = map_ratio_to_abs(parent_abs_bbox, ratio_bbox_zoom_in)

    # Force integer pixel box
    abs_bbox = [
        int(round(abs_bbox[0])),
        int(round(abs_bbox[1])),
        int(round(abs_bbox[2])),
        int(round(abs_bbox[3]))
    ]
    # Clamp to valid bounds
    W, H = base_img.size
    abs_bbox[0] = max(0, min(abs_bbox[0], W))
    abs_bbox[2] = max(0, min(abs_bbox[2], W))
    abs_bbox[1] = max(0, min(abs_bbox[1], H))
    abs_bbox[3] = max(0, min(abs_bbox[3], H))

    try:
        image_zoom_in = base_img.crop(abs_bbox)
        resize_img_size = (
            image_zoom_in.size[0] * scaleup_factor,
            image_zoom_in.size[1] * scaleup_factor
        )
        new_width, new_height = resize_image(resize_img_size, min_pixels=min_pixels)
        image_zoom_in = image_zoom_in.resize(
            (new_width, new_height), Image.Resampling.LANCZOS
        ).convert("RGB").copy()
    except Exception as e:
        print(f"[ERROR] Error cropping image: {e}")
        import traceback
        traceback.print_exc()
        return image_state

    image_state['img'] = image_zoom_in
    image_state['abs_bbox'] = abs_bbox
    return image_state

# ===================== Data helpers (MME) =====================
def resolve_image_path(root_image_path: str, category: str, qid_last: str,
                       exts=("jpg", "png", "jpeg", "bmp", "webp", "JPG", "PNG", "JPEG", "BMP", "WEBP")) -> str:
    """
    Heuristic resolver for MME benchmark images.
    """
    category = str(category).strip()
    qid_last = str(qid_last).split("/")[-1].strip()

    cand_dirs = [
        os.path.join(root_image_path, category, "images"),
        os.path.join(root_image_path, category),
        os.path.join(root_image_path, "images", category),
        os.path.join(root_image_path, "images"),
        root_image_path,
    ]
    cand_dirs = [d for d in cand_dirs if os.path.isdir(d)]

    # Direct hit
    for d in cand_dirs:
        for ext in exts:
            p = os.path.join(d, f"{qid_last}.{ext}")
            if os.path.isfile(p):
                return p

    # Zero-pad fallback if numeric
    if qid_last.isdigit():
        for width in (6, 5, 4, 3, 2):
            z = qid_last.zfill(width)
            for d in cand_dirs:
                for ext in exts:
                    p = os.path.join(d, f"{z}.{ext}")
                    if os.path.isfile(p):
                        return p

    # Pattern match fallback
    stems = [qid_last] + ([qid_last.zfill(w) for w in (6, 5, 4, 3, 2)] if qid_last.isdigit() else [])
    seen = set()
    for d in cand_dirs:
        for s in stems:
            for pat in (f"{s}.*", f"*_{s}.*", f"{s}_*.*", f"*{s}*.*"):
                g = os.path.join(d, pat)
                if g in seen:
                    continue
                seen.add(g)
                matches = [m for m in glob(g) if os.path.isfile(m)]
                if matches:
                    return matches[0]

    raise FileNotFoundError(f"No image found for id={qid_last} in {cand_dirs}")

def load_eval_cases(parquet_path: str):
    df = pd.read_parquet(parquet_path)
    req = ["question", "answer", "category", "question_id"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {parquet_path}: {missing}")
    return df[req].to_dict(orient="records")

# ===================== Core Eval =====================
def run_inference(llm: LLM, root_image_path: str, parquet_path: str, output_path: str):
    sampling_params = SamplingParams(max_tokens=512, temperature=0)
    results = []

    cases = load_eval_cases(parquet_path)
    for case in tqdm(cases, desc=f"Running {os.path.basename(parquet_path)}"):
        q = case["question"]
        a = case["answer"]
        cat = case["category"]
        qid = case["question_id"]

        img_path = resolve_image_path(root_image_path, cat, qid)
        img = resize_image(Image.open(img_path).convert("RGB"))
        base64_img = encode_pil_image_to_base64(img)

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
            out = llm.chat(message, sampling_params)
            text = out[0].outputs[0].text

            if "<tool_call>" in text:
                image_state = do_crop(image_state, text, scaleup_factor=1, enlarge_factor=1.0)
                base64_img = encode_pil_image_to_base64(image_state["img"])
                message.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
                message.append({"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}},
                    {"type": "text", "text": LATER_ROUND_PROMPT},
                ]})
                round_idx += 1
            else:
                # No crop or already sufficient -> should contain <think> + <answer>
                message.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
                results.append({
                    "question": q,
                    "answer": a,
                    "img_path": img_path,
                    "predicted_answer": extract_answer(text),
                    "round_num": round_idx
                })
                break

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[Done] Saved {len(results)} → {output_path}")

# ===================== Entry =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MME benchmark inference with iterative zoom-in (VisualCoT-style prompts)")
    parser.add_argument("--model-path", type=str,
                        default="/path/to/visreason/Model/Qwen2.5-VL-7B-SFT-gqa-two-epochs-refine-merged")
    parser.add_argument("--root-image-path", type=str,
                        default="/path/to/visreason/Datasets/MME/MME_Benchmark")
    parser.add_argument("--eval-parquets", type=str,
                        default="/path/to/visreason/Datasets/MME/data/test-00000-of-00002.parquet,"
                                "/path/to/visreason/Datasets/MME/data/test-00001-of-00002.parquet")
    parser.add_argument("--output-dir", type=str,
                        default="/path/to/visreason/Results/vcot-pro-all-refine/MME")
    args = parser.parse_args()

    llm = load_7b_model(args.model_path)

    for pq in args.eval_parquets.split(","):
        pq = pq.strip()
        tag = os.path.splitext(os.path.basename(pq))[0]
        out_file = os.path.join(args.output_dir, f"{tag}_results.json")
        run_inference(llm, args.root_image_path, pq, out_file)
