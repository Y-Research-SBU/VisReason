import argparse
import base64
import json
import os
import re
from dataclasses import asdict
from io import BytesIO

from PIL import Image
from tqdm import tqdm
from vllm import LLM, EngineArgs, SamplingParams

from qwen_vl_utils import smart_resize
from typing import List, Tuple


# ===================== Prompts (VisualCoT-pro style, MC answer) =====================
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
- The question is answerable from global context (scene type, dominant color/shape).
- The question is purely reasoning over already-visible content (no extra pixels needed).

## OUTPUT STYLE
- Be concise and answer exactly the question.
- Never mix <answer> with <tool_call> in the same step.
"""

FIRST_ROUND_PROMPT = """ Answer the multiple-choice question by first thinking. If a tighter crop is required, call image_zoom_in_tool once. If the current view is already sufficient, produce your reasoning and the final answer in the same step.

Formatting (must follow strictly):
- Always include <think>...</think>.
- If zooming: output exactly one <tool_call>...</tool_call> and NOTHING ELSE in this step.
- If NOT zooming: output <think>...</think> immediately followed by <answer>...</answer>.
- Do not mix <answer> with <tool_call> in the same step.
- Your final answer MUST be exactly one letter among A, B, C, or D.
"""

LATER_ROUND_PROMPT = """Think first. If a tighter crop is required, call image_zoom_in_tool once on the CURRENT view (the result of the previous crop). If the area is already sufficient, produce your reasoning and the final answer in the same step.

Formatting (must follow strictly):
- Always include <think>...</think>.
- If zooming: output exactly one <tool_call>...</tool_call> and NOTHING ELSE in this step.
- If NOT zooming: output <think>...</think> immediately followed by <answer>...</answer>.
- Do not mix <answer> with <tool_call> in the same step.
- Your final answer MUST be exactly one letter among A, B, C, or D.
"""

MAX_ROUND_NUMBER = 5


# ===================== Core Utils =====================
def extract_answer(text: str) -> str:
    """Prefer extracting <answer>...</answer>; if missing, fall back to the raw text (for robustness)."""
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL)
    return m.group(1).strip() if m else text.strip()

def extract_option_letter(ans_text: str):
    """
    Extract A/B/C/D from the <answer>...</answer> content (case-insensitive).
    If it cannot be determined, return None so the caller can store the raw text.
    """
    s = (ans_text or "").strip()
    patterns = [
        r"^\s*([ABCD])\s*$",                          # A
        r"^\s*[\(\[]\s*([ABCD])\s*[\)\]]\s*\.?\s*$",  # (A)
        r"\boption\s*([ABCD])\b",                     # option A
        r"\bchoice\s*([ABCD])\b",                     # choice C
        r"\banswer\s*[:\-]?\s*([ABCD])\b",            # answer: D
        r"\b([ABCD])\s*[.)]\s*$",                     # C. / B)
        r"\b([ABCD])\b",                              # fallback: any standalone letter
    ]
    for pat in patterns:
        m = re.search(pat, s, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
    return None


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
    Interpret the ratio box relative to the current view (image_state['abs_bbox']) as the parent box, performing "iterative cropping".
    """
    base_img = image_state['base_img']

    ratio_bbox_zoom_in = find_ratio_bboxes(decoded_text, enlarge_factor)
    if ratio_bbox_zoom_in is None:
        return image_state

    parent_abs_bbox = image_state['abs_bbox']
    abs_bbox = map_ratio_to_abs(parent_abs_bbox, ratio_bbox_zoom_in)

    # Convert to pixels and clamp to bounds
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
        print(f"[ERROR] Error cropping image: {e}")
        import traceback; traceback.print_exc()
        return image_state

    image_state['img'] = image_zoom_in
    image_state['abs_bbox'] = abs_bbox
    return image_state


# ===================== vstar data loading and inference =====================
def load_vstar_cases(jsonl_path: str, root_image_path: str):
    """Load vstar JSONL. Build absolute image paths with root_image_path."""
    items = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            image_rel = obj["image"]
            question = obj["text"]
            answer = obj["label"]
            abs_img = os.path.join(root_image_path, image_rel)
            items.append({
                "question": question,
                "answer": answer,
                "image_path": abs_img
            })
    return items


def run_inference_vstar(llm: LLM, root_image_path: str, jsonl_path: str, output_path: str):
    sampling_params = SamplingParams(max_tokens=512, temperature=0)
    results = []

    cases = load_vstar_cases(jsonl_path, root_image_path)

    for case in tqdm(cases, desc=f"Running {os.path.basename(jsonl_path)}"):
        q = case["question"]
        a = case["answer"]
        img_path = case["image_path"]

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
                # Crop only when needed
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
                raw_answer = extract_answer(text)
                opt = extract_option_letter(raw_answer)
                results.append({
                    "question": q,
                    "answer": a,
                    "image_path": img_path,
                    "predicted_answer": opt if opt is not None else raw_answer,
                    "round_num": round_idx
                })
                break

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[Done] Saved {len(results)} → {output_path}")


# ===================== Entry =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="vstar iterative zoom-in inference (VisualCoT-pro style prompts, MC)")
    parser.add_argument("--model-path", type=str, default="/path/to/visreason/Model/Qwen2.5-VL-7B-SFT-gqa-two-epochs-refine-merged")
    parser.add_argument("--root-image-path", type=str, default="/path/to/visreason/Datasets/vstar_bench")
    parser.add_argument("--eval-jsonl", type=str, default="/path/to/visreason/Datasets/vstar_bench/test_questions.jsonl")
    parser.add_argument("--output-file", type=str, default="/path/to/visreason/Results/vcot-pro-all-refine/vstar_val_response.json")
    args = parser.parse_args()

    llm = load_7b_model(args.model_path)
    run_inference_vstar(llm, args.root_image_path, args.eval_jsonl, args.output_file)
