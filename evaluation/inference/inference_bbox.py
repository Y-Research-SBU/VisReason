import argparse
import base64
import json
import os
import re
from dataclasses import asdict
from io import BytesIO
from typing import List, Tuple, Dict, Any

from PIL import Image
from tqdm import tqdm
from vllm import LLM, EngineArgs, SamplingParams

from qwen_vl_utils import smart_resize

# ===================== Your dataset list (edit this) =====================
DATASETS = [
    # "cub",
    # "textvqa",
    # "docvqa",
    # "dude",
    # "emotic",
    # "flickr30k",
    "gqa",
    # "openimages",
    # "sroie",
    # "textcap",
    # "visual7w",
    # "vsr"
]

# ===================== Prompts (aligned with GQA training) =====================
SYSTEM_PROMPT = """You are a helpful assistant.

# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name":"image_zoom_in_tool","description":"Zoom in on a specific region of an image by cropping it based on a RATIO-BASED bounding box (bbox_2d). IMPORTANT: All coordinates must be ratios between 0 and 1, not absolute pixel values.","parameters":{"properties":{"bbox_2d":{"type":"array","items":{"type":"number"}, "minItems":4,"maxItems":4,"description":"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner. IMPORTANT: x1 < x2 and y1 < y2, and all values MUST be ratios between 0 and 1 (not pixel coordinates)."}},"required":["bbox_2d"], "type":"object" },"args_format": "Format the arguments as a JSON object."}}
</tools>

For the function call, return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

## STRICT FORMATTING
- Always wrap your private reasoning in <think>...</think>.
- If you need to zoom: produce EXACTLY ONE <tool_call>...</tool_call> in this step, and DO NOT output <answer>.
- If you do NOT need to zoom: produce <think>...</think> immediately followed by <answer>...</answer> in the same step.
- Never mix <answer> with <tool_call> in the same step. Output nothing outside these tags.

## SPATIAL REASONING ANNOTATIONS (INSIDE <think>)
- For each salient object or any object relevant to the answer, explicitly list: name: ([x1, y1, x2, y2], depth)
- The bbox must be RATIO-BASED with values in [0,1] and x1 < x2, y1 < y2.
- Depth is a value from the current viewpoint in [0,255].
- Example list entry inside <think>: person: ([0.12, 0.18, 0.40, 0.72], 128)

## DECISION RULE (WHEN TO CALL THE ZOOM TOOL)
Call the zoom tool ONLY IF at least one holds:
1) The target text/object is too small, low-resolution, or partially occluded to identify/read confidently.
2) Counting or fine-grained attribute verification requires isolating a region to avoid confusion.
3) Multiple candidate regions exist and you must disambiguate by inspecting a specific area.

DO NOT call the tool when:
- The answer is clearly visible/readable in the current view.
- The question is answerable from global context (e.g., overall scene type, dominant color/shape).
- Reasoning over already-visible content is sufficient (no extra pixels needed).

## OUTPUT STYLE
- Be concise and answer exactly the question.
- Keep the required tag order and constraints strictly.
"""

FIRST_ROUND_PROMPT = """Answer the question by first thinking. In your <think>, provide spatial annotations for each salient or answer-relevant object as: name: ([x1, y1, x2, y2], depth), where the bbox is ratio-based and depth ∈ {near, mid, far}. If a tighter crop is required, call image_zoom_in_tool ONCE; if the current view is sufficient, give the final answer.

Formatting (must follow strictly):
- Always include <think>...</think>.
- If zooming: output exactly one <tool_call>...</tool_call> and NOTHING ELSE in this step.
- If NOT zooming: output <think>...</think> immediately followed by <answer>...</answer>.
- Do not mix <answer> with <tool_call> in the same step.
- Each crop operates on the image you currently see.
"""

LATER_ROUND_PROMPT = """Think first. In your <think>, again provide spatial annotations for each salient or answer-relevant object as: name: ([x1, y1, x2, y2], depth). If a tighter crop is required, call image_zoom_in_tool ONCE to crop the CURRENT view (result of the previous crop). If the area is sufficient, produce your reasoning and final answer.

Formatting (must follow strictly):
- Always include <think>...</think>.
- If zooming: output exactly one <tool_call>...</tool_call> and NOTHING ELSE in this step.
- If NOT zooming: output <think>...</think> immediately followed by <answer>...</answer>.
- Do not mix <answer> with <tool_call> in the same step.
"""


MAX_ROUND_NUMBER = 6  # can be lowered to 3 if needed

# ===================== Utils =====================
def extract_answer(text: str) -> str:
    """Prefer extracting <answer>...</answer>; if missing, fall back to the raw text (for robustness)."""
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL)
    return match.group(1).strip() if match else text.strip()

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
        trust_remote_code=True,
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

def do_crop(image_state: dict, decoded_text: str,
            scaleup_factor: int = 2, enlarge_factor: float = 1.0, min_pixels: int = 4 * 28 * 28) -> dict:
    base_img = image_state['base_img']
    ratio_bbox_zoom_in = find_ratio_bboxes(decoded_text, enlarge_factor)
    if ratio_bbox_zoom_in is None:
        return image_state
    parent_abs_bbox = image_state['abs_bbox']
    abs_bbox = map_ratio_to_abs(parent_abs_bbox, ratio_bbox_zoom_in)
    abs_bbox = [int(round(abs_bbox[0])), int(round(abs_bbox[1])),
                int(round(abs_bbox[2])), int(round(abs_bbox[3]))]
    W, H = base_img.size
    abs_bbox[0] = max(0, min(abs_bbox[0], W))
    abs_bbox[2] = max(0, min(abs_bbox[2], W))
    abs_bbox[1] = max(0, min(abs_bbox[1], H))
    abs_bbox[3] = max(0, min(abs_bbox[3], H))
    try:
        image_zoom_in = base_img.crop(abs_bbox)
        resize_img_size = (image_zoom_in.size[0] * scaleup_factor, image_zoom_in.size[1] * scaleup_factor)
        new_width, new_height = resize_image(resize_img_size, min_pixels=min_pixels)
        image_zoom_in = image_zoom_in.resize((new_width, new_height), Image.Resampling.LANCZOS).convert("RGB").copy()
    except Exception as e:
        print(f"[ERROR] Error cropping image: {e}")
        import traceback
        traceback.print_exc()
        return image_state
    image_state['img'] = image_zoom_in
    image_state['abs_bbox'] = abs_bbox
    image_state['zoom_calls'] = image_state.get('zoom_calls', 0) + 1
    return image_state

# =============== BBox & IoU helpers (NEW) ===============
def clip_xyxy(x1, y1, x2, y2, W, H):
    x1 = max(0, min(int(round(x1)), W))
    x2 = max(0, min(int(round(x2)), W))
    y1 = max(0, min(int(round(y1)), H))
    y2 = max(0, min(int(round(y2)), H))
    return [x1, y1, x2, y2]

def scale_bbox_xyxy(bbox_xyxy, sx, sy):
    x1, y1, x2, y2 = bbox_xyxy
    return [x1 * sx, y1 * sy, x2 * sx, y2 * sy]

def bbox_iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0

def ratios_from_xyxy(bbox_xyxy, W, H):
    x1, y1, x2, y2 = bbox_xyxy
    return [x1 / W, y1 / H, x2 / W, y2 / H]

# ===================== Core Eval =====================
def run_inference_one_file(llm: LLM, root_image_path: str, eval_cases_path: str, output_path: str):
    sampling_params = SamplingParams(max_tokens=512, temperature=0)

    with open(eval_cases_path, "r", encoding="utf-8") as f:
        eval_cases = json.load(f)

    results: List[Dict[str, Any]] = []  # keep only samples that performed a zoom
    # Dataset-level statistics (only over samples that used zoom)
    best_ious = []
    round_sum = 0

    total_cases = len(eval_cases)
    skipped_no_zoom = 0

    for eval_case in tqdm(eval_cases, desc=f"Evaluating {os.path.basename(os.path.dirname(eval_cases_path))}"):
        round_idx = 1
        question = eval_case["question"]
        answer = eval_case.get("answer", "")
        dataset = eval_case.get("dataset", "")
        orig_w = eval_case.get("width", None)
        orig_h = eval_case.get("height", None)
        gt_bboxs = eval_case.get("bboxs", [])  # list of [x1,y1,x2,y2] in ORIGINAL pixels

        # Some validation questions embed a "please give bbox" hint; remove it uniformly here.
        remove_str = "Please provide the bounding box coordinate of the region that can help you answer the question better."
        if remove_str in question:
            question = question.replace(remove_str, "").strip()

        # Actual image root path (depends on your current setup)
        root_image_path = "/path/to/hf_cache/hub/datasets--deepcs233--Visual-CoT/cot_images_tar_split/cot_image_data"
        if dataset == "textcap":
            image_path = os.path.join(root_image_path, "textvqa", eval_case["image"])
        else:
            image_path = os.path.join(root_image_path, dataset, eval_case["image"])

        # Load image + resample (the model's working resolution)
        image_original = Image.open(image_path).convert('RGB')
        if orig_w is None or orig_h is None:
            orig_w, orig_h = image_original.size
        resized_image = resize_image(image_original)
        res_w, res_h = resized_image.size

        # Map GT from original scale to resampled scale (useful for debugging)
        sx = res_w / orig_w
        sy = res_h / orig_h
        gt_on_resized = [clip_xyxy(*scale_bbox_xyxy(bb, sx, sy), res_w, res_h) for bb in gt_bboxs]

        base64_image = encode_pil_image_to_base64(resized_image, fmt="JPEG")
        first_round_user_input = f"Question: {question}" + FIRST_ROUND_PROMPT
        message = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                    {"type": "text", "text": first_round_user_input},
                ],
            },
        ]

        # Initialize state: abs_bbox is always the xyxy of the current view in the resampled image's coordinate system
        image_state = {
            "base_img": resized_image,
            "img": resized_image,
            "abs_bbox": [0, 0, res_w, res_h],
            "zoom_calls": 0,
        }

        predicted_answer = None
        final_generated_text = None

        while round_idx <= MAX_ROUND_NUMBER:
            output = llm.chat(message, sampling_params)
            generated_text = output[0].outputs[0].text
            if "<tool_call>" in generated_text:
                # Enter the cropping branch
                try:
                    image_state = do_crop(
                        image_state,
                        generated_text,
                        scaleup_factor=1,
                        enlarge_factor=1.0,
                        min_pixels=4 * 28 * 28
                    )
                except Exception as e:
                    raise RuntimeError("Cropping failed.") from e

                base64_image = encode_pil_image_to_base64(image_state["img"], fmt="JPEG")
                message.extend([
                    {"role": "assistant", "content": [{"type": "text", "text": generated_text}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                            {"type": "text", "text": LATER_ROUND_PROMPT},
                        ],
                    },
                ])
                round_idx += 1
            else:
                # End: should contain <think> + <answer>
                message.extend([{"role": "assistant", "content": [{"type": "text", "text": generated_text}]}])
                predicted_answer = extract_answer(generated_text)
                final_generated_text = generated_text
                break

        # -- Final predicted ROI (in the resampled coordinate system) --
        pred_xyxy_resized = image_state["abs_bbox"]  # xyxy on resized image
        used_zoom = image_state.get("zoom_calls", 0) > 0

        # >>> If zoom was never used, skip this sample; it does not enter statistics or results <<<
        if not used_zoom:
            skipped_no_zoom += 1
            continue

        # Map the predicted box back to the original image's pixel coordinates
        inv_sx = orig_w / res_w
        inv_sy = orig_h / res_h
        px1, py1, px2, py2 = pred_xyxy_resized
        pred_xyxy_orig_f = [px1 * inv_sx, py1 * inv_sy, px2 * inv_sx, py2 * inv_sy]
        pred_xyxy_orig = clip_xyxy(*pred_xyxy_orig_f, orig_w, orig_h)

        # Compute IoU (for each GT: in the original image coordinate system; if multiple boxes, take the max IoU)
        ious = [bbox_iou_xyxy(pred_xyxy_orig, bb) for bb in gt_bboxs] if gt_bboxs else []
        best_iou = max(ious) if ious else 0.0

        # Accumulate statistics (only for samples with used_zoom=True)
        best_ious.append(best_iou)
        round_sum += round_idx

        # Write per-sample result (only save samples with used_zoom=True)
        case_record = {
            "dataset": dataset,
            "image": eval_case.get("image", ""),
            "width": orig_w,
            "height": orig_h,
            "question": question,
            "answer": answer,
            "predicted_answer": predicted_answer,
            "round_num": round_idx,
            "used_zoom": True,
            "gt_bboxs_xyxy": gt_bboxs,
            "predicted_bbox_xyxy": pred_xyxy_orig,                      # original image coordinates
            "predicted_bbox_ratio": ratios_from_xyxy(pred_xyxy_orig, orig_w, orig_h),
            "ious": ious,                                              # IoU against each GT
            "best_iou": best_iou,
            # Optional debug info
            "pred_bbox_on_resized_xyxy": pred_xyxy_resized,
            "gt_on_resized_xyxy": gt_on_resized,
            "final_raw_generation": final_generated_text,
            "img_path": image_path,
        }
        results.append(case_record)

    # =============== Dataset-level summary (only includes samples that used zoom) ===============
    N = len(results)
    mean_iou = sum(best_ious) / N if N > 0 else 0.0
    sorted_ious = sorted(best_ious)
    median_iou = (sorted_ious[N // 2] if N % 2 == 1
                  else 0.5 * (sorted_ious[N // 2 - 1] + sorted_ious[N // 2])) if N > 0 else 0.0
    iou_at_50 = (sum(1 for v in best_ious if v >= 0.5) / N) if N > 0 else 0.0
    iou_at_75 = (sum(1 for v in best_ious if v >= 0.75) / N) if N > 0 else 0.0
    avg_rounds = (round_sum / N) if N > 0 else 0.0

    metrics = {
        "num_cases_total": total_cases,        # total number of samples in the dataset
        "num_cases_considered": N,             # number of samples in statistics (all used_zoom=True)
        "num_skipped_no_zoom": skipped_no_zoom,
        "mean_iou": mean_iou,
        "median_iou": median_iou,
        "iou@0.5": iou_at_50,
        "iou@0.75": iou_at_75,
        "avg_rounds": avg_rounds
    }

    # =============== Write JSON: includes only per-sample results that used zoom + metrics ===============
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    payload = {
        "results": results,
        "metrics": metrics,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

def main():
    # Do not manually set CUDA_VISIBLE_DEVICES; let the scheduler decide
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/path/to/visreason/Model/Qwen2.5-VL-7B-SFT-gqa-two-epochs-refine-merged",
                        help="Path to the merged (or base) model for evaluation.")
    parser.add_argument("--val_root", type=str, default="/path/to/Datasets/Visual-CoT-Data-refine/val",
                        help="Root that contains dataset subfolders and images, e.g., .../Visual-CoT-Data/val")
    parser.add_argument("--output_dir", type=str, default="/path/to/visreason/Results/vcot-pro-all-refine",
                        help="Where to write per-dataset json results, e.g., .../Exp/Results")
    args = parser.parse_args()

    # Single-GPU vLLM engine
    llm = load_7b_model(args.model_path)

    print(f"[INFO] Datasets: {DATASETS}")
    for ds in DATASETS:
        eval_path = os.path.join(args.val_root, ds, "merged_dataset_filtered.json")
        if not os.path.exists(eval_path):
            print(f"[WARN] Missing eval file: {eval_path}. Skipped.")
            continue
        out_path = os.path.join(args.output_dir, f"{ds}_val_response_with_iou.json")
        print(f"[INFO] Evaluating dataset '{ds}' -> {out_path}")
        run_inference_one_file(llm, args.val_root, eval_path, out_path)

    print("[INFO] All datasets in DATASETS evaluated.")

if __name__ == "__main__":
    main()
