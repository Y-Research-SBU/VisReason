import argparse
import base64
import copy
import json
import os
import re
from dataclasses import asdict
from io import BytesIO
from PIL import Image
from tqdm import tqdm
from vllm import LLM, EngineArgs, SamplingParams
from qwen_vl_utils import smart_resize

SYSTEM_PROMPT = "You are a helpful assistant.\n\n# Tools\nYou may call one or more functions to assist with the user query.\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\":\"image_zoom_in_tool\",\"description\":\"Zoom in on a specific region of an image by cropping it based on a RATIO-BASED bounding box (bbox_2d). IMPORTANT: All coordinates must be ratios between 0 and 1, not absolute pixel values.\",\"parameters\":{\"properties\":{\"bbox_2d\":{\"type\":\"array\",\"items\":{\"type\":\"number\"}, \"minItems\":4,\"maxItems\":4,\"description\":\"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner. IMPORTANT: x1 < x2 and y1 < y2, and all values MUST be ratios between 0 and 1 (not pixel coordinates).\"}},\"required\":[\"bbox_2d\"], \"type\":\"object\" },\"args_format\": \"Format the arguments as a JSON object.\"}}\n</tools>\n\nFor the function call, return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"

FIRST_ROUND_PROMPT = " Answer the question by iteratively zooming into the most relevant area needed. In each round, Think first, while giving your reasoning details, explicitly mention spatial information for each salient object or object relevant to the answer. For every such object, provide its ratio-based bounding box and depth prediction in the format: ([x1, y1, x2, y2], depth) after its name; if a tighter crop is required, call image_zoom_in_tool once to further crop the current image; if the area is already sufficient, output the final answer. IMPORTANT: Each cropping operation works on the image you currently see. Formatting rules (must follow strictly): wrap your reasoning in <think>...</think>; if further zoom-in is needed, output exactly one <tool_call>...</tool_call> block; if the area is clear enough, output the final answer in <answer>...</answer>; do not mix <answer> with <tool_call> in the same step; output nothing outside these tags."

LATER_ROUND_PROMPT = "Think first, while giving your reasoning details, explicitly mention spatial information for each salient object or object relevant to the answer. For every such object, provide its ratio-based bounding box and depth prediction in the format: ([x1, y1, x2, y2], depth) after its name; if a tighter crop is required, call image_zoom_in_tool once to further crop the current image; if the area is already sufficient, output the final answer. IMPORTANT: Each cropping operation works on the image you currently see, which is the result of the previous round's cropping. Formatting rules (must follow strictly): wrap your reasoning in <think>...</think>; if further zoom-in is needed, output exactly one <tool_call>...</tool_call> block; if the area is clear enough, output the final answer in <answer>...</answer>; do not mix <answer> with <tool_call> in the same step; output nothing outside these tags."

MAX_ROUND_NUMBER = 5

def extract_answer(text):
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL)
    if match:
        answer = match.group(1).strip()
    else:
        # give the whole response.
        answer = text.strip()
    return answer

def resize_image(original_image, factor=28, min_pixels=4*28*28, max_pixels=3840*3840):
    """
    Resize an image or image size tuple to meet pixel count constraints while preserving aspect ratio.

    Returns:
        - If input is PIL.Image.Image: a resized PIL image.
        - If input is (width, height) tuple: a new (width, height) tuple.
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
        resized_image = original_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        return resized_image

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


# >>> CHANGED: re-encode to JPEG in memory (no disk write)
def encode_pil_image_to_base64(pil_image, *, fmt="JPEG", quality=90):
    """
    Re-encode a PIL image to the desired format (default JPEG) in-memory and return base64 string.
    This strips problematic PNG metadata (e.g., iCCP) implicitly when using JPEG.
    """
    img = pil_image.convert("RGB")  # ensure 3-channel
    buf = BytesIO()
    if fmt.upper() == "JPEG":
        # subsampling=0 keeps best chroma (near-lossless for text/lines)
        img.save(buf, format="JPEG", quality=quality, optimize=True, subsampling=0)
    else:
        # Fallback if you ever want PNG without metadata
        from PIL import PngImagePlugin
        pnginfo = PngImagePlugin.PngInfo()  # empty metadata
        img.save(buf, format="PNG", optimize=True, pnginfo=pnginfo)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def load_7b_model(model_path):
    engine_args = EngineArgs(
        model=model_path,
        max_model_len=32768,
        limit_mm_per_prompt={"image": 6},
        disable_mm_preprocessor_cache=True,
    )
    engine_args = asdict(engine_args)
    llm = LLM(**engine_args)
    return llm

def check_ratio_bbox_format(bbox):
    """
    Check whether a bounding box is a valid RATIO box [x0, y0, x1, y1] within [0, 1].
    """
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

    print(f"[INFO] Valid ratio bounding box: {bbox}")
    return True, "Bounding box format is valid."


def find_ratio_bboxes(outputs_string, enlarge_factor=1.0):
    """
    Parse <tool_call>...</tool_call> JSON and return a (possibly enlarged) ratio bbox in [0,1].
    """
    tool_call_pattern = r"<tool_call>(.*?)</tool_call>"
    tool_call_match = re.search(tool_call_pattern, outputs_string, re.DOTALL)
    if not tool_call_match:
        print("[WARNING] No tool_call found in outputs_string.")
        return None

    tool_call_content = tool_call_match.group(1).strip()
    try:
        tool_call_data = json.loads(tool_call_content)
        bbox_content = tool_call_data["arguments"]["bbox_2d"]
        x0, y0, x1, y1 = bbox_content
    except json.JSONDecodeError as e:
        print(f"[WARNING] Failed to parse tool_call JSON: {e}")
        return None
    except Exception as e:
        print(f"[WARNING] Unexpected tool_call structure: {e}")
        return None

    is_valid, error_msg = check_ratio_bbox_format([x0, y0, x1, y1])
    if not is_valid:
        print(f"[WARNING] Invalid bbox: {[x0, y0, x1, y1]} - {error_msg}")
        return None

    if enlarge_factor and enlarge_factor != 1.0:
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        bw = (x1 - x0) * enlarge_factor
        bh = (y1 - y0) * enlarge_factor
        # clamp in ratio space [0,1]
        x0 = max(0.0, cx - bw / 2.0)
        y0 = max(0.0, cy - bh / 2.0)
        x1 = min(1.0, cx + bw / 2.0)
        y1 = min(1.0, cy + bh / 2.0)
        # ensure still valid
        if not (x1 > x0 and y1 > y0):
            print("[WARNING] Enlarged bbox collapsed after clamping; using original bbox.")
            x0, y0, x1, y1 = bbox_content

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
    scaleup_factor: int = 2,
    enlarge_factor: float = 1.5,
    min_pixels: int = 4 * 28 * 28
) -> dict:
    """
    Always crop from the base (resized original) image.

    image_state keys:
      - 'base_img': the resized original PIL image (constant across rounds)
      - 'img':      the current *view* image (just for display/feeding next round)
      - 'abs_bbox': the current absolute bbox in base_img coordinates
    """
    base_img = image_state['base_img']

    ratio_bbox_zoom_in = find_ratio_bboxes(decoded_text, enlarge_factor)
    if ratio_bbox_zoom_in is None:
        return image_state

    parent_abs_bbox = image_state['abs_bbox']
    abs_bbox = map_ratio_to_abs(parent_abs_bbox, ratio_bbox_zoom_in)

    # ---- NEW: force integer pixel box ----
    abs_bbox = [
        int(round(abs_bbox[0])),
        int(round(abs_bbox[1])),
        int(round(abs_bbox[2])),
        int(round(abs_bbox[3]))
    ]
    # clamp to valid image bounds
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


def convert_raw_to_saved(message):
    # return a dict mapping round_i -> assistant text for each round
    response_dict = {}
    i = 1  # round one
    for item in message:
        if item.get("role") == "assistant":
            for content_item in item.get("content", []):
                if content_item.get("type") == "text":
                    response_dict[f"round_{i}"] = content_item.get("text", "")
                    i += 1
                    break  # one text per assistant round
    return response_dict

def save_cropped_img(base64_image, save_img_folder, round_idx):
    save_img_path = os.path.join(save_img_folder, f"{round_idx}.jpg")
    os.makedirs(save_img_folder, exist_ok=True)
    image_data = base64.b64decode(base64_image)
    image = Image.open(BytesIO(image_data))
    image.save(save_img_path, 'JPEG')
    return save_img_path


def run_inference(llm, root_image_path,eval_cases_path, output_path):
    sampling_params = SamplingParams(max_tokens=512, temperature=0)
    result_cases = []

    with open(eval_cases_path, "r", encoding="utf-8") as f:
        eval_cases = json.load(f)
    for eval_case in eval_cases:
        # start fresh per case
        round_idx = 1  
        question = eval_case["question"]
        answer = eval_case["answer"]
        dataset = eval_case["dataset"]
        image_path = os.path.join(root_image_path, dataset, eval_case["image"])

        if not os.path.exists(image_path):
            # fallback to textvqa dataset
            image_path = os.path.join(root_image_path, "textvqa", eval_case["image"])

        first_round_user_input = f"Question: {question}" + FIRST_ROUND_PROMPT

        image_original = Image.open(image_path).convert('RGB')
        resized_image = resize_image(image_original)  # base image used for all crops

        base64_image = encode_pil_image_to_base64(resized_image)
        round_idx = 1
        # save_cropped_img(base64_image, save_img_folder, round_idx)
        message = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}},
                    {"type": "text", "text": first_round_user_input},
                ],
            },
        ]

        original_width, original_height = resized_image.size
        image_state = {
            "base_img": resized_image,                      # keep base image
            "img": resized_image,                           # current view for the next round
            "abs_bbox": [0, 0, original_width, original_height],  # bbox in base coords
        }


        while round_idx <= MAX_ROUND_NUMBER:
            output = llm.chat(message, sampling_params)
            generated_text = output[0].outputs[0].text
            if "<tool_call>" in generated_text:
                try:
                    image_state = do_crop(
                        image_state,
                        generated_text,
                        scaleup_factor=1,
                        enlarge_factor=1.0,
                        min_pixels=4*28*28
                    )
                except Exception as e:
                    raise RuntimeError("Cropping failed.") from e # Then use the last round image again.

                base64_image = encode_pil_image_to_base64(image_state["img"])
                # save_cropped_img(base64_image, save_img_folder, round_idx)
                message.extend([
                    {"role": "assistant", "content": [{"type": "text", "text": generated_text}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}},
                            {"type": "text", "text": LATER_ROUND_PROMPT},
                        ],
                    },
                ])
                round_idx += 1
            else:
                message.extend([{"role": "assistant", "content": [{"type": "text", "text": generated_text}]}])
                # In evaluation mode, only save the final answer
                predicted_answer = extract_answer(generated_text)
                result_case = {
                    "question": question,
                    "answer": answer,
                    "img_path": image_path,
                    "predicted_answer": predicted_answer,
                    "round_num": round_idx,
                    "dataset": dataset,
                }
                result_cases.append(result_case)

                break

        # message now is a dictionary storing responses from the assistant in each round.
        # saved_rounds = convert_raw_to_saved(message)
        # outputs.append({"case_index": case_index, "round_responses": saved_rounds})

        

    # write outputs into output path
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(outputs, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    # vanilla_model_path = "/path/to/visreason/Model/Qwen2.5-VL-7B-Instruct"
    merged_model_path = "/path/to/visreason/Model/Qwen2.5-VL-7B-SFT-baseline-merged-single-epoch"
    
    # need to change for every test set.
    eval_cases_path = "/path/to/visreason/Datasets/eval_cases.json"
    output_path = "/path/to/visreason/Results/eval_cases_response.json"

    llm = load_7b_model(merged_model_path)  
    run_inference(llm, eval_cases_path, output_path) 