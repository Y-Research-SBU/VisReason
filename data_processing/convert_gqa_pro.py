import json
import os
import re
from tqdm import tqdm

input_json = "/path/to/visreason/Visual-CoT-Data-refine/train/gqa/merged_dataset.json"
output_json = "/path/to/visreason/Exp/dataset-refine/gqa.json"
# input_json = "/path/to/visreason/Exp/mini_dataset/gqa.json"
# output_json = "/path/to/visreason/Exp/converted_gqa.json"

SYSTEM_PROMPT = "You are a helpful assistant.\n\n# Tools\nYou may call one or more functions to assist with the user query.\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\":\"image_zoom_in_tool\",\"description\":\"Zoom in on a specific region of an image by cropping it based on a RATIO-BASED bounding box (bbox_2d). IMPORTANT: All coordinates must be ratios between 0 and 1, not absolute pixel values.\",\"parameters\":{\"properties\":{\"bbox_2d\":{\"type\":\"array\",\"items\":{\"type\":\"number\"}, \"minItems\":4,\"maxItems\":4,\"description\":\"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner. IMPORTANT: x1 < x2 and y1 < y2, and all values MUST be ratios between 0 and 1 (not pixel coordinates).\"}},\"required\":[\"bbox_2d\"], \"type\":\"object\" },\"args_format\": \"Format the arguments as a JSON object.\"}}\n</tools>\n\nFor the function call, return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"

FIRST_ROUND_PROMPT = " Answer the question by iteratively zooming into the most relevant area needed. In each round, Think first, while giving your reasoning details, explicitly mention spatial information for each salient object or object relevant to the answer. For every such object, provide its ratio-based bounding box and depth prediction in the format: ([x1, y1, x2, y2], depth) after its name; if a tighter crop is required, call image_zoom_in_tool once to further crop the current image; if the area is already sufficient, output the final answer. IMPORTANT: Each cropping operation works on the image you currently see. Formatting rules (must follow strictly): wrap your reasoning in <think>...</think>; if further zoom-in is needed, output exactly one <tool_call>...</tool_call> block; if the area is clear enough, output the final answer in <answer>...</answer>; do not mix <answer> with <tool_call> in the same step; output nothing outside these tags."

LATER_ROUND_PROMPT = "Think first, while giving your reasoning details, explicitly mention spatial information for each salient object or object relevant to the answer. For every such object, provide its ratio-based bounding box and depth prediction in the format: ([x1, y1, x2, y2], depth) after its name; if a tighter crop is required, call image_zoom_in_tool once to further crop the current image; if the area is already sufficient, output the final answer. IMPORTANT: Each cropping operation works on the image you currently see, which is the result of the previous round's cropping. Formatting rules (must follow strictly): wrap your reasoning in <think>...</think>; if further zoom-in is needed, output exactly one <tool_call>...</tool_call> block; if the area is clear enough, output the final answer in <answer>...</answer>; do not mix <answer> with <tool_call> in the same step; output nothing outside these tags."

ZOOM_IN_THOUGHT_FIRST = "The current image I am viewing is not enough to answer "
ZOOM_IN_THOUGHT_ONE = "The current cropped image I am viewing is not enough to answer "
ZOOM_IN_THOUGHT_TWO = "The current cropped image I am viewing is enough to answer "
THOUGHT = "The current image is easy to answer "
IDENTIFY_BBOX_THOUGHT_FIRST = "I need to zoom in on the current image using the area specified by ratio-based bounding box:"
IDENTIFY_BBOX_THOUGHT = "I need to zoom in on the current cropped image using the area specified by ratio-based bounding box:"
CONFIRM_BBOX_THOUGHT = "That is why I select the area specified by ratio-based bounding box: "


def _get_question_case_insensitive(d: dict) -> str:
    for k in d.keys():
        if k.lower() == "question":
            val = d.get(k)
            return "" if val is None else str(val)
    return ""


def _question_dirname(q: str, max_len: int = 60) -> str:
    q = (q or "").lower()
    q = q.replace("/", " ").replace("\\", " ")
    q = re.sub(r'[^a-z0-9]+', '_', q)
    q = re.sub(r'_+', '_', q).strip('_')
    if len(q) > max_len:
        q = q[:max_len].rstrip('_')
    return q or "no_question"


def CALL_TOOL_THOUGHT(item, i):
    area = item[f"round{i}"][f"r{i}_answer"]["area"]
    return (
        "<tool_call>\n"
        f'{{"name": "image_zoom_in_tool", "arguments": {{"bbox_2d": {json.dumps(area, ensure_ascii=False)}}}}}\n'
        "</tool_call>"
    )


# ---- MAIN ----
dataset_name = "gqa"
original_img_folder_path = f"/path/to/hf_cache/hub/datasets--deepcs233--Visual-CoT/cot_images_tar_split/cot_image_data/{dataset_name}"
cropped_img_folder_path = f"/path/to/visreason/Exp/Cropped_imgs/{dataset_name}"
# original_img_folder_path = "/path/to/hf_cache/hub/datasets--deepcs233--Visual-CoT/cot_images_tar_split/cot_image_data/gqa"
# cropped_img_folder_path = "/path/to/visreason/Exp/Cropped_gqa"


with open(input_json, "r", encoding="utf-8") as f:
    original_items = json.load(f)

converted_items = []
missing_round_images = 0
missing_final_images = 0

for original_item in tqdm(original_items):
    converted_item = {"messages": [], "images": []}
    converted_item["messages"].append({"role": "system", "content": SYSTEM_PROMPT})

    # ===== NEW: Check whether any non-null round exists; if all are null, answer directly using the final reasoning =====
    has_any_round = any(
        (k.startswith("round") and (original_item.get(k) is not None))
        for k in original_item.keys()
    )

    i = 1
    if not has_any_round:
        # Simple sample: a single round only; the user sends the image + question, and the assistant directly outputs <think> + <answer> without triggering any cropping
        converted_item["messages"].append(
            {"role": "user", "content": f"<image> Question: {original_item['question']}{FIRST_ROUND_PROMPT}"}
        )
        converted_item["messages"].append({
            "role": "assistant",
            "content": (
                "<think> " + original_item["final_reasoning_grounded"] + " " +
                THOUGHT + '"' + str(original_item["question"]) + '".' +
                "</think>\n<answer>" + original_item["answer"] + "</answer>"
            )
        })
    else:
        # ===== The original multi-round logic remains unchanged =====
        while True:
            round_key = f"round{i}"

            # USER
            if i == 1:
                converted_item["messages"].append(
                    {"role": "user", "content": f"<image> Question: {original_item['question']}{FIRST_ROUND_PROMPT}"}
                )
            else:
                converted_item["messages"].append({"role": "user", "content": "<image>\n" + LATER_ROUND_PROMPT})

            # ASSISTANT
            if round_key in original_item and original_item[round_key] is not None:
                r = original_item[round_key][f"r{i}_answer"]
                desc = r.get("description_grounded", "")
                area = r.get("area", [])
                reasoning = r.get("reasoning_grounded", "")
                if i == 1:
                    think = (
                        "<think> " + desc + " " + ZOOM_IN_THOUGHT_FIRST + '"' + str(original_item["question"]) + '". ' +
                        IDENTIFY_BBOX_THOUGHT_FIRST + " " +
                        json.dumps(area, ensure_ascii=False) + ". " + reasoning + " " + CONFIRM_BBOX_THOUGHT + json.dumps(area, ensure_ascii=False) + "." + " </think>\n"
                    )
                else:
                    think = (
                        "<think> " + desc + " " + ZOOM_IN_THOUGHT_ONE + '"' + str(original_item["question"]) + '". ' +
                        IDENTIFY_BBOX_THOUGHT + " " +
                        json.dumps(area, ensure_ascii=False) + ". " + reasoning + " " + CONFIRM_BBOX_THOUGHT + json.dumps(area, ensure_ascii=False) + "." + " </think>\n"
                    )
                converted_item["messages"].append(
                    {"role": "assistant", "content": think + CALL_TOOL_THOUGHT(original_item, i)}
                )
                i += 1
            else:
                gt = original_item.get("gt_in_final_crop_ratio")
                if gt is not None:
                    if i == 1:
                        think = (
                            "<think> " + ZOOM_IN_THOUGHT_FIRST + '"' + str(original_item["question"]) + '". ' +
                            IDENTIFY_BBOX_THOUGHT_FIRST + " " + json.dumps(gt, ensure_ascii=False) + "." + " </think>\n"
                        )
                    else:
                        think = (
                            "<think> " + ZOOM_IN_THOUGHT_ONE + '"' + str(original_item["question"]) + '". ' +
                            IDENTIFY_BBOX_THOUGHT + " " + json.dumps(gt, ensure_ascii=False) + "." + " </think>\n"
                        )
                    tool = (
                        "<tool_call>\n"
                        f'{{"name": "image_zoom_in_tool", "arguments": {{"bbox_2d": {json.dumps(gt, ensure_ascii=False)}}}}}\n'
                        "</tool_call>"
                    )
                    converted_item["messages"].append({"role": "assistant", "content": think + tool})
                break

        # final round (kept for the multi-round case)
        converted_item["messages"].append({"role": "user", "content": "<image>\n" + LATER_ROUND_PROMPT})
        converted_item["messages"].append({
            "role": "assistant",
            "content": (
                "<think> " + original_item["final_reasoning_grounded"] + " " +
                ZOOM_IN_THOUGHT_TWO + '"' + str(original_item["question"]) + '".' +
                "</think>\n<answer>" + original_item["answer"] + "</answer>")
        })

    # ===== The image path logic remains unchanged =====
    original_img_path = os.path.join(original_img_folder_path, original_item["image"])
    converted_item["images"].append(original_img_path)

    q_text = _get_question_case_insensitive(original_item)
    q_dir = _question_dirname(q_text)
    stem, ext = os.path.splitext(original_item["image"])
    image_rel_out = stem if ext.lower() in [".png", ".jpg", ".jpeg"] else original_item["image"]
    cropped_img_dir = os.path.join(cropped_img_folder_path, image_rel_out, q_dir)

    if has_any_round:
        # round images
        valid_round_idxs = []
        for k, v in original_item.items():
            if k.startswith("round") and v is not None:
                try:
                    valid_round_idxs.append(int(k[5:]))
                except ValueError:
                    pass
        for ridx in sorted(set(valid_round_idxs)):
            cropped_img_path = os.path.join(cropped_img_dir, f"round_{ridx}.jpg")
            if os.path.exists(cropped_img_path):
                converted_item["images"].append(cropped_img_path)
            else:
                missing_round_images += 1
                print(f"Warning: Round image not found: {cropped_img_path}")

        # final crop
        cropped_img_path = os.path.join(cropped_img_dir, "final_crop.jpg")
        if os.path.exists(cropped_img_path):
            converted_item["images"].append(cropped_img_path)
        else:
            missing_final_images += 1
            print(f"Warning: Final crop image not found: {cropped_img_path}")

    converted_items.append(converted_item)

# write
with open(output_json, "w", encoding="utf-8") as f:
    json.dump(converted_items, f, ensure_ascii=False, indent=2)

print("="*60)
print("MISSING IMAGES SUMMARY")
print("="*60)
print(f"{dataset_name}:")
print(f"  - Missing round images: {missing_round_images}")
print(f"  - Missing final images: {missing_final_images}")
print(f"  - Total missing: {missing_round_images + missing_final_images}")
print("="*60)
