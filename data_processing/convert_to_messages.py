import json

input_json = ["/path/to/visreason/Datasets/Visual-CoT/train/cub/merged_dataset_fix.json",
             "/path/to/visreason/Datasets/Visual-CoT/train/docvqa/merged_dataset_fix.json",
             "/path/to/visreason/Datasets/Visual-CoT/train/dude/merged_dataset_fix.json",
             "/path/to/visreason/Datasets/Visual-CoT/train/flickr30k/merged_dataset_fix.json",
             "/path/to/visreason/Datasets/Visual-CoT/train/openimages/merged_dataset_fix.json",
             "/path/to/visreason/Datasets/Visual-CoT/train/sroie/merged_dataset_fix.json",
             "/path/to/visreason/Datasets/Visual-CoT/train/textvqa/merged_dataset_fix.json",
             "/path/to/visreason/Datasets/Visual-CoT/train/visual7w/merged_dataset_fix.json",
             "/path/to/visreason/Datasets/Visual-CoT/train/vsr/merged_dataset_fixed.json"]

output_json = ["/path/to/visreason/Exp/dataset/Converted_cub.json",
             "/path/to/visreason/Exp/dataset/Converted_docvqa.json",
             "/path/to/visreason/Exp/dataset/Converted_dude.json",
             "/path/to/visreason/Exp/dataset/Converted_flickr30k.json",
             "/path/to/visreason/Exp/dataset/Converted_openimages.json",
             "/path/to/visreason/Exp/dataset/Converted_sroie.json",
             "/path/to/visreason/Exp/dataset/Converted_textvqa.json",
             "/path/to/visreason/Exp/dataset/Converted_visual7w.json",
             "/path/to/visreason/Exp/dataset/Converted_vsr.json"]

SYSTEM_PROMPT = "You are a helpful assistant.\n\n# Tools\nYou may call one or more functions to assist with the user query.\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\":\"image_zoom_in_tool\",\"description\":\"Zoom in on a specific region of an image by cropping it based on a bounding box (bbox_2d) and an optional object label.\",\"parameters\":{\"properties\":{\"bbox_2d\":{\"type\":\"array\",\"items\":{\"type\":\"number\"},\"minItems\":4,\"maxItems\":4,\"description\":\"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner.\"},\"label\":{\"type\":\"string\",\"description\":\"The name or label of the object in the specified bounding box (optional).\"}},\"required\":[\"bbox_2d\"], \"type\":\"object\"},\"args_format\": \"Format the arguments as a JSON object.\"}}\n</tools>\n\nFor the function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"
FIRST_ROUND_PROMPT = " Answer the question by iteratively zooming into the smallest, most relevant area needed. In each round, think first; if a tighter crop is required, call image_zoom_in_tool once to further crop the current image; if the area is already sufficient, output the final answer. IMPORTANT: Each cropping operation works on the image you currently see. Formatting rules (must follow strictly): wrap your reasoning in <think>...</think>; if further zoom-in is needed, output exactly one <tool_call>...</tool_call> block; if the area is clear enough, output the final answer in <answer>...</answer>; do not mix <answer> with <tool_call> in the same step; output nothing outside these tags."
LATER_ROUND_PROMPT = "Think first; if a tighter crop is required, call image_zoom_in_tool once to further crop the current image; if the area is already sufficient, output the final answer. IMPORTANT: Each cropping operation works on the image you currently see, which is the result of the previous round's cropping. Formatting rules (must follow strictly): wrap your reasoning in <think>...</think>; if further zoom-in is needed, output exactly one <tool_call>...</tool_call> block; if the area is clear enough, output the final answer in <answer>...</answer>; do not mix <answer> with <tool_call> in the same step; output nothing outside these tags."
ZOOM_IN_THOUGHT_FIRST = "The current image I am viewing is not enough to answer "
ZOOM_IN_THOUGHT_ONE = "The current cropped image I am viewing is not enough to answer "
ZOOM_IN_THOUGHT_TWO = "The current cropped image I am viewing is enough to answer "
IDENTIFY_BBOX_THOUGHT = "I need to zoom in on the current cropped image using the area specified by ratio-based bounding box:"
CONFIRM_BBOX_THOUGHT = "That is why I select the area specified by ratio-based bounding box: "

def CALL_TOOL_THOUGHT(item, i):
    area = item[f"round{i}"][f"r{i}_answer"]["area"]
    return (
        "<tool_call>\n"
        f'{{"name": "image_zoom_in_tool", "arguments": {{"bbox_2d": {json.dumps(area, ensure_ascii=False)}}}}}\n'
        "</tool_call>"
    )

# Process each input file
for input_file, output_file in zip(input_json, output_json):
    print(f"Processing {input_file} -> {output_file}")
    
    with open(input_file, "r", encoding="utf-8") as f:
        original_items = json.load(f)

    converted_items = []

    for original_item in original_items:
        converted_item = {}
        converted_item = {"messages":[],"images":[]}
        converted_item["messages"].append({"role":"system", "content":SYSTEM_PROMPT})
        
        i = 1
        while True:
            round_key = f"round{i}"

            # USER
            if i == 1:
                converted_item["messages"].append({"role":"user", "content": f"<image> Question: {original_item['question']}{FIRST_ROUND_PROMPT}"})
            if i > 1:
                converted_item["messages"].append({"role":"user", "content": "<image>\n" + LATER_ROUND_PROMPT})

            # ASSISTANT
            if round_key in original_item and original_item[round_key] is not None:
                r = original_item[round_key][f"r{i}_answer"]
                desc = r.get("description", "")
                area = r.get("area", [])
                reasoning = r.get("reasoning", "")
                if i == 1:
                    think = (
                        "<think> " + desc + " " + ZOOM_IN_THOUGHT_FIRST + '"' + str(original_item["question"]) + '". ' +
                        IDENTIFY_BBOX_THOUGHT + " " +
                        json.dumps(area, ensure_ascii=False) + ". " + reasoning + " " + CONFIRM_BBOX_THOUGHT + json.dumps(area, ensure_ascii=False) + "." + " </think>\n"
                    )
                else:
                    think = (
                        "<think> " + desc + " " + ZOOM_IN_THOUGHT_ONE + '"' + str(original_item["question"]) + '". ' +
                        IDENTIFY_BBOX_THOUGHT + " " +
                        json.dumps(area, ensure_ascii=False) + ". " + reasoning + " " + CONFIRM_BBOX_THOUGHT + json.dumps(area, ensure_ascii=False) + "." + " </think>\n"
                    )
                
                converted_item["messages"].append({"role": "assistant", "content": think + CALL_TOOL_THOUGHT(original_item, i)})
                i += 1
                
            else:
                gt = original_item.get("gt_in_final_crop_ratio")
                if gt is not None:
                    if i == 1:
                        think = (
                            "<think> " + ZOOM_IN_THOUGHT_FIRST + '"' + str(original_item["question"]) + '". ' +
                            IDENTIFY_BBOX_THOUGHT + " "  + json.dumps(gt, ensure_ascii=False) + "." + " </think>\n"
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

        # last round (using GT)
        converted_item["messages"].append({"role": "user", "content": "<image>\n" + LATER_ROUND_PROMPT})
        converted_item["messages"].append({
            "role": "assistant",
            "content": (
                "<think> " + original_item["final_reasoning"] + " " + ZOOM_IN_THOUGHT_TWO + '"' + str(original_item["question"]) + '".' +
                 "</think>\n<answer>" + original_item["answer"] + "</answer>")})

        converted_items.append(converted_item)

    # write into output_json
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(converted_items, f, ensure_ascii=False, indent=2)
    
    print(f"Completed {output_file}")