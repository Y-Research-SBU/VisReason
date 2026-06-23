#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image
from tqdm import tqdm



# Change here.

LOG_PATH = "/path/to/visreason/Exp/logs/crop_all.log"

img_folder_paths = [
    "/path/to/hf_cache/hub/datasets--deepcs233--Visual-CoT/cot_images_tar_split/cot_image_data/cub",
    "/path/to/hf_cache/hub/datasets--deepcs233--Visual-CoT/cot_images_tar_split/cot_image_data/docvqa",
    "/path/to/hf_cache/hub/datasets--deepcs233--Visual-CoT/cot_images_tar_split/cot_image_data/dude",
    "/path/to/hf_cache/hub/datasets--deepcs233--Visual-CoT/cot_images_tar_split/cot_image_data/flickr30k",
    "/path/to/hf_cache/hub/datasets--deepcs233--Visual-CoT/cot_images_tar_split/cot_image_data/gqa",
    "/path/to/hf_cache/hub/datasets--deepcs233--Visual-CoT/cot_images_tar_split/cot_image_data/openimages",
    "/path/to/hf_cache/hub/datasets--deepcs233--Visual-CoT/cot_images_tar_split/cot_image_data/sroie",
    "/path/to/hf_cache/hub/datasets--deepcs233--Visual-CoT/cot_images_tar_split/cot_image_data/textvqa",
    "/path/to/hf_cache/hub/datasets--deepcs233--Visual-CoT/cot_images_tar_split/cot_image_data/visual7w",
    "/path/to/hf_cache/hub/datasets--deepcs233--Visual-CoT/cot_images_tar_split/cot_image_data/vsr",
    # textcap uses textvqa images
    "/path/to/hf_cache/hub/datasets--deepcs233--Visual-CoT/cot_images_tar_split/cot_image_data/textvqa",
]

origin_dataset_jsons = [
    "/path/to/visreason/Datasets/Visual-CoT/train/cub/merged_dataset_filtered.json",
    "/path/to/visreason/Datasets/Visual-CoT/train/docvqa/merged_dataset_filtered.json",
    "/path/to/visreason/Datasets/Visual-CoT/train/dude/merged_dataset_filtered.json",
    "/path/to/visreason/Datasets/Visual-CoT/train/flickr30k/merged_dataset_filtered.json",
    "/path/to/visreason/Datasets/Visual-CoT/train/gqa/merged_dataset_filtered.json",
    "/path/to/visreason/Datasets/Visual-CoT/train/openimages/merged_dataset_filtered.json",
    "/path/to/visreason/Datasets/Visual-CoT/train/sroie/merged_dataset_filtered.json",
    "/path/to/visreason/Datasets/Visual-CoT/train/textvqa/merged_dataset_filtered.json",
    "/path/to/visreason/Datasets/Visual-CoT/train/visual7w/merged_dataset_filtered.json",
    "/path/to/visreason/Datasets/Visual-CoT/train/vsr/merged_dataset_filtered.json",
    "/path/to/visreason/Datasets/Visual-CoT/train/textcap/merged_dataset_filtered.json",
]

out_roots = [
    "/path/to/visreason/Exp/Cropped_imgs/cub",
    "/path/to/visreason/Exp/Cropped_imgs/docvqa",
    "/path/to/visreason/Exp/Cropped_imgs/dude",
    "/path/to/visreason/Exp/Cropped_imgs/flickr30k",
    "/path/to/visreason/Exp/Cropped_imgs/gqa",
    "/path/to/visreason/Exp/Cropped_imgs/openimages",
    "/path/to/visreason/Exp/Cropped_imgs/sroie",
    "/path/to/visreason/Exp/Cropped_imgs/textvqa",
    "/path/to/visreason/Exp/Cropped_imgs/visual7w",
    "/path/to/visreason/Exp/Cropped_imgs/vsr",
    "/path/to/visreason/Exp/Cropped_imgs/textcap",
]

# Change here.
MAX_WORKERS = min(32, (os.cpu_count() or 8) * 4)

# JPEG quality for saved crops
JPEG_QUALITY = 95


os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
logging.basicConfig(
    filename=LOG_PATH,
    filemode="a",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

DATASET_NAMES = [
    "cub", "docvqa", "dude", "flickr30k", "gqa",
    "openimages", "sroie", "textvqa", "visual7w", "vsr", "textcap"
]


# ---------- helpers ----------
def map_ratio_to_abs(parent_abs_box, ratio_box):
    px1, py1, px2, py2 = parent_abs_box
    W = px2 - px1
    H = py2 - py1
    rx1, ry1, rx2, ry2 = ratio_box
    return [px1 + rx1 * W, py1 + ry1 * H, px1 + rx2 * W, py1 + ry2 * H]


def clamp_sort_to_image(abs_box, W, H, to_int=True):
    x1, y1, x2, y2 = abs_box
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    x1 = max(0, min(W, x1))
    x2 = max(0, min(W, x2))
    y1 = max(0, min(H, y1))
    y2 = max(0, min(H, y2))
    if to_int:
        x1 = int(round(x1))
        y1 = int(round(y1))
        x2 = int(round(x2))
        y2 = int(round(y2))
    return [x1, y1, x2, y2]


def verify_abs_box(img, abs_box):
    W, H = img.size
    box = clamp_sort_to_image(abs_box, W, H, to_int=True)
    if box[0] >= box[2] or box[1] >= box[3]:
        logging.warning(f"Empty/degenerate box {box}")
        return False
    return True


def _clean_ratio4(r):
    if not r or len(r) != 4:
        return None
    rx1, ry1, rx2, ry2 = [max(0.0, min(1.0, float(v))) for v in r]
    if not (0.0 <= rx1 < rx2 <= 1.0 and 0.0 <= ry1 < ry2 <= 1.0):
        return None
    return [rx1, ry1, rx2, ry2]


def crop_and_save(img, abs_box, save_path):
    W, H = img.size
    x1, y1, x2, y2 = clamp_sort_to_image(abs_box, W, H, to_int=True)
    out_dir = os.path.dirname(save_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    img.crop((x1, y1, x2, y2)).save(save_path, quality=JPEG_QUALITY)
    return True


def infer_dataset_name(json_path, out_root_path):
    name = os.path.basename(out_root_path.rstrip("/"))
    if name in DATASET_NAMES:
        return name
    for cand in DATASET_NAMES:
        if f"/{cand}/" in json_path:
            return cand
    return "unknown"


def _find_textvqa_root(_img_folder_paths):
    for p in _img_folder_paths:
        if p.rstrip("/").endswith("/textvqa"):
            return p
    return None


def _collect_round_indices(original_item):
    round_idxs = []
    for k, v in original_item.items():
        if k.startswith("round") and v is not None:
            try:
                round_idxs.append(int(k[5:]))
            except ValueError:
                pass
    return sorted(set(round_idxs))


def _resolve_origin_image_path(img_folder_path, image_rel, ds_name, textvqa_img_root):
    """Implements your textcap→textvqa fallback (and effectively tries textvqa for any miss)."""
    primary = os.path.join(img_folder_path, image_rel)
    if os.path.exists(primary):
        return primary
    if textvqa_img_root is not None:
        if (ds_name == "textcap") or True:  # mirrors your prior logic
            fb = os.path.join(textvqa_img_root, image_rel)
            if os.path.exists(fb):
                return fb
    return primary  # not found; will be handled by caller


def process_one_item(idx, original_item, img_folder_path, out_root, ds_name, textvqa_img_root):
    """Return (ok: bool, log_msg: str)."""
    try:
        image_rel = original_item.get("image")
        if not image_rel:
            return False, f"[{idx}] Missing 'image' key, skipping."

        origin_image_path = _resolve_origin_image_path(img_folder_path, image_rel, ds_name, textvqa_img_root)
        stem, ext = os.path.splitext(image_rel)
        image_rel_out = stem if ext.lower() in [".png", ".jpg", ".jpeg"] else image_rel

        if not os.path.exists(origin_image_path):
            return False, f"[{idx}] Image file missing: {origin_image_path}"

        with Image.open(origin_image_path) as img:
            img = img.convert("RGB")
            W, H = img.size

            # Start from full image window
            current_abs = [0, 0, W, H]
            item_dir = os.path.join(out_root, image_rel_out)

            # Iterate rounds
            for ridx in _collect_round_indices(original_item):
                round_key = f"round{ridx}"
                answer_key = f"r{ridx}_answer"
                rd = original_item.get(round_key)
                ans = rd.get(answer_key) if isinstance(rd, dict) else None
                area = _clean_ratio4(ans.get("area") if isinstance(ans, dict) else None)
                if area is not None:
                    abs_box = map_ratio_to_abs(current_abs, area)
                    if verify_abs_box(img, abs_box):
                        current_abs = abs_box
                # Save regardless (matching your original behavior)
                save_path = os.path.join(item_dir, f"round_{ridx}.jpg")
                crop_and_save(img, current_abs, save_path)

            # Final crop relative to the last window
            final_ratio = _clean_ratio4(original_item.get("gt_in_final_crop_ratio"))
            final_abs = current_abs
            if final_ratio is not None:
                cand = map_ratio_to_abs(current_abs, final_ratio)
                if verify_abs_box(img, cand):
                    final_abs = cand
            final_path = os.path.join(item_dir, "final_crop.jpg")
            crop_and_save(img, final_abs, final_path)

        return True, ""
    except Exception as e:
        return False, f"[{idx}] Error processing item ({original_item.get('image','?')}): {e}"


# ---------- main ----------
def main():
    textvqa_img_root = _find_textvqa_root(img_folder_paths)

    total_datasets = len(origin_dataset_jsons)
    logging.info(f"Starting cropping over {total_datasets} datasets.")

    for img_folder_path, origin_dataset_json, out_root in zip(img_folder_paths, origin_dataset_jsons, out_roots):
        ds_name = infer_dataset_name(origin_dataset_json, out_root)
        logging.info(f"=== Dataset: {ds_name} ===")

        # Load dataset json
        try:
            with open(origin_dataset_json, "r", encoding="utf-8") as f:
                original_items = json.load(f)
            logging.info(f"Loaded dataset JSON with {len(original_items)} items from {origin_dataset_json}")
        except Exception as e:
            logging.error(f"Failed to load JSON {origin_dataset_json}: {e}")
            continue

        items_done = 0
        errors = 0

        with tqdm(total=len(original_items), desc=f"Cropping:{ds_name}", unit="img", dynamic_ncols=True) as pbar:
            # Dispatch all items for this dataset
            futures = []
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                for idx, item in enumerate(original_items):
                    futures.append(
                        ex.submit(process_one_item, idx, item, img_folder_path, out_root, ds_name, textvqa_img_root)
                    )

                for fut in as_completed(futures):
                    ok, msg = fut.result()
                    if ok:
                        items_done += 1
                    else:
                        errors += 1
                        if msg:
                            logging.warning(msg)
                    pbar.update(1)
                    pbar.set_postfix(done=items_done, errors=errors)

        logging.info(f"[{ds_name}] Image cropping completed. Processed items: {items_done}, errors: {errors}")

    logging.info("All datasets completed.")


if __name__ == "__main__":
    main()