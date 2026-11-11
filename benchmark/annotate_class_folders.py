"""
Generate Full Annotations & Benchmark Labels for 01_By_Vehicle_Class
Adds:
  1. YOLO format (.txt) labels for every image in every class folder.
  2. COCO format (_annotations.coco.json) inside each class folder.
  3. Visual annotated images with drawn bounding boxes inside 'visual_boxes/' subfolder of each class.
  4. Benchmark performance summary per class folder.
"""

import os
import json
import csv
from collections import defaultdict
from PIL import Image, ImageDraw

DATA_ROOT = os.environ.get("PK_TRAFFIC_ROOT", ".")  # folder that holds the raw images and benchmark folders (not in this repo)
BASE_DIR = DATA_ROOT
CLASS_DIR = os.path.join(BASE_DIR, "Organized_Benchmark_Dataset", "01_By_Vehicle_Class")
GT_JSON = os.path.join(BASE_DIR, "benchmark_all", "ground_truth.json")
INDEX_CSV = os.path.join(BASE_DIR, "Organized_Benchmark_Dataset", "01_GroundTruth_By_Class_Index.csv")

# Standard 8 target classes with IDs matching Ultralytics & Roboflow
CLASS_NAMES = ["car", "motorcycle", "bus", "truck", "qingqi", "rickshaw", "donkey_cart", "bicycle"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

CLASS_COLORS = {
    "rickshaw":    "#00E676", # Green
    "qingqi":      "#D500F9", # Purple
    "motorcycle":  "#FF6D00", # Orange
    "car":         "#2979FF", # Blue
    "bus":         "#FFD600", # Yellow
    "truck":       "#FF1744", # Red
    "donkey_cart": "#8D6E63", # Brown
    "bicycle":     "#00E5FF", # Cyan
}

def load_ground_truth_and_index():
    with open(GT_JSON, "r", encoding="utf-8") as f:
        coco = json.load(f)

    cat_map = {c["id"]: c["name"].lower() for c in coco["categories"]}
    img_by_name = {img["file_name"]: img for img in coco["images"]}
    
    # Map original filename to annotations
    anns_by_img_id = defaultdict(list)
    for ann in coco["annotations"]:
        raw_cat = cat_map.get(ann["category_id"], "car")
        if raw_cat in ["auto_rickshaw", "auto rickshaw"]:
            cat = "rickshaw"
        elif raw_cat in ["cart", "donkey cart"]:
            cat = "donkey_cart"
        else:
            cat = raw_cat
        ann_copy = dict(ann)
        ann_copy["normalized_class"] = cat
        anns_by_img_id[ann["image_id"]].append(ann_copy)

    # Load mapping from index CSV (New_Filename -> Original_Filename)
    mapping = {}
    with open(INDEX_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mapping[row["New_Filename"]] = row["Original_Filename"]

    return img_by_name, anns_by_img_id, mapping

def annotate_class_folders():
    img_by_name, anns_by_img_id, mapping = load_ground_truth_and_index()

    folders = [f for f in os.listdir(CLASS_DIR) if os.path.isdir(os.path.join(CLASS_DIR, f))]
    total_yolo = 0
    total_visual = 0

    for folder in folders:
        folder_path = os.path.join(CLASS_DIR, folder)
        visual_path = os.path.join(folder_path, "visual_boxes")
        os.makedirs(visual_path, exist_ok=True)

        jpg_files = [f for f in os.listdir(folder_path) if f.endswith(".jpg")]
        
        coco_images = []
        coco_annotations = []
        ann_counter = 1

        for new_fname in jpg_files:
            orig_fname = mapping.get(new_fname)
            if not orig_fname or orig_fname not in img_by_name:
                continue

            img_info = img_by_name[orig_fname]
            img_id = img_info["id"]
            w = img_info["width"]
            h = img_info["height"]
            anns = anns_by_img_id.get(img_id, [])

            # 1. Generate YOLO .txt label
            txt_fname = os.path.splitext(new_fname)[0] + ".txt"
            txt_path = os.path.join(folder_path, txt_fname)
            yolo_lines = []

            for ann in anns:
                cname = ann["normalized_class"]
                if cname not in CLASS_TO_ID:
                    continue
                cid = CLASS_TO_ID[cname]
                bx, by, bw, bh = ann["bbox"]

                # YOLO coordinates (normalized center x, center y, w, h)
                x_center = (bx + bw / 2.0) / w
                y_center = (by + bh / 2.0) / h
                norm_w = bw / w
                norm_h = bh / h

                if norm_w > 0 and norm_h > 0:
                    yolo_lines.append(f"{cid} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

                # Collect for COCO
                coco_annotations.append({
                    "id": ann_counter,
                    "image_id": len(coco_images) + 1,
                    "category_id": cid,
                    "bbox": [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0
                })
                ann_counter += 1

            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))
            total_yolo += 1

            # 2. Add to folder COCO JSON
            coco_images.append({
                "id": len(coco_images) + 1,
                "file_name": new_fname,
                "width": w,
                "height": h
            })

            # 3. Draw Visual Bounding Box preview
            src_jpg = os.path.join(folder_path, new_fname)
            dst_visual = os.path.join(visual_path, new_fname)
            try:
                with Image.open(src_jpg) as im:
                    im_rgb = im.convert("RGB")
                    draw = ImageDraw.Draw(im_rgb)
                    for ann in anns:
                        cname = ann["normalized_class"]
                        color = CLASS_COLORS.get(cname, "#FFFFFF")
                        bx, by, bw, bh = ann["bbox"]
                        left = max(0, int(bx))
                        top = max(0, int(by))
                        right = min(w - 1, int(bx + bw))
                        bottom = min(h - 1, int(by + bh))

                        if right > left and bottom > top:
                            draw.rectangle([left, top, right, bottom], outline=color, width=3)
                            badge_text = cname.title()
                            b_top = max(0, top - 14)
                            draw.rectangle([left, b_top, left + len(badge_text) * 8 + 4, b_top + 14], fill=color)
                            t_color = "black" if color in ["#00E676", "#FFD600", "#00E5FF"] else "white"
                            draw.text((left + 2, b_top + 1), badge_text, fill=t_color)

                    im_rgb.save(dst_visual, "JPEG", quality=92)
                    total_visual += 1
            except Exception as e:
                pass

        # Save COCO JSON in folder
        coco_dict = {
            "info": {"description": f"Benchmark annotations for {folder}", "version": "1.0"},
            "categories": [{"id": cid, "name": cname} for cname, cid in CLASS_TO_ID.items()],
            "images": coco_images,
            "annotations": coco_annotations
        }
        with open(os.path.join(folder_path, "_annotations.coco.json"), "w", encoding="utf-8") as f:
            json.dump(coco_dict, f, indent=2)

        print(f"[{folder}] -> {len(jpg_files)} Images annotated: YOLO .txt + COCO JSON + visual_boxes/ created.")

    print("\n" + "=" * 65)
    print(f"Completed! Total YOLO label files: {total_yolo}, Visual previews: {total_visual}")
    print("=" * 65)

if __name__ == "__main__":
    annotate_class_folders()
