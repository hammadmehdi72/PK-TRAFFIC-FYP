"""
Automated AI Annotation Pipeline for Pakistani Traffic Dataset
Classes:
  0: car
  1: motorcycle
  2: auto_rickshaw
  3: cycle_rickshaw
  4: bus
  5: truck
  6: qingqi
  7: van
  8: cart

Outputs:
  - COCO JSON: annotated_dataset/_annotations.coco.json
  - YOLO Labels: annotated_dataset/labels/<image_name>.txt
  - YOLO Config: annotated_dataset/data.yaml
  - Visual Previews: annotated_dataset/previews/<image_name>.jpg
  - Checkpoint Cache: annotated_dataset/checkpoint_detections.json
"""

import os
import sys
import time
import json
import traceback
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont
import google.generativeai as genai

# ==================== CONFIGURATION ====================
API_KEY        = "AQ.Ab8RN6Lb4hFmqVf9ZgEv2SAzHm9R0s3bfYP5HlQgs-yKMXFuRQ"
MODEL_NAME     = "gemini-3.6-flash"
DATA_ROOT = os.environ.get("PK_TRAFFIC_ROOT", ".")  # folder that holds the raw images and benchmark folders (not in this repo)
IMAGES_DIR     = os.path.join(DATA_ROOT, r"images")
OUTPUT_DIR     = os.path.join(DATA_ROOT, r"annotated_dataset")

LABELS_DIR     = os.path.join(OUTPUT_DIR, "labels")
PREVIEWS_DIR   = os.path.join(OUTPUT_DIR, "previews")
CHECKPOINT_FILE = os.path.join(OUTPUT_DIR, "checkpoint_detections.json")
COCO_FILE      = os.path.join(OUTPUT_DIR, "_annotations.coco.json")
YOLO_YAML_FILE = os.path.join(OUTPUT_DIR, "data.yaml")

CLASS_NAMES = [
    "car",
    "motorcycle",
    "auto_rickshaw",
    "cycle_rickshaw",
    "bus",
    "truck",
    "qingqi",
    "van",
    "cart"
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

CLASS_COLORS = {
    "car":            "#2979FF", # Blue
    "motorcycle":     "#FF6D00", # Bright Orange
    "auto_rickshaw":  "#00E676", # Bright Green
    "cycle_rickshaw": "#FF4081", # Pink
    "bus":            "#00E5FF", # Cyan
    "truck":          "#FF1744", # Red
    "qingqi":         "#D500F9", # Purple
    "van":            "#FFD600", # Yellow
    "cart":           "#8D6E63", # Brown
}

PROMPT = """You are an expert computer vision annotator for a research dataset on Pakistani traffic.
Detect all vehicles visible in this image according to these 9 specific classes:

1. car: Private cars, sedans, hatchbacks, SUVs.
2. motorcycle: All two-wheeled motorbikes and scooters.
3. auto_rickshaw: Standard three-wheeled passenger rickshaws (yellow, green, black cabin).
4. cycle_rickshaw: Pedal-powered passenger or cargo rickshaws with bicycle frame.
5. bus: Full-size public buses, coaches, minibuses.
6. truck: Cargo trucks, freight lorries, container trucks, Bedford decorated trucks, flatbed loaders.
7. qingqi: Motorcycle-based 6-passenger or cargo carrier (distinctive motorcycle front welded to a rear passenger cabin).
8. van: Suzuki Bolan, minivans, microbuses, delivery Carry vans.
9. cart: Animal-drawn carts (donkey, horse, bullock) and human-pushed hand carts.

Strict Annotation Guidelines:
- Tight bounding boxes around the full extent of the vehicle.
- For motorcycles, do not make boxes too wide; hug the bike/rider contour.
- If a vehicle is cut off at the edge of the image, include it ONLY if at least 30% is visible.
- If partially occluded, draw the box around the entire visible part of the vehicle.
- Do NOT annotate pedestrians, animals, or non-vehicle objects.

Return ONLY a valid JSON array:
[
  {
    "box_2d": [ymin, xmin, ymax, xmax],
    "label": "<exact_class_name>"
  }
]
Note: Coordinates must be normalized integers from 0 to 1000.
"""

def setup_environment():
    genai.configure(api_key=API_KEY)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LABELS_DIR, exist_ok=True)
    os.makedirs(PREVIEWS_DIR, exist_ok=True)

def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: could not read checkpoint: {e}")
    return {}

def save_checkpoint(data):
    temp_file = CHECKPOINT_FILE + ".tmp"
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(temp_file, CHECKPOINT_FILE)

def draw_visual_preview(img, detections, output_path):
    draw_img = img.copy()
    draw = ImageDraw.Draw(draw_img)
    w, h = draw_img.size

    for d in detections:
        box = d.get("box_2d", [])
        if len(box) != 4:
            continue
        ymin, xmin, ymax, xmax = box
        left = int(xmin * w / 1000)
        right = int(xmax * w / 1000)
        top = int(ymin * h / 1000)
        bottom = int(ymax * h / 1000)

        label = d.get("label", "unknown").lower()
        color = CLASS_COLORS.get(label, "#FFFFFF")

        # Draw bounding rectangle
        draw.rectangle([left, top, right, bottom], outline=color, width=3)

        # Label banner
        text = label
        try:
            text_bbox = draw.textbbox((left, top), text)
            tw = text_bbox[2] - text_bbox[0] + 6
            th = text_bbox[3] - text_bbox[1] + 4
        except Exception:
            tw, th = len(text) * 8, 14

        banner_top = max(0, top - th)
        banner_bottom = banner_top + th
        draw.rectangle([left, banner_top, left + tw, banner_bottom], fill=color)
        text_color = "black" if color in ["#00E676", "#FFD600", "#00E5FF"] else "white"
        draw.text((left + 3, banner_top + 1), text, fill=text_color)

    draw_img.save(output_path, quality=92)

def save_yolo_txt(detections, width, height, output_path):
    lines = []
    for d in detections:
        label = d.get("label", "").lower()
        if label not in CLASS_TO_ID:
            continue
        cls_id = CLASS_TO_ID[label]
        ymin, xmin, ymax, xmax = d["box_2d"]

        x_min_norm = xmin / 1000.0
        x_max_norm = xmax / 1000.0
        y_min_norm = ymin / 1000.0
        y_max_norm = ymax / 1000.0

        x_center = (x_min_norm + x_max_norm) / 2.0
        y_center = (y_min_norm + y_max_norm) / 2.0
        bw = x_max_norm - x_min_norm
        bh = y_max_norm - y_min_norm

        if bw > 0 and bh > 0:
            lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))

def export_coco_json(checkpoint, all_images_meta):
    coco = {
        "info": {
            "description": "Pakistani Traffic Dataset - AI Annotated",
            "date_created": datetime.now().isoformat(),
            "version": "1.0"
        },
        "categories": [
            {"id": i, "name": name, "supercategory": "vehicle"}
            for i, name in enumerate(CLASS_NAMES)
        ],
        "images": [],
        "annotations": []
    }

    ann_id = 1
    for img_id, (fname, meta) in enumerate(all_images_meta.items(), start=1):
        coco["images"].append({
            "id": img_id,
            "file_name": fname,
            "width": meta["width"],
            "height": meta["height"]
        })

        dets = checkpoint.get(fname, {}).get("detections", [])
        w, h = meta["width"], meta["height"]

        for d in dets:
            label = d.get("label", "").lower()
            if label not in CLASS_TO_ID:
                continue
            cat_id = CLASS_TO_ID[label]
            ymin, xmin, ymax, xmax = d["box_2d"]

            left = (xmin / 1000.0) * w
            top = (ymin / 1000.0) * h
            bw = ((xmax - xmin) / 1000.0) * w
            bh = ((ymax - ymin) / 1000.0) * h
            area = bw * bh

            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_id,
                "bbox": [round(left, 2), round(top, 2), round(bw, 2), round(bh, 2)],
                "area": round(area, 2),
                "iscrowd": 0
            })
            ann_id += 1

    with open(COCO_FILE, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2)
    print(f"\n[COCO] Exported {len(coco['annotations'])} annotations across {len(coco['images'])} images to {COCO_FILE}")

def export_yolo_yaml():
    yaml_content = f"""path: {OUTPUT_DIR}
train: images
val: images

names:
"""
    for i, name in enumerate(CLASS_NAMES):
        yaml_content += f"  {i}: {name}\n"

    with open(YOLO_YAML_FILE, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"[YOLO] Generated data.yaml at {YOLO_YAML_FILE}")

def run_pipeline():
    setup_environment()
    export_yolo_yaml()
    model = genai.GenerativeModel(MODEL_NAME, generation_config={"response_mime_type": "application/json"})

    valid_exts = (".jpg", ".jpeg", ".png", ".webp")
    image_files = sorted([f for f in os.listdir(IMAGES_DIR) if f.lower().endswith(valid_exts)])
    total_images = len(image_files)

    print("=" * 65)
    print(f"PAKISTANI TRAFFIC VEHICLE ANNOTATION PIPELINE")
    print(f"Total images found: {total_images}")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Target classes ({len(CLASS_NAMES)}): {', '.join(CLASS_NAMES)}")
    print("=" * 65, flush=True)

    checkpoint = load_checkpoint()
    all_images_meta = {}

    processed_count = 0
    total_vehicles_found = 0

    for idx, fname in enumerate(image_files, start=1):
        img_path = os.path.join(IMAGES_DIR, fname)
        label_path = os.path.join(LABELS_DIR, os.path.splitext(fname)[0] + ".txt")
        preview_path = os.path.join(PREVIEWS_DIR, fname)

        try:
            with Image.open(img_path) as im:
                w, h = im.size
                all_images_meta[fname] = {"width": w, "height": h}
        except Exception as e:
            print(f"[{idx}/{total_images}] Skipping corrupt image {fname}: {e}", flush=True)
            continue

        if fname in checkpoint and "detections" in checkpoint[fname]:
            detections = checkpoint[fname]["detections"]
            if not os.path.exists(label_path):
                save_yolo_txt(detections, w, h, label_path)
            if not os.path.exists(preview_path):
                with Image.open(img_path) as im:
                    draw_visual_preview(im, detections, preview_path)
            total_vehicles_found += len(detections)
            processed_count += 1
            if idx % 25 == 0 or idx == total_images:
                print(f"[CACHE] Processed {idx}/{total_images} ({(idx/total_images)*100:.1f}%) | Total vehicles: {total_vehicles_found}", flush=True)
            continue

        retries = 0
        max_retries = 5
        backoff = 4
        detections = []
        success = False

        while retries < max_retries and not success:
            try:
                with Image.open(img_path) as im:
                    response = model.generate_content([PROMPT, im])
                raw_json = response.text.strip()
                dets = json.loads(raw_json)

                valid_dets = []
                for d in dets:
                    if "box_2d" in d and "label" in d and len(d["box_2d"]) == 4:
                        lbl = str(d["label"]).strip().lower()
                        if lbl in CLASS_TO_ID:
                            valid_dets.append({"box_2d": d["box_2d"], "label": lbl})

                detections = valid_dets
                success = True

            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "quota" in err_str.lower() or "resourceexhausted" in err_str.lower():
                    print(f"[{idx}/{total_images}] Rate limit reached. Backing off for {backoff}s...", flush=True)
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 60)
                    retries += 1
                else:
                    print(f"[{idx}/{total_images}] Error on {fname}: {e}. Retrying in {backoff}s...", flush=True)
                    time.sleep(backoff)
                    retries += 1

        checkpoint[fname] = {
            "detections": detections,
            "count": len(detections),
            "annotated_at": datetime.now().isoformat()
        }
        save_checkpoint(checkpoint)

        save_yolo_txt(detections, w, h, label_path)

        try:
            with Image.open(img_path) as im:
                draw_visual_preview(im, detections, preview_path)
        except Exception as e:
            pass

        total_vehicles_found += len(detections)
        processed_count += 1

        print(f"[{idx}/{total_images}] ({idx/total_images*100:.1f}%) {fname} -> {len(detections)} vehicles (Total: {total_vehicles_found})", flush=True)
        time.sleep(2.0)

    print("\n" + "=" * 65)
    print("Exporting final COCO dataset...", flush=True)
    export_coco_json(checkpoint, all_images_meta)

    print("\n================ PIPELINE COMPLETE ================")
    print(f"Successfully processed: {processed_count}/{total_images} images")
    print(f"Total vehicles annotated: {total_vehicles_found}")
    print(f"COCO file: {COCO_FILE}")
    print(f"YOLO labels folder: {LABELS_DIR}")
    print(f"Visual previews folder: {PREVIEWS_DIR}")
    print("=" * 65, flush=True)

if __name__ == "__main__":
    run_pipeline()
