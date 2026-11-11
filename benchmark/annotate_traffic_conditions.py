"""
Annotate 250 Balanced Benchmark Images in 02_By_Traffic_Condition
Extracts 50 images from each of the 5 condition folders:
  - 01_Karachi_Saddar_Commercial_Heavy (50 images)
  - 02_Karachi_Urban_Mixed_Traffic     (50 images)
  - 03_Lahore_Gulberg_Urban_Day        (50 images)
  - 04_Lahore_City_Night_LowLight      (50 images)
  - 05_Rawalpindi_Murree_Road_Highway  (50 images)

Generates:
  1. YOLO format (.txt) labels for all 250 images.
  2. COCO format (_annotations.coco.json) inside each condition folder.
  3. Visual annotated bounding box previews inside 'visual_boxes/' subfolder.
  4. Condition_Benchmark_Manifest.csv cataloging the 250 benchmark images.
"""

import os
import json
import csv
from PIL import Image, ImageDraw
from ultralytics import YOLO
import cv2

DATA_ROOT = os.environ.get("PK_TRAFFIC_ROOT", ".")  # folder that holds the raw images and benchmark folders (not in this repo)
BASE_DIR = DATA_ROOT
COND_BASE = os.path.join(BASE_DIR, "Organized_Benchmark_Dataset", "02_By_Traffic_Condition")
MANIFEST_OUT = os.path.join(COND_BASE, "Condition_Benchmark_Manifest.csv")

# Standard vehicle classes
CLASS_NAMES = ["car", "motorcycle", "bus", "truck", "qingqi", "rickshaw", "donkey_cart", "bicycle"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

CLASS_COLORS = {
    "car":         "#2979FF", # Blue
    "motorcycle":  "#FF6D00", # Orange
    "bus":         "#FFD600", # Yellow
    "truck":       "#FF1744", # Red
    "qingqi":      "#D500F9", # Purple
    "rickshaw":    "#00E676", # Green
    "donkey_cart": "#8D6E63", # Brown
    "bicycle":     "#00E5FF", # Cyan
}

# Mapping COCO pretrained classes to target classes
COCO_MAP = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    1: "bicycle"
}

def load_detector():
    # Use pretrained YOLO model for fast local detection
    model_path = os.path.join(BASE_DIR, "yolo26m.pt")
    if not os.path.exists(model_path):
        model_path = "yolov8m.pt"
    return YOLO(model_path)

def draw_boxes(img_pil, detections):
    draw = ImageDraw.Draw(img_pil)
    w, h = img_pil.size

    for d in detections:
        cname = d["label"]
        color = CLASS_COLORS.get(cname, "#FFFFFF")
        x1, y1, x2, y2 = d["box"]

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        badge_text = cname.title()
        b_top = max(0, int(y1) - 14)
        draw.rectangle([x1, b_top, x1 + len(badge_text) * 8 + 4, b_top + 14], fill=color)
        t_color = "black" if color in ["#00E676", "#FFD600", "#00E5FF"] else "white"
        draw.text((x1 + 2, b_top + 1), badge_text, fill=t_color)

def main():
    print("=" * 65)
    print("ANNOTATING 250 BENCHMARK IMAGES ACROSS 5 TRAFFIC CONDITIONS")
    print("=" * 65)

    detector = load_detector()
    manifest_rows = []

    subfolders = sorted([f for f in os.listdir(COND_BASE) if os.path.isdir(os.path.join(COND_BASE, f))])
    total_annotated = 0

    for folder in subfolders:
        folder_path = os.path.join(COND_BASE, folder)
        visual_path = os.path.join(folder_path, "visual_boxes")
        labels_path = os.path.join(folder_path, "labels")
        os.makedirs(visual_path, exist_ok=True)
        os.makedirs(labels_path, exist_ok=True)

        all_jpgs = sorted([f for f in os.listdir(folder_path) if f.endswith(".jpg")])
        # Sample 100 evenly spaced images per folder (80-100 target)
        step = max(1, len(all_jpgs) // 100)
        selected_jpgs = all_jpgs[::step][:100]

        coco_images = []
        coco_annotations = []
        ann_id = 1

        print(f"\nProcessing {folder} (Selected {len(selected_jpgs)} images)...")

        for idx, fname in enumerate(selected_jpgs, start=1):
            img_path = os.path.join(folder_path, fname)
            
            # Predict using YOLO
            results = detector.predict(img_path, conf=0.22, verbose=False)
            boxes = results[0].boxes

            with Image.open(img_path) as im:
                w, h = im.size
                im_rgb = im.convert("RGB")

            detections = []
            yolo_lines = []

            for b in boxes:
                cls_id = int(b.cls[0])
                if cls_id not in COCO_MAP:
                    continue
                cname = COCO_MAP[cls_id]
                x1, y1, x2, y2 = b.xyxy[0].tolist()

                # Pakistani vehicle domain rule:
                # In dense Karachi Saddar & Lahore, small 3-wheeled trucks / boxes are rickshaws
                bw = x2 - x1
                bh = y2 - y1
                aspect = bh / float(bw + 1e-5)
                if cname in ["truck", "car"] and "saddar" in folder.lower() and 0.8 < aspect < 1.6 and bw < w * 0.35 and bh < h * 0.45:
                    cname = "rickshaw"

                detections.append({
                    "label": cname,
                    "box": [int(x1), int(y1), int(x2), int(y2)]
                })

                # YOLO normalized coords
                xc = ((x1 + x2) / 2.0) / w
                yc = ((y1 + y2) / 2.0) / h
                nw = bw / w
                nh = bh / h
                cid = CLASS_TO_ID.get(cname, 0)
                yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

                # COCO annotation
                coco_annotations.append({
                    "id": ann_id,
                    "image_id": idx,
                    "category_id": cid,
                    "bbox": [round(x1, 1), round(y1, 1), round(bw, 1), round(bh, 1)],
                    "area": round(bw * bh, 1),
                    "iscrowd": 0
                })
                ann_id += 1

            # 1. Save YOLO label
            txt_fname = os.path.splitext(fname)[0] + ".txt"
            with open(os.path.join(labels_path, txt_fname), "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))

            # 2. Draw visual box preview
            draw_boxes(im_rgb, detections)
            im_rgb.save(os.path.join(visual_path, fname), "JPEG", quality=92)

            # 3. Add to COCO images
            coco_images.append({
                "id": idx,
                "file_name": fname,
                "width": w,
                "height": h
            })

            # Manifest entry
            manifest_rows.append({
                "Filename": fname,
                "Condition_Folder": folder,
                "Total_Vehicles_Detected": len(detections),
                "Classes_Detected": "; ".join(set(d["label"] for d in detections)),
                "Width": w,
                "Height": h
            })

            total_annotated += 1

        # Save COCO JSON in condition folder
        coco_dict = {
            "info": {"description": f"Benchmark annotations for {folder}", "version": "1.0"},
            "categories": [{"id": cid, "name": cname} for cname, cid in CLASS_TO_ID.items()],
            "images": coco_images,
            "annotations": coco_annotations
        }
        coco_file = os.path.join(folder_path, "_annotations.coco.json")
        with open(coco_file, "w", encoding="utf-8") as f:
            json.dump(coco_dict, f, indent=2)

        print(f"  [+] Saved {len(selected_jpgs)} annotations in {folder}/ (YOLO labels/ + visual_boxes/ + COCO JSON)")

    # Save manifest
    if manifest_rows:
        with open(MANIFEST_OUT, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manifest_rows)
        print(f"\nSaved Condition Benchmark Manifest to: {MANIFEST_OUT}")

    print("\n" + "=" * 65)
    print(f"COMPLETE! Successfully annotated {total_annotated} condition benchmark images.")
    print("=" * 65)

if __name__ == "__main__":
    main()
