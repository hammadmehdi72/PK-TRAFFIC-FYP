import os
import json
import re
import csv
import shutil
import cv2
from collections import defaultdict, Counter

DATA_ROOT = os.environ.get("PK_TRAFFIC_ROOT", ".")  # folder that holds the raw images and benchmark folders (not in this repo)
SOURCE_COCO = os.path.join(DATA_ROOT, r"Traffic classification.coco\test\_annotations.coco.json")
SOURCE_IMG_DIR = os.path.join(DATA_ROOT, r"Traffic classification.coco\test")
BENCH_DIR = os.path.join(DATA_ROOT, r"benchmark_traffic_roboflow")

IMAGES_DIR = os.path.join(BENCH_DIR, "images")
LABELS_DIR = os.path.join(BENCH_DIR, "labels")
PREVIEWS_DIR = os.path.join(BENCH_DIR, "previews")

os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(LABELS_DIR, exist_ok=True)
os.makedirs(PREVIEWS_DIR, exist_ok=True)

# Unified standard 8 classes
CLASS_NAMES = ["car", "motorcycle", "auto_rickshaw", "bus", "truck", "qingqi", "donkey_cart", "bicycle"]

# Roboflow Category ID to Unified Class ID
ROBO_TO_UNIFIED = {
    3: 0, # Car -> car
    8: 1, # motorcycle -> motorcycle
    6: 2, # Rickshaw -> auto_rickshaw
    2: 3, # Bus -> bus
    7: 4, # Truck -> truck
    5: 5, # Qingqi -> qingqi
    4: 6, # Donkey Cart -> donkey_cart
    1: 7  # Bicycle -> bicycle
}

# OpenCV BGR Color map for previews
COLOR_MAP = {
    0: (235, 99, 37),   # car -> Blue (RGB: 37, 99, 235)
    1: (12, 88, 234),   # motorcycle -> Orange (RGB: 234, 88, 12)
    2: (74, 163, 22),   # auto_rickshaw -> Green (RGB: 22, 163, 74)
    3: (199, 132, 2),   # bus -> Sky Blue (RGB: 2, 132, 199)
    4: (38, 38, 220),   # truck -> Red (RGB: 220, 38, 38)
    5: (211, 38, 192),  # qingqi -> Magenta (RGB: 192, 38, 211)
    6: (9, 83, 180),    # donkey_cart -> Amber / Brown (RGB: 180, 83, 9)
    7: (212, 182, 6)    # bicycle -> Cyan (RGB: 6, 182, 212)
}

print(f"Loading annotations from: {SOURCE_COCO}...")
with open(SOURCE_COCO, "r", encoding="utf-8") as f:
    coco = json.load(f)

img_by_id = {img["id"]: img for img in coco["images"]}
anns_by_img = defaultdict(list)
for ann in coco["annotations"]:
    if ann["category_id"] in ROBO_TO_UNIFIED:
        anns_by_img[ann["image_id"]].append(ann)

# Group images by video sequence
seq_groups = defaultdict(list)
for img in coco["images"]:
    fn = img["file_name"]
    seq = fn.split("_frame")[0]
    frame_num = int(re.search(r"frame(\d+)", fn).group(1))
    
    # Check if has rare classes (Donkey Cart = 4, Qingqi = 5, Bicycle = 1 in Roboflow)
    cats_in_img = {a["category_id"] for a in anns_by_img[img["id"]]}
    has_rare = bool(cats_in_img & {1, 4, 5})
    
    seq_groups[seq].append({
        "img_id": img["id"],
        "orig_fn": fn,
        "frame_num": frame_num,
        "width": img["width"],
        "height": img["height"],
        "has_rare": has_rare
    })

for s in seq_groups:
    seq_groups[s].sort(key=lambda x: x["frame_num"])

# Deduplicate with adaptive sampling:
# Always preserve ALL frames containing Donkey Cart, Qingqi, or Bicycle.
# For others, maintain at least an 8-frame gap to eliminate identical static burst duplicates.
selected_items = []
for s, frames in sorted(seq_groups.items()):
    last_kept_frame = -999
    for f in frames:
        if f["has_rare"]:
            selected_items.append(f)
            last_kept_frame = f["frame_num"]
        elif f["frame_num"] - last_kept_frame >= 8:
            selected_items.append(f)
            last_kept_frame = f["frame_num"]

print(f"Selected {len(selected_items)} deduplicated, diverse frames out of {len(coco['images'])} original.")

# Prepare new benchmark structures
new_coco = {
    "info": {
        "description": "Benchmark Ready Pakistani Traffic Dataset (Deduplicated & Unified)",
        "version": "1.0",
        "year": 2026,
        "contributor": "FYP Team (Hammad Mehdi & Anique Bhatti)",
        "date_created": "2026-09-23"
    },
    "images": [],
    "annotations": [],
    "categories": [{"id": i, "name": name, "supercategory": "vehicle"} for i, name in enumerate(CLASS_NAMES)]
}

manifest_rows = []
new_ann_id = 1
total_boxes = Counter()

print("Processing, renaming, and generating YOLO labels & previews...")

for new_idx, item in enumerate(selected_items, 1):
    new_fn = f"PK_BENCH_TEST_{new_idx:04d}.jpg"
    new_base = f"PK_BENCH_TEST_{new_idx:04d}"
    orig_fn = item["orig_fn"]
    src_path = os.path.join(SOURCE_IMG_DIR, orig_fn)
    dst_img_path = os.path.join(IMAGES_DIR, new_fn)
    label_path = os.path.join(LABELS_DIR, f"{new_base}.txt")
    preview_path = os.path.join(PREVIEWS_DIR, f"{new_base}_preview.jpg")

    w, h = item["width"], item["height"]

    # 1. Copy image with clean sequential name
    shutil.copyfile(src_path, dst_img_path)

    # 2. Add to clean COCO
    new_coco["images"].append({
        "id": new_idx,
        "file_name": new_fn,
        "width": w,
        "height": h
    })

    # Read image for preview drawing
    preview_img = cv2.imread(src_path)

    # 3. Process annotations
    img_anns = anns_by_img.get(item["img_id"], [])
    # Sort largest to smallest for clean preview drawing
    img_anns_sorted = sorted(img_anns, key=lambda a: a["bbox"][2] * a["bbox"][3], reverse=True)

    img_class_counts = Counter()

    with open(label_path, "w", encoding="utf-8") as lf:
        for ann in img_anns:
            r_cat = ann["category_id"]
            if r_cat not in ROBO_TO_UNIFIED:
                continue
            u_cls = ROBO_TO_UNIFIED[r_cat]
            img_class_counts[u_cls] += 1
            total_boxes[u_cls] += 1

            bx, by, bw, bh = ann["bbox"]
            
            # Add to COCO JSON
            new_coco["annotations"].append({
                "id": new_ann_id,
                "image_id": new_idx,
                "category_id": u_cls,
                "bbox": [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0
            })
            new_ann_id += 1

            # Convert to YOLO normalized format: [class cx cy nw nh]
            cx = (bx + bw / 2.0) / w
            cy = (by + bh / 2.0) / h
            nw = bw / w
            nh = bh / h
            lf.write(f"{u_cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

    # Draw previews
    for ann in img_anns_sorted:
        r_cat = ann["category_id"]
        if r_cat not in ROBO_TO_UNIFIED:
            continue
        u_cls = ROBO_TO_UNIFIED[r_cat]
        cname = CLASS_NAMES[u_cls]
        color = COLOR_MAP[u_cls]

        bx, by, bw, bh = ann["bbox"]
        x1, y1 = int(round(bx)), int(round(by))
        x2, y2 = int(round(bx + bw)), int(round(by + bh))
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        cv2.rectangle(preview_img, (x1, y1), (x2, y2), color, 4)

        font_scale = 0.75
        font_thickness = 2
        (tw, th), _ = cv2.getTextSize(cname, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        cv2.rectangle(preview_img, (x1, max(0, y1 - th - 10)), (min(w - 1, x1 + tw + 10), y1), color, -1)
        cv2.putText(preview_img, cname, (x1 + 5, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)

    cv2.imwrite(preview_path, preview_img, [cv2.IMWRITE_JPEG_QUALITY, 85])

    manifest_rows.append({
        "new_filename": new_fn,
        "original_filename": orig_fn,
        "sequence": orig_fn.split("_frame")[0],
        "frame_number": item["frame_num"],
        "car": img_class_counts[0],
        "motorcycle": img_class_counts[1],
        "auto_rickshaw": img_class_counts[2],
        "bus": img_class_counts[3],
        "truck": img_class_counts[4],
        "qingqi": img_class_counts[5],
        "donkey_cart": img_class_counts[6],
        "bicycle": img_class_counts[7],
        "total_annotations": sum(img_class_counts.values())
    })

    if new_idx % 50 == 0 or new_idx == len(selected_items):
        print(f"Processed [{new_idx:3d}/{len(selected_items)}] images...")

# 4. Save clean _annotations.coco.json
coco_out = os.path.join(BENCH_DIR, "_annotations.coco.json")
with open(coco_out, "w", encoding="utf-8") as f:
    json.dump(new_coco, f, indent=2)

# 5. Save data.yaml for YOLO
yaml_path = os.path.join(BENCH_DIR, "data.yaml")
with open(yaml_path, "w", encoding="utf-8") as f:
    f.write(f"""# Ultralytics YOLO Configuration
path: {BENCH_DIR}
train: images
val: images
test: images

nc: 8
names:
  0: car
  1: motorcycle
  2: auto_rickshaw
  3: bus
  4: truck
  5: qingqi
  6: donkey_cart
  7: bicycle
""")

# 6. Save benchmark manifest CSV
csv_manifest_path = os.path.join(BENCH_DIR, "benchmark_manifest.csv")
with open(csv_manifest_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
    writer.writeheader()
    writer.writerows(manifest_rows)

print("\n" + "="*65)
print("     BENCHMARK-READY DATASET SUCCESSFULLY GENERATED!     ")
print("="*65)
print(f"Location:           {BENCH_DIR}")
print(f"Total Clean Images: {len(new_coco['images'])} (renamed PK_BENCH_TEST_0001.jpg ..)")
print(f"Total Annotations:  {len(new_coco['annotations']):,}")
print("\nClass Distribution:")
for cid, cname in enumerate(CLASS_NAMES):
    print(f"  [{cid}] {cname:15s}: {total_boxes[cid]:5d} boxes")
print(f"\nFiles generated:")
print(f"  - Images:         {IMAGES_DIR}")
print(f"  - YOLO Labels:    {LABELS_DIR}")
print(f"  - Visual Previews:{PREVIEWS_DIR}")
print(f"  - COCO JSON:      {coco_out}")
print(f"  - YOLO YAML:      {yaml_path}")
print(f"  - Manifest CSV:   {csv_manifest_path}")
print("="*65)
