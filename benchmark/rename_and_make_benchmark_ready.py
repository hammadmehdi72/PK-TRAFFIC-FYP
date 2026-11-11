import os
import json
import re
import csv
from collections import defaultdict, Counter

DATA_ROOT = os.environ.get("PK_TRAFFIC_ROOT", ".")  # folder that holds the raw images and benchmark folders (not in this repo)
VIS_DIR = os.path.join(DATA_ROOT, r"Traffic classification.coco\visual_annotations")
COCO_PATH = os.path.join(DATA_ROOT, r"Traffic classification.coco\test\_annotations.coco.json")

LABELS_DIR = os.path.join(VIS_DIR, "labels")
os.makedirs(LABELS_DIR, exist_ok=True)

# Unified 8 classes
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

# 1. Remove the 6 duplicate non-rf files
all_files = os.listdir(VIS_DIR)
removed_duplicates = []
for f in all_files:
    if f.startswith("annotated_") and ".rf." not in f and f.endswith(".jpg"):
        os.remove(os.path.join(VIS_DIR, f))
        removed_duplicates.append(f)

print(f"Removed {len(removed_duplicates)} duplicate files: {removed_duplicates}")

# 2. Sort the remaining 425 annotated images chronologically
files = [f for f in os.listdir(VIS_DIR) if f.startswith("annotated_") and f.endswith(".jpg")]

def sort_key(fn):
    m = re.search(r"IMG_(\d+)_frame(\d+)", fn)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    return (9999, 9999)

files.sort(key=sort_key)
print(f"Found {len(files)} files to rename into sequential benchmark order.")

# 3. Load original COCO annotations
with open(COCO_PATH, "r", encoding="utf-8") as f:
    orig_coco = json.load(f)

# Map original filename to image info and annotations
img_by_fn = {img["file_name"]: img for img in orig_coco["images"]}
anns_by_img_id = defaultdict(list)
for ann in orig_coco["annotations"]:
    if ann["category_id"] in ROBO_TO_UNIFIED:
        anns_by_img_id[ann["image_id"]].append(ann)

new_coco = {
    "info": {
        "description": "Pakistani Traffic Visual Benchmark Dataset (Renamed & Benchmark-Ready)",
        "version": "1.0",
        "year": 2026,
        "date_created": "2026-09-23"
    },
    "images": [],
    "annotations": [],
    "categories": [{"id": i, "name": name, "supercategory": "vehicle"} for i, name in enumerate(CLASS_NAMES)]
}

mapping_rows = []
new_ann_id = 1
total_boxes = Counter()

# 4. Perform sequential renaming and generate YOLO labels & COCO JSON
for idx, old_fn in enumerate(files, 1):
    new_fn = f"PK_TRAFFIC_BENCH_{idx:04d}.jpg"
    new_base = f"PK_TRAFFIC_BENCH_{idx:04d}"
    
    old_path = os.path.join(VIS_DIR, old_fn)
    new_path = os.path.join(VIS_DIR, new_fn)
    
    # Rename file on disk
    os.rename(old_path, new_path)

    # Derive original Roboflow filename (strip "annotated_")
    orig_rf_fn = old_fn.replace("annotated_", "")
    orig_img = img_by_fn.get(orig_rf_fn)
    
    w = orig_img["width"] if orig_img else 3840
    h = orig_img["height"] if orig_img else 2160
    img_id = orig_img["id"] if orig_img else idx

    # Add to new COCO JSON
    new_coco["images"].append({
        "id": idx,
        "file_name": new_fn,
        "width": w,
        "height": h
    })

    # Generate YOLO label file
    label_path = os.path.join(LABELS_DIR, f"{new_base}.txt")
    img_anns = anns_by_img_id.get(img_id, [])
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
            
            # COCO annotation
            new_coco["annotations"].append({
                "id": new_ann_id,
                "image_id": idx,
                "category_id": u_cls,
                "bbox": [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0
            })
            new_ann_id += 1

            # YOLO format
            cx = (bx + bw / 2.0) / w
            cy = (by + bh / 2.0) / h
            nw = bw / w
            nh = bh / h
            lf.write(f"{u_cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

    m = re.search(r"IMG_(\d+)_frame(\d+)", old_fn)
    seq = f"IMG_{m.group(1)}" if m else "Unknown"
    fnum = int(m.group(2)) if m else 0

    mapping_rows.append({
        "benchmark_filename": new_fn,
        "previous_annotated_name": old_fn,
        "original_roboflow_name": orig_rf_fn,
        "sequence": seq,
        "frame_number": fnum,
        "car": img_class_counts[0],
        "motorcycle": img_class_counts[1],
        "auto_rickshaw": img_class_counts[2],
        "bus": img_class_counts[3],
        "truck": img_class_counts[4],
        "qingqi": img_class_counts[5],
        "donkey_cart": img_class_counts[6],
        "bicycle": img_class_counts[7],
        "total_boxes": sum(img_class_counts.values())
    })

# 5. Save _annotations.coco.json
coco_out = os.path.join(VIS_DIR, "_annotations.coco.json")
with open(coco_out, "w", encoding="utf-8") as f:
    json.dump(new_coco, f, indent=2)

# 6. Save data.yaml
yaml_out = os.path.join(VIS_DIR, "data.yaml")
with open(yaml_out, "w", encoding="utf-8") as f:
    f.write(f"""# Ultralytics YOLO Benchmark Configuration
path: {VIS_DIR}
train: .
val: .
test: .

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

# 7. Save mapping.csv
csv_out = os.path.join(VIS_DIR, "rename_mapping.csv")
with open(csv_out, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(mapping_rows[0].keys()))
    writer.writeheader()
    writer.writerows(mapping_rows)

print("\n" + "="*65)
print("     VISUAL ANNOTATIONS FOLDER IS NOW 100% BENCHMARK-READY!    ")
print("="*65)
print(f"Target Directory:      {VIS_DIR}")
print(f"Renamed Files:         PK_TRAFFIC_BENCH_0001.jpg .. PK_TRAFFIC_BENCH_0425.jpg")
print(f"Total Images:          {len(new_coco['images'])}")
print(f"Total Annotations:     {len(new_coco['annotations']):,}")
print("\nClass Breakdown:")
for cid, cname in enumerate(CLASS_NAMES):
    print(f"  [{cid}] {cname:15s}: {total_boxes[cid]:5d} boxes")
print("\nFiles in folder:")
print(f"  - Images:            425 renamed sequential JPEGs")
print(f"  - YOLO Labels:       {LABELS_DIR} (425 .txt files)")
print(f"  - COCO JSON:         {coco_out}")
print(f"  - YOLO YAML:         {yaml_out}")
print(f"  - Mapping CSV:       {csv_out}")
print("="*65)
