# Dataset annotations (PK-Traffic-1280)

This folder holds the annotations only. **The images, with YOLO and COCO labels and per-image metadata, are on Kaggle: [PK-Traffic-1280](https://www.kaggle.com/datasets/hammadmehdi12/pk-traffic-1280).** Subset C images are CC BY 4.0; the Subset A and B images come from public web images and YouTube driving videos, belong to their owners, and are shared there for non-commercial research and teaching only.

| Path | Format | Content |
|---|---|---|
| `train_val_labels_yolo/train/` | YOLO txt | 694 training images (Subsets A and C) |
| `train_val_labels_yolo/valid/` | YOLO txt | 139 validation images (3 Subset C sequences not used for training) |
| `train_val_labels_yolo/test/` | YOLO txt | 44 images from the Roboflow export's own test split; not used for any result in the paper |
| `subsetB_ground_truth.json` | COCO json | ground-truth boxes for the Subset B test frames (`PK_BENCH_<city>_<DAY/NIGHT>_<n>.jpg`) |
| `subsetC_annotations.coco.json` | COCO json | Subset C: 425 high-density frames, 20,161 boxes |
| `annotation_guide.pdf` | PDF | labelling rules used for all subsets |

**YOLO class index:** `0 bicycle, 1 bus, 2 car, 3 donkey_cart, 4 motorcycle, 5 qingqi, 6 rickshaw, 7 truck`

Each YOLO line is `class x_center y_center width height`, normalised to 0-1. Label file names match the original image names from the Roboflow export.

**Labelling rules (summary):** label a vehicle when at least 30% of it is visible; a motorcycle pulling a passenger or cargo carriage is one *qingqi* box; carts pulled by donkeys, horses or by hand are *donkey cart*. See `annotation_guide.pdf` for the full rules.
