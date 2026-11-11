# YOLO26 v2: improving rare local vehicles

**Motivation.** YOLO26 v1 recognises only 3 of 26 qingqis and 3 of 9 donkey carts in the test set. 137 of the 145 training images that contain a qingqi come from 7 video sequences, and there are only 52 donkey-cart boxes in the whole training set. v2 adds varied examples of both classes.

## Pipeline
```mermaid
flowchart LR
    A["Street clips<br/>(new locations)"] --> B["Step 1<br/>frames every 2 s<br/>dedup + test-set filter<br/>v1 pre-labels"]
    B --> C["Step 2<br/>label correction<br/>in Roboflow"]
    C --> D["Step 3<br/>train v2 with the v1 recipe<br/>+ rare-class oversampling"]
    D --> E["Compare v1 vs v2<br/>on Subset B and<br/>held-out new clips"]
```

| Step | Notebook / tool | What it does |
|---|---|---|
| 0 | data collection | 20-60 s roadside clips from many locations, mostly daytime, vehicles seen from the side and at angles. Target: 300+ qingqi and 200+ donkey-cart boxes. Benchmark videos are never used |
| 1 | `step1_frames_prelabel_colab.ipynb` | extracts a frame every 2 s, removes near-duplicates and any frame that is a near-copy of a Subset B image (perceptual hash), pre-labels with v1, exports priority and remaining frames in YOLO format |
| 2 | Roboflow | corrects every box using the annotation guide; exports YOLOv8 format without resizing or augmentation |
| 3 | `step2_train_eval_yolo26_v2_colab.ipynb` | merges the original 833 images with the new data (split by clip), trains v2 with the v1 recipe plus rare-class oversampling, selects the confidence threshold on validation only, and compares v1 and v2 on Subset B (bootstrap CI, Wilcoxon) and on the held-out new clips |

Other notebooks: `demo_video_yolo_colab.ipynb` (tracking demo on new clips) and `demo_both_models_colab.ipynb` (YOLO26 tracking with Qwen2-VL counts every 2 s).

## Evaluation notes
- Subset B is left untouched, so v2 results are directly comparable with v1, GPT-4o and Claude.
- v2 changes two things at once (new data and oversampling); both are reported together.
- The held-out set of new clips is small, so results on it are indicative.
