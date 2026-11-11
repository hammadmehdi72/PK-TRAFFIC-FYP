# YOLO26 v2: teaching the model qingqi and donkey carts

Why v1 misses them: 137 of the 145 training images with a qingqi come from 7 video sequences, and there are only 52 donkey-cart boxes in total. The model needs **varied** examples, not more training on the same ones.

## Step 0. Collect clips (most important)
* Phone clips of 20-60 s from roadsides or footbridges, in **many different places**: Ichhra, Anarkali, Shahdara, Ferozepur Road, Data Darbar, the old city, Raiwind Road. Aim for 20+ clips.
* Mostly daytime, a few at dusk or night. Hold the phone steady and record vehicles from the side or at an angle (not only from behind).
* Free Pexels / Pixabay clips are fine. **Never** use a benchmark video.
* Target: about 300+ qingqi boxes and 200+ donkey-cart boxes in total.
* Put everything in Google Drive `MyDrive/FYP_colab/new_videos/`.

## Step 1. `step1_frames_prelabel_colab.ipynb` (about 10 min)
Takes a frame every 2 s, drops near-identical frames and any near-copy of a benchmark image, and draws draft boxes with v1. Saves `new_frames_PRIORITY_prelabeled.zip` and `new_frames_REST_prelabeled.zip` to Drive.

## Step 2. Fix the boxes in Roboflow (the slow part, 2-4 days for two people)
Upload the zips to a new Roboflow project, fix every box (rules are at the end of the step 1 notebook), generate a version **without resize or augmentation**, export as **YOLOv8**, rename to `new_labels_roboflow.zip`, and put it in `MyDrive/FYP_colab`.

## Step 3. `step2_train_eval_yolo26_v2_colab.ipynb` (about 2-3 hours)
Also needs `yolo_dataset_v2.zip` (from `Desktop\FYP\roboflow`), `yolo26_best.pt` and `qwen_eval_dataset.zip` in `MyDrive/FYP_colab`.
Trains v2 with the same recipe as v1, keeps whole new clips aside as a qingqi / donkey-cart test set, picks the threshold on validation only, and compares v1 and v2 on Subset B (paper protocol, bootstrap CI, Wilcoxon) and on the new held-out clips.
Send back `yolo26v2_summary.txt` and `yolo26v2_metrics.csv`.

## For the paper / defense
* Subset B stays untouched, so v2 numbers are directly comparable with v1 and with GPT-4o / Claude.
* Report v2 **next to** v1. v2 changes two things (new data + oversampling); say so.
* The new held-out clip set is small: call it indicative.
