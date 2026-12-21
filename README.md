<div align="center">

# PK-Traffic
### Can AI count the vehicles on Pakistani streets?

**Benchmarking GPT-4o and Claude against fine-tuned Qwen2-VL and YOLO26 on Pakistani mixed traffic**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLO26](https://img.shields.io/badge/YOLO26m-fine--tuned-00C853)
![Qwen2-VL](https://img.shields.io/badge/Qwen2--VL--7B-LoRA-5A9BFF)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Final%20Year%20Project-FCCU%202026-F0B640)
[![Kaggle dataset](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/hammadmehdi12/pk-traffic-1280)

Final Year Project · Department of Computer Science · Forman Christian College (A Chartered University), Lahore
**Hammad Mehdi** (261039023) · **Anique Bhatti** (261903413) · Advisor: **Umber Nisar**

<img src="docs/assets/title.jpg" width="85%" alt="Title frame of the defense video">

</div>

---

## Highlights

| | |
|---|---|
| **New benchmark** | **PK-Traffic-1280**: 1,280 hand-labelled street images, **35,879 vehicles**, 8 classes, including auto-rickshaws, qingqis and donkey carts that COCO does not have |
| **Fine-tuning wins on counting error** | On 427 held-out images, YOLO26m has **13% lower counting error** than GPT-4o (MAE 0.452 vs 0.519); fine-tuned Qwen2-VL finds **88%** of vehicles vs GPT-4o's 60% |
| **Data-efficient** | Both fine-tuned models needed just **833 local images** and a single T4 GPU |
| **Working system** | A live detector app with tracking, count-once logic and heat maps, an 83-second defense video built from real model output, a 2-minute cartoon explainer with voice-over, and four poster designs |
| **Honest limits** | Qingqis remain hard for every model (best: 8 of 26); the next model (YOLO26 v2) targets exactly that |

**Think you can count better than the models?** [Play Beat the AI](https://hammadmehdi.site): open `BEAT_THE_AI.exe`, count each illustrated street in 4 seconds, and compare your score with the results below.

---

## Contents
1. [The problem](#the-problem)
2. [Dataset: PK-Traffic-1280](#dataset-pk-traffic-1280)
3. [Method](#method)
4. [Results](#results)
5. [Limitations](#limitations)
6. [Live detector app](#live-detector-app)
7. [The defense video: how we made it](#the-defense-video-how-we-made-it)
8. [The cartoon explainer and posters](#the-cartoon-explainer-and-posters)
9. [What comes next](#what-comes-next)
10. [Repository layout](#repository-layout)
11. [Reproducing the results](#reproducing-the-results)
12. [Frequently asked questions](#frequently-asked-questions)
13. [Data, footage and keys](#data-footage-and-keys)

---

## The problem

Traffic counting systems are trained on Western datasets such as COCO, KITTI and Cityscapes, where traffic follows lanes and vehicle types are few. Pakistani roads are lane-free and mixed: cars share the road with dense groups of motorcycles, **auto-rickshaws**, **qingqis** and **donkey carts**. A COCO-trained detector has no class for these vehicles at all.

We asked two questions:
1. How well do general-purpose vision-language models (GPT-4o, Claude) count vehicles in this traffic **with no training**?
2. Can a model **fine-tuned on a few hundred local images** do better?

<div align="center"><img src="docs/assets/problem.jpg" width="80%" alt="The three local vehicle classes"></div>

In our test set, **367 of 3,941 vehicles (9.3%)** belong to the three classes COCO lacks: 332 auto-rickshaws, 26 qingqis and 9 donkey carts.

---

## Dataset: PK-Traffic-1280

1,280 images, every vehicle labelled by hand with a bounding box in Roboflow, in 8 classes: car, motorcycle, auto-rickshaw, bus, truck, qingqi, donkey cart, bicycle.

**Download the images and labels on Kaggle: [PK-Traffic-1280](https://www.kaggle.com/datasets/hammadmehdi12/pk-traffic-1280)** (1.19 GB: all 1,280 images, YOLO and COCO labels, per-image metadata with the train/val/test split, and the Subset B benchmark results). This repository keeps the labels only (`dataset/`).

| Subset | Images | Vehicles | What it is | Used for |
|---|---:|---:|---|---|
| **A** | 428 | 11,777 | varied urban web images, many of them small (median 300×192 px) | fine-tuning (408 images) + zero-shot |
| **B** | 427 | 3,941 | multi-city video frames: Karachi 155, Lahore 172, Rawalpindi 100 (100 at night) | **held-out test only** |
| **C** | 425 | 20,161 | high-density congestion frames from 10 sequences (≈47 vehicles per frame) | fine-tuning + zero-shot |

> Subset B was never used for training, validation or any tuning decision. Validation frames come from 3 Subset C sequences that are not used for training, so no validation frame shares a sequence with a training frame.

---

## Method

```mermaid
flowchart LR
    D[("PK-Traffic-1280<br/>1,280 images")] --> AC["Subsets A + C<br/>833 images<br/>694 train / 139 val"]
    D --> B["Subset B<br/>427 images<br/>held out"]
    AC --> Q["Qwen2-VL-7B<br/>4-bit QLoRA<br/>v2: r=16 · v3: r=32 + oversampling"]
    AC --> Y["YOLO26m<br/>COCO-pretrained<br/>640 px · conf 0.25 from val"]
    B --> Z["GPT-4o · Claude<br/>zero-shot via API"]
    Q --> E{{"Per-class counts<br/>vs ground truth"}}
    Y --> E
    Z --> E
    B --> E
    E --> M["Precision · Recall · F1<br/>MAE + 95% bootstrap CI<br/>Wilcoxon paired tests"]
```

- **Zero-shot:** GPT-4o and Claude Sonnet are asked for per-class counts through their APIs, on all 1,280 images. Few-shot and chain-of-thought prompts were also tested on Subsets B and C.
- **Qwen2-VL-7B + LoRA:** 4-bit QLoRA with Unsloth on a T4 GPU, 2 epochs, learning rate 2e-4, effective batch 8. v3 raises the LoRA rank to 32 and oversamples rare classes.
- **YOLO26m:** fine-tuned from COCO weights at 640 px for up to 100 epochs (early stopping, patience 20). The confidence threshold of 0.25 was picked by macro F1 on validation images only.
- **Scoring:** every model is reduced to per-class counts per image. Matched = min(true, predicted), so a correct count earns credit even without box positions. MAE is the mean absolute counting error per image per class.

<div align="center"><img src="docs/assets/approach.jpg" width="80%" alt="Approach slide"></div>

---

## Results

### Subset B (427 held-out images, 3,941 vehicles)

| Model | Macro F1 | Micro F1 | Recall | Precision | MAE [95% CI] ↓ | Bias / image |
|---|---:|---:|---:|---:|---:|---:|
| GPT-4o (zero-shot) | **0.496** | 0.727 | 0.598 | **0.926** | 0.519 [0.486, 0.556] | −3.27 |
| Claude (zero-shot) | 0.445 | 0.735 | 0.612 | 0.920 | 0.509 [0.476, 0.543] | −3.09 |
| Qwen2-VL + LoRA v2 | 0.472 | 0.796 | 0.849 | 0.750 | 0.501 [0.464, 0.540] | +1.22 |
| **Qwen2-VL + LoRA v3** | 0.494 | **0.814** | **0.878** | 0.758 | 0.463 [0.426, 0.499] | +1.46 |
| **YOLO26m (fine-tuned)** | 0.448 | 0.798 | 0.772 | 0.825 | **0.452 [0.424, 0.480]** | **−0.59** |

<div align="center"><img src="docs/assets/results.jpg" width="80%" alt="Counting error chart"></div>

### Paired tests (same 427 images)

| Comparison | MAE difference [95% CI] | Wilcoxon p | Images won (first / second / tied) |
|---|---:|---:|---:|
| Qwen v3 vs GPT-4o | −0.056 [−0.089, −0.022] | 0.0007 | 202 / 130 / 95 |
| Qwen v3 vs Claude | −0.046 [−0.079, −0.010] | 0.0039 | 196 / 143 / 88 |
| YOLO26 vs GPT-4o | −0.067 [−0.101, −0.034] | 0.0010 | 186 / 154 / 87 |
| YOLO26 vs Claude | −0.057 [−0.089, −0.025] | 0.0066 | 185 / 166 / 76 |
| Qwen v3 vs Qwen v2 | −0.038 [−0.057, −0.020] | < 0.001 | 140 / 113 / 174 |
| Qwen v3 vs YOLO26 | +0.011 [−0.020, +0.042] | 0.8976 | 185 / 155 / 87 |

### What this means
- **Fine-tuning wins on counting:** both fine-tuned models have significantly lower counting error than GPT-4o and Claude (p < 0.01, also after Bonferroni correction for 6 tests, level 0.0083).
- **Different error styles:** the commercial models are careful but miss vehicles (precision 0.92, recall about 0.6, undercounting by 3 or more per image). Fine-tuned Qwen finds most vehicles but overcounts slightly. YOLO26 is the most balanced (bias −0.59).
- **Qwen v3 and YOLO26 tie** on counting error (p = 0.90); Qwen v3 has the higher macro F1.
- **Macro F1 is close:** GPT-4o 0.496, Qwen v3 0.494, Qwen v2 0.472, YOLO26 0.448, Claude 0.445. Most of these differences are not clear (their 95% intervals include zero), so we do not claim a winner on macro F1; the fine-tuned models win on counting error and recall.
- **GPT-4o re-run:** 28 of the 427 GPT-4o answers failed on the first run (API error 429, the account was out of credits) and were first counted as 0 vehicles. They were sent again with the same prompt and settings (model `gpt-4o-2024-08-06`). The table above includes the re-run; the first-run numbers (MAE 0.540, macro F1 0.487) and all files are in [`results/gpt4o_rerun/`](results/gpt4o_rerun/).
- **Zero-shot on all 1,280 images:** overall micro recall is 0.377 for GPT-4o and 0.479 for Claude, and about 0.1 on the small web images of Subset A.

### Per-class F1 (Subset B)

| Model | car | motorcycle | auto-rickshaw | bus | truck | qingqi | donkey cart | bicycle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-4o | 0.749 | 0.767 | 0.640 | **0.557** | 0.513 | **0.340** | 0.400 | 0.000 |
| Claude | 0.781 | 0.776 | 0.573 | 0.460 | 0.447 | 0.059 | **0.429** | 0.037 |
| Qwen v2 | 0.836 | 0.811 | 0.640 | 0.479 | 0.570 | 0.000 | 0.364 | 0.074 |
| Qwen v3 | 0.850 | **0.838** | **0.705** | 0.533 | **0.578** | 0.000 | 0.286 | **0.167** |
| YOLO26 | **0.864** | 0.802 | 0.649 | 0.293 | 0.411 | 0.154 | 0.273 | 0.135 |

---

## Limitations

| Vehicles counted correctly | GPT-4o | Claude | Qwen v2 | Qwen v3 | YOLO26 |
|---|---:|---:|---:|---:|---:|
| **Qingqi** (of 26) | 8 | 1 | 0 | 0 | 3 |
| **Donkey cart** (of 9) | 5 | 6 | 2 | 2 | 3 |

- **Qingqis are the hardest class for every model** (best: 8 of 26). 137 of the 145 qingqi training images come from just 7 congested Subset C sequences, which look very different from street-level driving video. In the 26 test images that contain a qingqi, Qwen v3 overcounts auto-rickshaws in 12 and motorcycles in 12, which suggests qingqis are being counted as one of those classes.
- **Few rare vehicles in the test set** (26 qingqis, 9 donkey carts), so their per-class scores are uncertain.
- **Count-based scoring:** a correct count earns credit even if the boxes are not in the right place.
- Results come from one training run per model (repeat runs are planned), and frames from the same video are similar to each other.

<div align="center"><img src="docs/assets/limitations.jpg" width="80%" alt="Limitations slide"></div>

---

## Live detector app

A Streamlit app (`dashboard/`) that runs our fine-tuned YOLO26m on a laptop, for the defense and exhibition.

| Tab | What it does |
|---|---|
| **Photo** | Upload a photo or use the camera. Draws boxes (red = qingqi, yellow = donkey cart), counts each class, optional heat map. |
| **Video** | Detection plus **ByteTrack** tracking. Each vehicle is **counted once**: it must be seen in at least 3 frames with average confidence ≥ 0.5, and its class is decided by a confidence-weighted vote. Optional counting line, heat map of where vehicles were, timeline chart, annotated video download. |
| **Benchmark** | Scoreboard, per-class F1, photo-by-photo errors and paired tests from the saved results. |

- **Speed presets** (Fast / Balanced / Accurate) and automatic GPU use with half precision when a GPU is present.
- **Robustness fix:** on our Windows laptop, Application Control blocked the compiled `lap` library that ByteTrack needs, and tracking crashed. `core.py` now detects this and plugs in a drop-in replacement written in pure NumPy (Hungarian algorithm, about 20 ms for a 200×200 cost matrix), so tracking works on locked-down machines.

**Run it (Windows):** install Python 3.10-3.12 and double-click `dashboard/run_dashboard.bat`. The first run creates a virtual environment and installs everything; the app finds `models/yolo26_best.pt` by itself.

---

## The defense video: how we made it

**File:** [`video/PK-Traffic_Defense_Video_v3.mp4`](video/PK-Traffic_Defense_Video_v3.mp4) · 83 s · 1920×1080 · 30 fps · captions and soft music, no voice (so it can play behind a live talk)

<div align="center">
<img src="docs/assets/demo.gif" width="70%" alt="Detection demo from the defense video"><br>
<sub>Real output of our fine-tuned YOLO26m with ByteTrack: a dense boulevard, a qingqi recognised correctly (red), a donkey cart recognised (yellow).</sub>
</div>

### Storyboard

| Time | Section | What is on screen |
|---|---|---|
| 0:00 | **Title** | Live Lahore road footage with a slow zoom, FCCU logo, title, team, roll numbers, advisor |
| 0:06 | **01 · The problem** | Real photos of an auto-rickshaw, a qingqi and a donkey cart; counts rise to 332 / 26 / 9; "No COCO class" tags |
| 0:14 | **02 · Our approach** | Animated 3-step pipeline (dataset → fine-tuning → held-out test) and the five systems as zero-shot or fine-tuned |
| 0:22 | **03 · The test set** | 427 images · 3,941 vehicles · 3 cities · 100 night images; animated split by city |
| 0:28 | **04 · Results** | Counting-error bars grow with live values and 95% intervals, then the two significance call-outs |
| 0:38 | **05 · Limitations** | Qingqi and donkey cart bars per model, with an honest summary |
| 0:44 | **06 · Detection demo** | Four real clips with tracking (below) |
| 1:00 | **07 · Conclusion** | 13% lower counting error · 88% of vehicles found · 833 local images |
| 1:09 | **08 · Next steps** | YOLO26 v2, stronger evidence, a proposed roadside system |
| 1:16 | **End card** | FCCU logo, thank you, team, advisor, department, footage credit |

<table>
<tr>
<td><img src="docs/assets/demo_dense.jpg" alt="Dense road demo"></td>
<td><img src="docs/assets/demo_qingqi.jpg" alt="Qingqi demo"></td>
</tr>
<tr>
<td><img src="docs/assets/conclusion.jpg" alt="Conclusion slide"></td>
<td><img src="docs/assets/nextsteps.jpg" alt="Next steps slide"></td>
</tr>
</table>

### Choosing an accurate demo

The first demo cut used the first seconds of three clips, and the model made visible mistakes in them. For the final cut we chose demo moments by measuring the model, not by guessing:

```mermaid
flowchart LR
    A["8 street clips<br/>(25 s each)"] --> B["Run YOLO26m<br/>once per second<br/>200 frames"]
    B --> C["Contact sheets +<br/>per-second class counts"]
    C --> D["Pick moments where<br/>every box is right"]
    D --> E["Re-run with ByteTrack<br/>on every frame"]
    E --> F["Keep a box only after<br/>3 frames, avg conf ≥ 0.5"]
    F --> G["4 demo segments"]
```

| Segment | Clip | What it shows |
|---|---|---|
| 1 | Ferozepur Road, Lahore | cars, motorcycles and rickshaws tracked frame by frame |
| 2 | Main Boulevard, Garden Town | over 15 vehicles detected in a single frame |
| 3 | foggy road | a **qingqi** recognised correctly in red, at 0.8-0.96 confidence |
| 4 | Lahore market street | a **donkey cart** in yellow at 0.88 confidence, shown in slow motion (0.4×) and only for the second where the box is on screen |

The on-screen panel shows **"vehicles in view now"**. We removed running totals, because tracker ID switches can count one vehicle twice.

### Fact-checking every claim

Every number and name in the video was checked against our own files: the paper (`paper/main.tex`), `results/all_models_subsetB_stats.txt`, `results/subsetB_per_image.csv`, the proposal and SRS, and the clip notes. This changed several lines:

| Before | After | Why |
|---|---|---|
| "Every model misses most of them" | "No model finds even a third of the qingqis; our fine-tuned models find at most 3 of 9 donkey carts" | Claude found 6/9 and GPT-4o 5/9 donkey carts |
| "LIVE DEMO" | "DETECTION DEMO · OUR MODEL" | the clips are recorded output |
| "beat GPT-4o and Claude" | "count more accurately than GPT-4o and Claude" | the significance tests are on counting error |
| "photos" | "images" / "frames" | Subset B is video frames |
| "Supervisor … Assistant Professor" | "Advisor: Umber Nisar" | as written in our proposal and SRS |

### How it was produced

- **Fully programmatic:** every frame is drawn in Python (Pillow + OpenCV) and encoded with ffmpeg (H.264, CRF 17). The builder is in [`video/source/build_video3.py`](video/source/build_video3.py), with a preview mode that renders key frames for checking before the full render.
- **Design:** a dark navy theme with gold accents, the Inter typeface, the official FCCU logo, numbered section labels, page numbers and a progress bar.
- **Animation:** word-by-word headings, a slowly drifting grid, counters that count up, growing bars with live values, staggered cards, a gold light sweep on every crossfade, slow zooms on photos, and a framed video panel with a soft shadow.
- **Sound:** an original soft pad and piano arpeggio (A minor, F, C, G), synthesised in NumPy with a simple reverb, quiet enough to talk over.
- **Detection footage:** produced on our own laptop with the same `core.py` the live app uses.

### Version history

| Version | Length | What changed |
|---|---|---|
| v1 | 57 s | first cut: title, problem, results, 3 demo clips (first seconds of each) |
| v2 | 63 s | professional redesign, FCCU logo, method diagram, crossfades, then a full fact-check |
| **v3** | **83 s** | measured demo selection, real vehicle photos, conclusion and next-steps sections, more animation |

---

## The cartoon explainer and posters

**Explainer:** [`video/PK-Traffic_Explainer_v3.mp4`](video/PK-Traffic_Explainer_v3.mp4) (2 min 20 s, 1080p). The whole project told with cartoon robots for a general audience: the problem, the dataset, the contest between the four models, the results, the qingqi challenge and the live app. It has a voice-over, captions that highlight each word as it is spoken, and sound effects. Details are in [`video/README.md`](video/README.md).

**Posters:** four designs (Sunset, Daylight, Control Room, Cartoon Street), each as a 35 x 78 in standee and as an A1 poster, in [`poster/`](poster/). Every number on them comes from Subset B.

**Viva practice:** [`docs/Viva_QA.md`](docs/Viva_QA.md) lists 27 questions we expect from examiners, with short answers based on our results.

## What comes next

1. **YOLO26 v2 for rare vehicles.** More qingqi and donkey cart street footage is being collected. The pipeline in `yolo26_v2/` extracts frames every 2 s, drops near-duplicates and any frame too similar to the test set, pre-labels with the current model for correction in Roboflow, then retrains and compares v1 and v2 on Subset B.
2. **Stronger evidence.** Repeat the training runs and test more open-weight vision-language models.
3. **A practical traffic system (proposed, not built).** YOLO counts traffic continuously on roadside hardware; a VLM is called only for selected frames to explain what is happening to traffic operators.

---

## Repository layout

```
PK-Traffic-FYP/
├── paper/            IEEE paper v5 (Overleaf LaTeX, figures, preview PDF)
├── results/          model replies, per-image counts, statistics (all_models_subsetB_stats.txt)
├── analysis/         two scripts that reproduce every number in the paper
├── notebooks/        Colab / Kaggle: Qwen2-VL LoRA + YOLO26 training and evaluation, video demo
├── benchmark/        zero-shot GPT-4o / Claude / Gemini querying, per-subset metrics, labelling helpers
├── dashboard/        live detector app (Streamlit) + saved benchmark tables
├── yolo26_v2/        next-model pipeline: frames → pre-labels → training → v1 vs v2 comparison
├── dataset/          labels only (images on Kaggle): YOLO train/val labels, Subset B ground truth, Subset C COCO json, annotation guide
├── models/           yolo26_best.pt, qwen_vehicle_lora_v3.zip   (Git LFS)
├── video/            defense video v3, cartoon explainer v2, and the v3 source
├── poster/           final posters: 4 designs as 35 x 78 in standees and A1
└── docs/             proposal, SRS, progress report, viva Q&A, README images
```

---

## Reproducing the results

```bash
git lfs install
git clone https://github.com/hammadmehdi72/PK-TRAFFIC-FYP.git
cd PK-TRAFFIC-FYP
pip install numpy pandas scipy
python analysis/all_models_subsetB_protocol.py   # Subset B table, intervals and paired tests
python analysis/recompute_stats.py               # zero-shot and prompt-study statistics
```

- **Training:** open `notebooks/train_eval_qwen_v3_colab.ipynb` or `notebooks/train_eval_yolo26_subsetB_colab.ipynb` on a T4 GPU.
- **Zero-shot queries:** set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `GEMINI_API_KEY`, and `PK_TRAFFIC_ROOT` to your local image folder, then run the scripts in `benchmark/` (see `benchmark/README.md`).
- **Trained weights:** `models/yolo26_best.pt` (YOLO26m) and `models/qwen_vehicle_lora_v3.zip` (LoRA adapter for Qwen2-VL-7B).

---

## Frequently asked questions

<details>
<summary><b>What does this project do, in one sentence?</b></summary>

It tests whether general-purpose AI (GPT-4o and Claude) or open models fine-tuned on Pakistani street images count traffic more accurately, using 427 test images that none of the models had seen.

</details>

<details>
<summary><b>What is a qingqi?</b></summary>

A qingqi (also spelled chingchi) is a small passenger rickshaw pulled by a motorcycle, common in Pakistani cities. Large datasets such as COCO have no class for it, or for auto-rickshaws and donkey carts, which is one reason we built our own dataset.

</details>

<details>
<summary><b>Which model was the most accurate?</b></summary>

On counting error, our fine-tuned YOLO26 (MAE 0.452) and fine-tuned Qwen2-VL (0.463) are statistically tied (p = 0.90), and both are more accurate than Claude (0.509) and GPT-4o (0.519). See [Results](#results).

</details>

<details>
<summary><b>Why not just use GPT-4o?</b></summary>

GPT-4o is very precise (92.5% of the vehicles it reports are real), but it finds only 60% of the vehicles in an image and undercounts by about 3.3 vehicles per image. It also needs an internet connection and a paid API call for every image. A fine-tuned YOLO26 runs offline on a laptop.

</details>

<details>
<summary><b>Should I use YOLO26 or Qwen2-VL?</b></summary>

Use YOLO26 for video and real-time counting: it is fast, gives boxes and has fewer false alarms. Qwen2-VL finds more vehicles (88% recall) and can answer questions in plain language, but it is a 7B model and needs a GPU.

</details>

<details>
<summary><b>How much data did the fine-tuned models need?</b></summary>

833 labelled images from Subsets A and C (694 for training, 139 for validation). Training ran on a single T4 GPU in Colab or Kaggle.

</details>

<details>
<summary><b>What is still hard for the models?</b></summary>

Rare classes, especially the qingqi. Out of 26 qingqis in the test set, GPT-4o found 8 and YOLO26 found 3. Most of our qingqi training examples came from a few congested video sequences, so the next model (YOLO26 v2) will be trained on more varied qingqi footage. See [Limitations](#limitations).

</details>

<details>
<summary><b>Isn't 1,280 images a small dataset?</b></summary>

The images are dense: they hold 35,879 hand-drawn vehicle boxes, about 28 per image, from three cities, by day and at night, including three classes that large datasets do not have. Our main finding is that 833 labelled images were already enough for two open models to count more accurately than GPT-4o and Claude.

</details>

<details>
<summary><b>Why are some images small?</b></summary>

Subset A is made of real web images of city streets, many of them small (median 300 x 192 pixels). We kept them because real traffic images are often low quality. They are also revealing: GPT-4o and Claude found only about 1 in 10 vehicles in these images without fine-tuning.

</details>

<details>
<summary><b>Can I download the images?</b></summary>

Yes, from Kaggle: [PK-Traffic-1280](https://www.kaggle.com/datasets/hammadmehdi12/pk-traffic-1280). This repository holds only the annotations (`dataset/`). On Kaggle the labels are CC BY 4.0 and the Subset C images are CC BY 4.0; the Subset A and B images belong to their original owners and are shared for non-commercial research and teaching only. See `LICENSE_AND_SOURCES.md` on the Kaggle page for every source.

</details>

<details>
<summary><b>Can I run the detector on my own video?</b></summary>

Yes. On Windows, install Python 3.10 to 3.12 and double-click `dashboard/run_dashboard.bat`, then open the Video tab. It runs on a normal laptop CPU and uses a GPU if one is available. See [Live detector app](#live-detector-app).

</details>

<details>
<summary><b>How can I check your numbers?</b></summary>

Run the two scripts in `analysis/` as shown in [Reproducing the results](#reproducing-the-results). They read the saved model answers in `results/` and print the same tables, intervals and p-values as the paper.

</details>

<details>
<summary><b>Will it work outside Pakistan?</b></summary>

We have not tested that. The models were trained and tested on Pakistani streets (Karachi, Lahore and Rawalpindi in the test set), so results elsewhere are unknown.

</details>

<details>
<summary><b>How should I cite this work?</b></summary>

Use the citation in [`CITATION.cff`](CITATION.cff), or GitHub's "Cite this repository" button.

</details>

---

## Data, footage and keys

- **Images are on Kaggle, not in this repository:** [PK-Traffic-1280](https://www.kaggle.com/datasets/hammadmehdi12/pk-traffic-1280). Subset C images are CC BY 4.0 (Roboflow Universe, saim-bhatti). Subsets A and B come from public web images and YouTube driving videos; they belong to their owners and are shared for non-commercial research and teaching only. Owners can ask for an image to be removed by opening an issue here.
- **Demo footage** in the video and the vehicle photos come from public YouTube street videos and are used for demonstration only.
- **No API keys are stored in this repository.** All scripts read keys from environment variables.

---

## Acknowledgements

Supervised by **Umber Nisar**, Department of Computer Science, Forman Christian College (A Chartered University), Lahore.
Built with Ultralytics YOLO26, Qwen2-VL, Unsloth, Roboflow, Streamlit, OpenCV, Pillow and ffmpeg.

<div align="center"><sub>© 2026 Hammad Mehdi and Anique Bhatti · PK-Traffic Final Year Project</sub></div>
