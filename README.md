# PK-Traffic: Can AI count the vehicles on Pakistani streets?

Final Year Project, Department of Computer Science, Forman Christian College (A Chartered University), Lahore.

**Team:** Hammad Mehdi (261039023), Anique Bhatti (261903413)
**Advisor:** Umber Nisar

We benchmark general-purpose vision-language models (GPT-4o and Claude, zero-shot) against models fine-tuned on local data (Qwen2-VL-7B with LoRA, and a YOLO26m detector) on counting vehicles in Pakistani mixed traffic. That traffic includes auto-rickshaws, qingqis and donkey carts, which have no class in standard datasets such as COCO.

## Dataset: PK-Traffic-1280
1,280 hand-labelled street images, 35,879 vehicles, 8 classes (car, motorcycle, auto-rickshaw, bus, truck, qingqi, donkey cart, bicycle).

| Subset | Images | Vehicles | Content |
|---|---|---|---|
| A | 428 | 11,777 | low-resolution urban web images |
| B | 427 | 3,941 | multi-city video frames (Karachi 155, Lahore 172, Rawalpindi 100; 100 at night). **Held out for testing** |
| C | 425 | 20,161 | high-density congestion frames from 10 sequences |

Fine-tuning used 833 images from Subsets A and C (694 train / 139 validation). Subset B was never used for training or tuning.

## Main results (Subset B, 427 held-out images)
| Model | Macro F1 | Micro F1 | Recall | Precision | MAE [95% CI] | Bias / image |
|---|---|---|---|---|---|---|
| GPT-4o (zero-shot) | 0.487 | 0.712 | 0.579 | 0.925 | 0.540 [0.507, 0.577] | -3.45 |
| Claude (zero-shot) | 0.445 | 0.735 | 0.612 | 0.920 | 0.509 [0.476, 0.543] | -3.09 |
| Qwen2-VL + LoRA v2 | 0.472 | 0.796 | 0.849 | 0.750 | 0.501 [0.464, 0.540] | +1.22 |
| **Qwen2-VL + LoRA v3** | **0.494** | **0.814** | **0.878** | 0.758 | 0.463 [0.426, 0.499] | +1.46 |
| **YOLO26m (fine-tuned)** | 0.448 | 0.798 | 0.772 | 0.825 | **0.452 [0.424, 0.480]** | **-0.59** |

MAE is the mean absolute counting error per image per class (lower is better). Qwen v3 and YOLO26 both have lower counting error than GPT-4o and Claude (Wilcoxon p < 0.01). Qwen v3 and YOLO26 are statistically tied on MAE (p = 0.90). Qingqis remain hard for every model: the best is GPT-4o with 8 of 26 counted correctly.
Full statistics: `results/all_models_subsetB_stats.txt`.

## Repository layout
| Folder | Contents |
|---|---|
| `paper/` | IEEE paper v5 (LaTeX for Overleaf, figures, preview PDF) |
| `results/` | model replies, per-image counts, statistics files |
| `analysis/` | scripts that compute every number in the paper |
| `notebooks/` | Colab / Kaggle notebooks: Qwen2-VL LoRA and YOLO26 training and evaluation, video demo |
| `benchmark/` | zero-shot GPT-4o / Claude / Gemini querying and labelling helpers |
| `dashboard/` | live detector app (Streamlit): photo and video detection, tracking, counting once, heat maps, benchmark tab |
| `yolo26_v2/` | pipeline for the next model with more qingqi and donkey cart data (frame extraction, pre-labelling, training) |
| `dataset/` | labels only: YOLO training labels, Subset B ground truth, Subset C COCO annotations, annotation guide |
| `models/` | `yolo26_best.pt` and the Qwen LoRA v3 adapter (Git LFS) |
| `poster/`, `video/`, `docs/` | posters, 83 s defense video, proposal, SRS, advisor update |

## Running the live detector (Windows)
Install Python 3.10-3.12, then double-click `dashboard/run_dashboard.bat`. The app finds `models/yolo26_best.pt` by itself. See `dashboard/README.md`.

## API keys
The benchmark scripts read keys from environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`). No keys are stored in this repository.

## Data and footage note
Images are not included. Subsets A and B come from public web images and driving videos whose licences do not allow redistribution, so only the annotations are shared. The demo footage in the defense video comes from public YouTube street videos and is used for demonstration only.
