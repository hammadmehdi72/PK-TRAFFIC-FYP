# PK-Traffic poster: evidence for every claim

All three designs (A Sunset, B Daylight, C Control Room) use the same text and numbers. Every number below can be re-derived from files in `Desktop\FYP`. Results are on **Subset B: 427 held-out images, 3,941 labelled vehicles (about 9.2 per image)**, using the paper's counting protocol (per class per image: TP = min(pred, gt), FP = max(0, pred − gt), FN = max(0, gt − pred)).

**Re-run all results:** `python qwen_v3_subsetB_protocol.py` (full output saved in `qwen_v3_subsetB_stats.txt`).

## Dataset and setup

| Poster text | Value | Source / how to check |
|---|---|---|
| 1,280 images in the dataset | 428 + 427 + 425 | Subsets A, B, C as defined in `IEEE_Research_Paper_v3.tex` (PK-Traffic-1280) |
| 8 vehicle classes | car, motorcycle, rickshaw, bus, truck, qingqi, donkey cart, bicycle | `CLASSES` in both training notebooks |
| 833 labelled training images (694 train, 139 validation) | 694 + 139 | `qwen_finetune_manifest.json` inside `roboflow/qwen_finetune_dataset_v2.zip`; YOLO zip has the same split |
| Training images come from A and C; testing uses all 427 of B | | Build notes in project doc; benchmark frames excluded from training |
| 427 unseen test images | 427 | `ALL_CORRECTLY_BENCHMARKED_DATA_REPLIES.csv`, Phase 1 rows; stats file prints "Subset B images: 427 (vehicles: 3941)" |
| COCO has no class for rickshaws, qingqis or donkey carts | | COCO's 80 classes include car, motorcycle, bus, truck, bicycle only among road vehicles |
| Qwen2-VL-7B-Instruct, 4-bit QLoRA, LoRA rank 32, class-balanced sampling, 2 epochs, 1x T4 | r=32, `load_in_4bit=True`, `REPEAT={"qingqi":3,"donkey_cart":3,"bicycle":3,"bus":2}`, `num_train_epochs=2` | `train_eval_qwen_v3_colab.ipynb` |
| Same prompt for every model | "List all vehicles visible in this image… Format: vehicle_type: count" | `ZERO_SHOT_PROMPT` in the notebook, identical to the benchmark prompt |
| One shared parser | `parse_llm_reply` | `benchmark_new_500_random/compute_metrics_500.py`, used for GPT-4o, Claude and Qwen |
| Sample frame: 24 vehicles, 7 of 8 classes, boxes drawn by hand | motorcycle 11, car 5, qingqi 3, donkey cart 2, truck 1, rickshaw 1, bicycle 1 | `poster/hero_frame.txt` (YOLO labels of training frame `tc_IMG_0010_frame035`, Subset C, human-labelled) |
| Street scene "LIVE COUNT: 11 vehicles" (Designs A and B) | | Labelled on the poster as an **illustration**; counts the drawn vehicles only |

## Results (Subset B, 427 images)

| Poster text | GPT-4o | Claude | Ours (Qwen v3) | Evidence |
|---|---|---|---|---|
| Finds more of the vehicles (micro recall) | 0.579 | 0.612 | **0.878** | Diff vs GPT-4o +0.299, 95% CI [+0.279, +0.321] |
| "58% → 88%" / "+30 pts" | 58% | | 88% | Micro recall rounded |
| Overall counting accuracy (micro F1) | 0.712 | 0.735 | **0.814** | Diff vs GPT-4o +0.102 [+0.085, +0.119]; vs Claude +0.079 [+0.063, +0.094] |
| Lowest average error (MAE) | 0.540 | 0.509 | **0.463** | Ours 95% CI [0.426, 0.499] |
| "p < 0.0001", closer on 214 images vs 126 | | | | Wilcoxon signed-rank, ours vs GPT-4o: p printed as 0.0000; wins 214 / 126 / ties 87 |
| Beats Claude on error | | | | MAE diff −0.046 [−0.079, −0.010], Wilcoxon p = 0.0039, wins 196 / 143 |
| Avoids false alarms (micro precision), GPT-4o highest | **0.925** | 0.920 | 0.758 | Stats table |
| Balanced across 8 classes (macro F1), tie with GPT-4o | 0.487 | 0.445 | 0.494 | Diff +0.007, CI [−0.046, +0.052] includes 0, so tied |
| Count bias per image | −3.45 | −3.09 | +1.46 | Mean of (predicted total − true total) per image |
| Per-class F1 (dumbbell chart) | car .729, motorcycle .759, truck .513, rickshaw .640, bus .519, donkey cart .400, bicycle .000, qingqi .340 | | car .850, motorcycle .838, truck .578, rickshaw .705, bus .533, donkey cart .286, bicycle .167, qingqi .000 | Stats file, per-class F1 table; differences rounded half-up |
| "0 of 26 qingqis found, even after class balancing" | | | qingqi recall 0.000 | Subset B has 26 qingqi boxes; our model predicted a qingqi in only 4 images (6 total) and none were correct |

## Detector face-off: Qwen v3 vs YOLO26 (section 05)

YOLO26m was fine-tuned on the same 833 images. Its confidence threshold of 0.25 was chosen on the validation set only. It was scored on the same 427 Subset B images with the same counting protocol. Sources: `yolo26_subsetB_counts.csv`, re-run with `python all_models_subsetB_protocol.py`, full output in `all_models_subsetB_stats.txt`.

| Poster text | Ours (Qwen v3) | YOLO26 | Evidence |
|---|---|---|---|
| Count error (MAE): TIE, p = 0.90 | 0.463 | 0.452 | Diff +0.011, 95% CI [−0.020, +0.042], Wilcoxon p = 0.8976; image wins 185 / 155 / 87 ties |
| Macro F1: QWEN +0.047 | 0.494 | 0.448 | 95% CI [+0.005, +0.086], P(diff > 0) = 0.983 |
| Higher F1 on bus, truck, rickshaw | 0.533 / 0.578 / 0.705 | 0.293 / 0.411 / 0.649 | Per-class table (point estimates, not tested per class) |
| Vehicles found (recall): QWEN +0.11 | 0.878 | 0.772 | Diff +0.106, CI [+0.090, +0.124] |
| Micro F1 0.814 vs 0.798 | 0.814 | 0.798 | Diff +0.016, CI [+0.004, +0.028] |
| Precision: YOLO26 +0.07 | 0.758 | 0.825 | Diff −0.067, CI [−0.086, −0.047] |
| YOLO26 finds 3 of 26 qingqis; Qwen finds 0 | recall 0.000 | recall 0.115 (3/26) | Per-class metrics |
| Both fine-tuned models beat GPT-4o and Claude on count error (p < 0.01) | vs GPT-4o p < 0.0001, vs Claude p = 0.0039 | vs GPT-4o p < 0.0001, vs Claude p = 0.0066 | Paired Wilcoxon results in the stats file |

YOLO26's own detection score on its 44 held-out validation-split test images (mAP50) is printed in the Colab output. It is not on the poster.

## Main headline

"A 7B open-source model, fine-tuned on just 833 labelled images, beats GPT-4o and Claude on counting error and recall." Ours has a lower MAE than both (p < 0.0001 vs GPT-4o, p = 0.0039 vs Claude). Its recall is higher than both, and the 95% confidence intervals exclude zero. The poster states the limits too: macro F1 is tied with GPT-4o, GPT-4o has higher precision, and qingqi fails.

## Likely examiner questions and short answers

**Q: Did the test images leak into training?**
No. Training used only Subsets A and C (833 images). All 427 Subset B images were held out, and the YOLO confidence threshold was chosen on the validation set only.

**Q: Is it fair to compare a fine-tuned model with zero-shot GPT-4o and Claude?**
That is the research question. We ask whether a small, cheap, local model trained on local data can match frontier APIs used as they are. Every model got the same prompt, the same parser and the same scoring.

**Q: Your model has lower precision than GPT-4o. Why claim it is better?**
We claim it is better only on count error, recall and micro F1, where the confidence intervals exclude zero. On precision GPT-4o is higher, and the poster says so. For traffic counting, missing about 3.5 of every 9 vehicles (GPT-4o) is worse than adding about 1.5.

**Q: Why does qingqi fail?**
There are Qingqis in 145 of the 694 training images, but 137 of those come from seven congested Subset C video sequences, and only 8 from the web images. The examples therefore look very different from the street-level Subset B videos. On the 26 test images that contain a Qingqi, Qwen overcounts auto-rickshaws in 12 and motorcycles in 12, so it probably calls Qingqis by those names. Oversampling did not fix this. The test set has only 26 Qingqis, so that F1 is also noisy. YOLO26 finds 3 of 26.

**Q: Why is macro F1 a tie if micro F1 wins?**
Macro F1 weights all 8 classes equally, so the rare classes (qingqi, donkey cart, bicycle, bus) pull it down. Micro F1 is dominated by cars and motorcycles, which make up 84% of test vehicles.

**Q: How many runs did you do?**
One training run per model, which is a limitation. The confidence intervals capture test-set sampling, not training randomness.

**Q: Is the photo on poster C from the test set?**
No. It is a training frame from Subset C, labelled as such. It shows what the human labels look like.

**Q: Is the illustrated street on posters A and B real data?**
No. It is a drawn illustration and is labelled "illustration".

## Wording to avoid when presenting

- Don't say the model "never predicts" qingqi. It predicted 6, all wrong. Say "finds 0 of 26".
- Don't say GPT-4o or Claude "never saw" the test images. We can't know their training data. Say the images were "never used to train **our** model".
- Don't say ours is "more accurate overall" without qualification. It wins on error, recall and micro F1, ties on macro F1, and loses on precision.
