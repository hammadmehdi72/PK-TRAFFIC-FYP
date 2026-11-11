# PK-Traffic defense video: info sheet and prompt

## 1. The videos
**Use `PK-Traffic_Defense_Video_v3.mp4`** (83 s, 1080p, no speech). It has eight sections plus a title and end card:
title, 01 problem (with real photos of an auto-rickshaw, a qingqi and a donkey cart), 02 approach, 03 test set, 04 results,
05 limitations, 06 detection demo, 07 conclusion, 08 next steps, end card. FCCU logo on every scene.

How the new demo was chosen: the model was run every second on all 8 street clips, and the cleanest moments were picked:
- Ferozepur Road, Lahore (cars, motorcycles, rickshaws)
- Main Boulevard, Garden Town (over 15 vehicles in one frame)
- a qingqi correctly boxed in red (0.8-0.9 confidence)
- a donkey cart correctly boxed in yellow, shown in slow motion (0.4x) only while the box is on screen
These were re-run with tracking on every frame, and a vehicle is only drawn after 3 frames with average confidence of at least 0.5.
The panel shows "vehicles in view now" only. Running totals were dropped because ID switches can inflate them.

Older cuts: `PK-Traffic_Defense_Video_v2.mp4` (63 s, no conclusion, weaker demo) and `PK-Traffic_Defense_Video.mp4` (57 s, do not use).
Played on a slide, the videos have soft music only. Mute them if you talk over them.

## 2. Facts used in the video
| Item | Value used | Source |
|---|---|---|
| Title | Can AI count the vehicles on Pakistani streets? | - |
| Team | Hammad Mehdi (261039023), Anique Bhatti (261903413) | paper v5, proposals, SRS |
| Advisor | Umber Nisar | proposals, SRS ("Advisor") |
| Department | Department of Computer Science, Forman Christian College (A Chartered University), Lahore | paper v5 |
| Dataset | PK-Traffic-1280: 1,280 hand-labelled images, Subsets A (428), B (427), C (425) | paper v5 |
| Fine-tuning | 833 images from Subsets A and C (694 train / 139 val) train Qwen2-VL (LoRA) and YOLO26m | paper v5 |
| Test set | Subset B: 427 images, 3,941 vehicles, Karachi 155, Lahore 172, Rawalpindi 100, 100 at night, 5 scenarios, about 9 vehicles per image | paper v5, per-image CSV |
| Classes COCO lacks | auto-rickshaw 332, qingqi 26, donkey cart 9 = 367 of 3,941 (9.3%) | per-image CSV |
| MAE (lower is better) | YOLO26 0.452 [0.424, 0.480], Qwen v3 0.463 [0.426, 0.499], Qwen v2 0.501 [0.464, 0.540], Claude 0.509 [0.476, 0.543], GPT-4o 0.540 [0.507, 0.577] | all_models_subsetB_stats.txt |
| Paired tests (MAE) | Qwen v3 vs GPT-4o p < 0.001, vs Claude p = 0.0039; YOLO26 vs GPT-4o p < 0.001, vs Claude p = 0.0066; Qwen v3 vs YOLO26 p = 0.8976 | all_models_subsetB_stats.txt |
| Qingqi counted correctly (of 26) | GPT-4o 8, Claude 1, Qwen v2 0, Qwen v3 0, YOLO26 3 | per-image CSV |
| Donkey cart counted correctly (of 9) | GPT-4o 5, Claude 6, Qwen v2 2, Qwen v3 2, YOLO26 3 | per-image CSV |
| Demo | recorded YOLO26m + ByteTrack output from your PC on 3 public YouTube clips (Ferozepur Road, Bhati Chowk, a market street) | clips/summary.json, lahore_traffic_videos/README.md |
| Conclusion numbers | YOLO26 MAE 16% lower than GPT-4o ((0.540-0.452)/0.540), Qwen v3 14% lower; recall Qwen v3 88% vs GPT-4o 58%, Claude 61%; 833 training images | all_models_subsetB_stats.txt, paper v5 |
| Next steps | YOLO26 v2 with more qingqi and donkey cart data; repeat training runs and test more open-weight VLMs; proposed YOLO + VLM roadside system (not built) | paper v5 conclusion and discussion |
| Demo and photos | recorded YOLO26m + ByteTrack output from your PC (clips_v3/) | clips_v3/summary.json, _scan/scan.json |

## 3. Optional prompt for an AI video tool (Sora, Veo, Runway, Kling...)
Use it ONLY for a 5-8 second intro or background shot. Never use AI footage as proof of detections: the tool invents what it shows.

> Cinematic, handheld street-level shot of a busy Lahore, Pakistan road at golden hour: motorcycles, a cargo qingqi rickshaw, auto-rickshaws painted in colourful truck-art, a donkey cart carrying sacks, and cars moving slowly through light dust. Shallow depth of field, warm sunset light, gentle camera drift forward, realistic and documentary in style, no text, no logos, no readable number plates, no close-up faces. 16:9, 24 fps, 6 seconds.

Negative prompt: text, captions, watermarks, brand logos, distorted vehicles, extra wheels, cartoon style.

## 4. What the fact check changed in v2
* "Supervisor: Umber Nisar, Assistant Professor" became "Advisor: Umber Nisar". Your proposals and SRS say "Advisor", and no file confirms the title. Tell me if you want the title added.
* "Every model misses most of them" was wrong for donkey carts (Claude found 6 of 9, GPT-4o 5 of 9). It now says: no model finds even a third of the qingqis, and the fine-tuned models find at most 3 of 9 donkey carts.
* "LIVE" became "OUR MODEL" and "LIVE DEMO" became "DETECTION DEMO": the clips are recorded output, not live.
* "beat" became "count more accurately than" (the p-values are for counting error), and "no clear difference" now says "in counting error".
* "photos" became "images", because Subset B is video frames.
* "Hard, real and unseen" became "real street frames, never trained on". "Small and partly hidden vehicles" became "five scenarios in three cities, about 9 vehicles per image", because only the second can be checked.
* The demo captions now use the real locations from your clip README.

## 5. Honest notes for the defense
* v3 demo: in the qingqi clip the model also draws a small "motorcycle" box on the qingqi's own motorcycle front. That is the same qingqi split shown in section 05.
* v3 demo: the donkey cart segment is slowed to 0.4x and cut to the 1 second where the box is on screen. The video says "in slow motion".
* The demo clips are public YouTube street videos, used for demonstration only (credit line on the end card). They are not part of the test set, so the demo shows what the model does, not a score.
* In the Bhati Chowk clip the model splits each qingqi into a "motorcycle" box and a "rickshaw" box, and it draws one wrong "truck" box over a building. The caption names the qingqi problem; be ready to explain the truck box too.
* In the market-street clip the donkey cart is parked and seen from on top of it. The yellow box covers the whole cart.
* Co-advisor: your proposals list different co-advisors (Rabranea Bqa in one, Mubashar Nazar in another, blank in the SRS), so the video names only the advisor.
