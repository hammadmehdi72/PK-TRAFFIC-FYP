# Defense video

`PK-Traffic_Defense_Video_v3.mp4`: 83 s, 1920×1080, 30 fps, H.264 with AAC audio. Captions and soft background music, no narration, so it can play behind a live presentation.

## Contents
| Time | Section |
|---|---|
| 0:00 | Title |
| 0:06 | 01 The problem: auto-rickshaw, qingqi and donkey cart, classes that COCO lacks |
| 0:14 | 02 Our approach: dataset → fine-tuning → held-out test; five systems |
| 0:22 | 03 The test set: 427 images, 3,941 vehicles, 3 cities, 100 night images |
| 0:28 | 04 Results: counting error with 95% intervals and paired tests |
| 0:38 | 05 Limitations: qingqi and donkey cart recognition |
| 0:44 | 06 Detection demo: four recorded clips of YOLO26m with ByteTrack |
| 1:00 | 07 Conclusion |
| 1:09 | 08 Next steps |
| 1:16 | End card |

## How it was made
- Every frame is drawn programmatically with Pillow and OpenCV and encoded with ffmpeg. The source is in `source/build_video3.py` (`preview` renders key frames, `render` renders the full video). Paths at the top of the script must be set to local copies of the clips, logo and fonts.
- The demo clips are real output of the fine-tuned YOLO26m, produced with `dashboard/core.py`. Demo moments were chosen after running the model once per second on eight street clips. A detection is drawn only after it has been tracked for 3 frames with an average confidence of at least 0.5.
- Every figure and claim in the video was checked against `paper/main.tex`, `results/all_models_subsetB_stats.txt` and `results/subsetB_per_image.csv`.

## Cartoon explainer (`PK-Traffic_Explainer_v3.mp4`)
2 min 20 s, 1920x1080, 30 fps. A cartoon version of the whole project with a voice-over, for viewers who have not read the paper. It plays on its own; use the v3 video above when presenting live.

- The narration uses only facts from the paper and `results/all_models_subsetB_stats.txt`. The voice was generated offline with Piper TTS (en_US-ryan-high).
- Each frame is an SVG scene drawn from the narration timeline and rendered with headless Chromium, then encoded with ffmpeg. The robot host's mouth follows the loudness of the voice, and the captions highlight each word as it is spoken.
- The dataset scene shows 12 real Subset C frames with their hand-drawn labels. The app scene shows real YOLO26 output.
- Music and sound effects are synthesised in Python, and the music is lowered whenever the narrator speaks.

## Credits
Demo footage and vehicle photos come from public YouTube street videos of Pakistan and are used for demonstration only. The FCCU logo belongs to Forman Christian College (A Chartered University).

**Note on GPT-4o numbers.** The cartoon explainer (`PK-Traffic_Explainer_v3.mp4`) shows the numbers after the GPT-4o re-run (see `results/gpt4o_rerun/`): 13% fewer counting mistakes for YOLO26, GPT-4o MAE 0.519, GPT-4o found 60% of vehicles, 93% of its answers right. Its scene builder was not kept, so v3 was made from v2 by editing only the two result scenes (bar chart and "vehicles found") frame by frame and re-recording the two narration lines that state these numbers with the same Piper voice (en_US-ryan-high). Everything else is unchanged from v2.

The defense video (`PK-Traffic_Defense_Video_v3.mp4`) was rendered before the re-run and still shows the first-run values (GPT-4o MAE 0.540, 16% lower error for YOLO26, 14% for Qwen v3, recall 58%). The numbers in `source/build_video3.py` are already updated (0.519, 13%, 11%, 60%), so a rebuild will show the current values.
