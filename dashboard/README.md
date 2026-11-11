# PK-Traffic live detector (for the laptop)

A small web app that runs on your own PC. You give it a photo or a video, your fine-tuned YOLO26 draws the boxes
(**red = qingqi, yellow = donkey cart**), and it shows the counts and charts.
The third tab shows the saved benchmark results (GPT-4o, Claude, Qwen, YOLO26) from the paper.

## How to start (Windows)
1. Install Python 3.10, 3.11 or 3.12 from python.org if you do not have it (tick "Add Python to PATH").
2. Keep this folder `dashboard` inside `FYP`, next to `yolo26_best.pt`.
3. Double-click **run_dashboard.bat**.
   * First time: it installs what it needs (a few minutes, needs internet). After that it starts fast.
   * A browser tab opens. If it does not, open http://localhost:8501
4. To stop: close the black window.

## What you can do
* **Photo tab**: upload a photo (or use the camera). See boxes, counts, a bar chart. Download the result.
* **Video tab**: upload a clip. The model tracks every vehicle (ByteTrack), so one vehicle keeps one ID.
  You get the annotated video, a table of how many different vehicles per class, and a chart over time.
  Tip: for the exhibition, use clips of 10-20 seconds. Without a GPU, one second of video takes a few seconds to process,
  so prepare the videos before the defense and show the saved result.
* **Benchmark tab**: scoreboard, F1 per class, photo-by-photo errors, paired tests. Numbers come from `data/*.csv`.

## When the new model (v2) is ready
Copy `yolo26v2_best.pt` into `FYP` (or into this folder). Refresh the page, then choose it in the left panel. No code change.

## Files
* `app.py` - the screens. `core.py` - drawing, tracking and score code. `data/` - saved benchmark tables.
* `requirements.txt` - what the .bat installs.

## Honest notes
* The benchmark tab is **count-based** (right number of each vehicle type in a photo), not box-position-based.
* The live tabs only run YOLO26. GPT-4o, Claude and Qwen need an API or a GPU, so they are shown from saved results.
* A different class list is fine: the app reads the class names from the model file.
