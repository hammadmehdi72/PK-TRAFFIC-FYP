# PK-Traffic live detector

A Streamlit application that runs the fine-tuned YOLO26m detector on photos and videos of Pakistani street traffic, and shows the saved benchmark results. Qingqi detections are drawn in red, donkey carts in yellow, and all other vehicles in green.

## Features
| Tab | Description |
|---|---|
| **Photo** | Upload an image or capture one from the camera; boxes, per-class counts, bar chart, optional heat map, download of the annotated image |
| **Video** | Detection with ByteTrack tracking. A vehicle is counted once, after it has been tracked for at least *N* frames (default 3) with an average confidence of at least the chosen threshold (default 0.5); its class is a confidence-weighted vote over all its frames. Optional counting line, heat map of where vehicles were, time-series chart, and download of the annotated video |
| **Benchmark results** | Scoreboard, per-class F1, per-image errors and paired comparisons for all five models on Subset B, read from `data/*.csv` |

Speed presets (Fast, Balanced, Accurate) trade input resolution and frame stride for speed. A GPU is used automatically when available, with half precision.

## Quick start (Windows)
1. Install Python 3.10-3.12 (select "Add Python to PATH").
2. Double-click `run_dashboard.bat`. The first run creates a virtual environment and installs `requirements.txt`; later runs start immediately.
3. The app opens in the browser at http://localhost:8501. The model file `models/yolo26_best.pt` is found automatically; any other `.pt` file can be chosen in the sidebar.

Other platforms: `pip install -r requirements.txt` and then `streamlit run app.py`.

## Files
| File | Content |
|---|---|
| `app.py` | user interface |
| `core.py` | detection, tracking, count-once logic, drawing, heat maps and benchmark calculations (no Streamlit dependency, so it can be imported by other scripts) |
| `data/` | saved Subset B results used by the benchmark tab |
| `requirements.txt`, `run_dashboard.bat` | dependencies and Windows launcher |

## Notes
- The benchmark tab reports **count-based** metrics (correct number of each vehicle type per image), the protocol used in the paper.
- Only YOLO26m runs live. GPT-4o, Claude and Qwen2-VL results are shown from the saved evaluation.
- ByteTrack needs the `lap` package. On machines where its compiled library is blocked (for example by Windows Application Control), `core.py` falls back to an equivalent pure NumPy assignment solver.
- The class list is read from the model file, so a retrained model (for example YOLO26 v2) works without code changes.
