"""
FYP Benchmarking Script
Performance Benchmarking of Vision-Language Models on Pakistani Traffic Scenes
Model: Gemini 2.0 Flash
Author: Hammad Mehdi & Anique Bhatti — FCCU 2026
"""

import os
import base64
import json
import csv
import time
import re
import requests
from pathlib import Path
from datetime import datetime

# ═══════════════════════════════════════════════════════════
#  YOUR API KEY
# ═══════════════════════════════════════════════════════════

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# ═══════════════════════════════════════════════════════════
#  YOUR FOLDERS
# ═══════════════════════════════════════════════════════════

DATA_ROOT = os.environ.get("PK_TRAFFIC_ROOT", ".")  # folder that holds the raw images and benchmark folders (not in this repo)
IMAGE_FOLDER  = os.path.join(DATA_ROOT, r"images")
OUTPUT_FOLDER = os.path.join(DATA_ROOT, r"results")

# ═══════════════════════════════════════════════════════════
#  DELAY BETWEEN IMAGES (seconds)
#  Free tier allows 15 requests/minute = 4 sec delay minimum
# ═══════════════════════════════════════════════════════════

DELAY_SECONDS = 15

# ═══════════════════════════════════════════════════════════
#  DO NOT EDIT BELOW THIS LINE
# ═══════════════════════════════════════════════════════════

PROMPT = "What vehicles are in this image? List each type and count."

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

VEHICLE_CLASSES = [
    "car", "motorcycle", "rickshaw", "bicycle",
    "bus", "truck", "qingqi", "donkey_cart"
]

SYNONYM_MAP = {
    "rickshaw": "rickshaw", "auto-rickshaw": "rickshaw",
    "auto rickshaw": "rickshaw", "tuk-tuk": "rickshaw",
    "tuk tuk": "rickshaw", "three-wheeler": "rickshaw",
    "three wheeler": "rickshaw", "autorickshaw": "rickshaw",
    "qingqi": "qingqi", "qing qi": "qingqi",
    "electric rickshaw": "qingqi",
    "donkey cart": "donkey_cart", "horse cart": "donkey_cart",
    "animal cart": "donkey_cart", "bullock cart": "donkey_cart",
    "motorcycle": "motorcycle", "motorbike": "motorcycle",
    "bike": "motorcycle", "scooter": "motorcycle",
    "bicycle": "bicycle", "cycle": "bicycle", "pushbike": "bicycle",
    "car": "car", "sedan": "car", "hatchback": "car",
    "suv": "car", "taxi": "car", "automobile": "car",
    "bus": "bus", "minibus": "bus", "coach": "bus",
    "truck": "truck", "lorry": "truck", "pickup": "truck",
}

# ───────────────────────────────────────────────────────────
#  HELPERS
# ───────────────────────────────────────────────────────────

def encode_image(path):
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")

def get_media_type(path):
    ext = Path(path).suffix.lower().strip(".")
    return {"jpg": "image/jpeg", "jpeg": "image/jpeg",
            "png": "image/png", "webp": "image/webp"}.get(ext, "image/jpeg")

def parse_response(text):
    text_lower = text.lower()
    counts = {cls: 0 for cls in VEHICLE_CLASSES}
    for synonym, standard in SYNONYM_MAP.items():
        if synonym in text_lower:
            found = False
            for pat in [rf"(\d+)\s+{re.escape(synonym)}", rf"{re.escape(synonym)}s?\s*[:\-]?\s*(\d+)"]:
                m = re.search(pat, text_lower)
                if m:
                    counts[standard] = max(counts[standard], int(m.group(1)))
                    found = True
                    break
            if not found:
                counts[standard] = max(counts[standard], 1)
    return counts

def compute_metrics(predicted, ground_truth):
    tp = sum(1 for c in VEHICLE_CLASSES if predicted[c] > 0 and ground_truth.get(c, 0) > 0)
    fp = sum(1 for c in VEHICLE_CLASSES if predicted[c] > 0 and ground_truth.get(c, 0) == 0)
    fn = sum(1 for c in VEHICLE_CLASSES if predicted[c] == 0 and ground_truth.get(c, 0) > 0)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return {
        "precision":     round(precision, 3),
        "recall":        round(recall, 3),
        "f1":            round(f1, 3),
        "hallucination": 1 if fp > 0 else 0
    }

# ───────────────────────────────────────────────────────────
#  GEMINI CALLER
# ───────────────────────────────────────────────────────────

def call_gemini(image_path, retries=3):
    b64  = encode_image(image_path)
    mt   = get_media_type(image_path)
    url  = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
    body = {
        "contents": [{
            "parts": [
                {"inline_data": {"mime_type": mt, "data": b64}},
                {"text": PROMPT}
            ]
        }]
    }
    for attempt in range(retries):
        resp = requests.post(url, json=body, timeout=60)
        if resp.status_code == 429:
            wait = 15 * (attempt + 1)
            print(f"      ⏳ Rate limit hit, waiting {wait}s...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    raise Exception("Max retries reached — rate limit")

# ───────────────────────────────────────────────────────────
#  GROUND TRUTH LOADER
# ───────────────────────────────────────────────────────────

def load_ground_truth():
    gt_path = os.path.join(os.path.dirname(IMAGE_FOLDER), "ground_truth.csv")
    gt = {}
    if not os.path.exists(gt_path):
        print(" No ground_truth.csv found — saving responses only\n")
        return gt
    with open(gt_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fname = row["filename"].strip()
            gt[fname] = {cls: int(row.get(cls, 0)) for cls in VEHICLE_CLASSES}
    print(f"Ground truth loaded — {len(gt)} images\n")
    return gt

# ───────────────────────────────────────────────────────────
#  MAIN BENCHMARK
# ───────────────────────────────────────────────────────────

def run_benchmark():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    images = sorted([
        p for p in Path(IMAGE_FOLDER).iterdir()
        if p.suffix.lower() in SUPPORTED_EXTENSIONS
    ])

    if not images:
        print(f"No images found in {IMAGE_FOLDER}")
        return

    ground_truth = load_ground_truth()

    print(f"Found {len(images)} images")
    print(f"Model: Gemini 2.0 Flash")
    print(f"Delay: {DELAY_SECONDS}s between images (rate limit)")
    est = len(images) * DELAY_SECONDS // 60
    print(f"⏱ Estimated time: ~{est} minutes")
    print(f"{'─'*55}\n")

    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_results = []
    raw_rows    = []
    metrics_log = {"precision": [], "recall": [], "f1": [],
                   "hallucinations": 0, "errors": 0, "total": 0}

    for i, img_path in enumerate(images):
        fname = img_path.name
        print(f"[{i+1}/{len(images)}] {fname}")
        row = {"image": fname}
        gt  = ground_truth.get(fname, {cls: 0 for cls in VEHICLE_CLASSES})

        try:
            start         = time.time()
            response_text = call_gemini(str(img_path))
            elapsed       = round(time.time() - start, 2)
            predicted     = parse_response(response_text)

            raw_rows.append({"image": fname, "response": response_text})
            row["response"] = response_text[:300]
            row["time_sec"] = elapsed

            for cls in VEHICLE_CLASSES:
                row[cls] = predicted[cls]

            if ground_truth:
                met = compute_metrics(predicted, gt)
                row["precision"]     = met["precision"]
                row["recall"]        = met["recall"]
                row["f1"]            = met["f1"]
                row["hallucination"] = met["hallucination"]
                metrics_log["precision"].append(met["precision"])
                metrics_log["recall"].append(met["recall"])
                metrics_log["f1"].append(met["f1"])
                metrics_log["hallucinations"] += met["hallucination"]
                print(f"   {elapsed}s | F1: {met['f1']} | Halluc: {met['hallucination']} | {response_text[:50]}...")
            else:
                print(f"   {elapsed}s | {response_text[:70]}...")

            metrics_log["total"] += 1

        except Exception as e:
            print(f"   ERROR: {e}")
            row["response"] = f"ERROR: {e}"
            metrics_log["errors"] += 1

        all_results.append(row)

        # Auto-save every 10 images
        if (i + 1) % 10 == 0:
            _save_csv(all_results, raw_rows, timestamp)
            print(f"\n   Progress saved — {i+1}/{len(images)} done\n")

        # Wait before next image to avoid rate limit
        if i < len(images) - 1:
            time.sleep(DELAY_SECONDS)

    _save_csv(all_results, raw_rows, timestamp)
    _save_summary(metrics_log, timestamp)
    _print_summary(metrics_log)

# ───────────────────────────────────────────────────────────

def _save_csv(all_results, raw_rows, timestamp):
    if not all_results:
        return
    path = os.path.join(OUTPUT_FOLDER, f"results_{timestamp}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)
    raw_path = os.path.join(OUTPUT_FOLDER, f"raw_responses_{timestamp}.csv")
    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "response"])
        writer.writeheader()
        writer.writerows(raw_rows)

def _save_summary(log, timestamp):
    n = len(log["f1"]) or 1
    out = {
        "model":              "Gemini 2.0 Flash",
        "total_images":       log["total"],
        "errors":             log["errors"],
        "avg_precision":      round(sum(log["precision"]) / n, 3) if log["precision"] else "N/A",
        "avg_recall":         round(sum(log["recall"]) / n, 3)    if log["recall"]    else "N/A",
        "avg_f1":             round(sum(log["f1"]) / n, 3)        if log["f1"]        else "N/A",
        "hallucination_rate": round(log["hallucinations"] / log["total"], 3) if log["total"] else "N/A",
    }
    path = os.path.join(OUTPUT_FOLDER, f"summary_{timestamp}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

def _print_summary(log):
    n  = len(log["f1"]) or 1
    f1 = round(sum(log["f1"]) / n, 3) if log["f1"] else "N/A"
    hr = round(log["hallucinations"] / log["total"], 3) if log["total"] else "N/A"
    print(f"\n{'═'*55}")
    print("  FINAL RESULTS — Gemini 2.0 Flash")
    print(f"{'═'*55}")
    print(f"  Images processed : {log['total']}")
    print(f"  Errors           : {log['errors']}")
    print(f"  Avg F1 Score     : {f1}")
    print(f"  Hallucination    : {hr}")
    print(f"{'═'*55}")
    print(f"\nResults saved to: {OUTPUT_FOLDER}\n")

# ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_benchmark()
