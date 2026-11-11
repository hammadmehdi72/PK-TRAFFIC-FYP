"""
Run Gemini 2.5 Flash on Pakistani traffic images.
Uses the same 3 prompt types as GPT-4o and Claude runs.

Usage:
    pip install google-genai pillow
    python run_gemini.py

Output: gemini_replies.json
"""

import os
import json
import base64
import time
from pathlib import Path

# ============ CONFIG — PASTE YOUR NEW KEY HERE ============
GEMINI_API_KEY  = "AQ.Ab8RN6Lb4hFmqVf9ZgEv2SAzHm9R0s3bfYP5HlQgs-yKMXFuRQ"
DATA_ROOT = os.environ.get("PK_TRAFFIC_ROOT", ".")  # folder that holds the raw images and benchmark folders (not in this repo)
IMAGES_FOLDER   = os.path.join(DATA_ROOT, r"roboflow\groundthruth\valid")
OUTPUT_FILE     = os.path.join(DATA_ROOT, r"roboflow\gemini_replies.json")
# ==========================================================

VEHICLE_CLASSES = "car, motorcycle, auto_rickshaw, cycle_rickshaw, bus, truck, qingqi, van, cart"

ZERO_SHOT_PROMPT = f"""List all vehicles visible in this image. For each vehicle type, state the type and how many you can see.
Use only these categories: {VEHICLE_CLASSES}.
Format: vehicle_type: count"""

COT_PROMPT = f"""Look at this traffic image carefully.
Step 1: Describe the overall scene in one sentence.
Step 2: Starting from the left, identify each distinct vehicle you see.
Step 3: Count each vehicle type.
Final answer: list each vehicle type and count.
Use only: {VEHICLE_CLASSES}.
Format: vehicle_type: count"""

FEWSHOT_INSTRUCTION = f"""List all vehicles visible in the final image. For each vehicle type, state the type and how many you can see.
Use only these categories: {VEHICLE_CLASSES}.
Format: vehicle_type: count"""

# Few-shot examples — update filenames to real images from your valid folder
FEWSHOT_EXAMPLES = [
    {
        "image_path": os.path.join(DATA_ROOT, r"roboflow\groundthruth\valid\EXAMPLE_IMAGE_1.jpg"),
        "answer": "car: 3\nmotorcycle: 2\nauto_rickshaw: 1"
    },
    {
        "image_path": os.path.join(DATA_ROOT, r"roboflow\groundthruth\valid\EXAMPLE_IMAGE_2.jpg"),
        "answer": "bus: 1\ntruck: 2\nvan: 1\nmotorcycle: 4"
    }
]


def encode_image_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_image_files(folder):
    exts = (".jpg", ".jpeg", ".png")
    return sorted([f for f in os.listdir(folder) if f.lower().endswith(exts)])


def run_gemini():
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=GEMINI_API_KEY)
    model_id = "gemini-2.5-flash"

    image_files = get_image_files(IMAGES_FOLDER)
    print(f"Found {len(image_files)} images")

    results = {}

    # Build few-shot content parts
    fewshot_parts = []
    for ex in FEWSHOT_EXAMPLES:
        if os.path.exists(ex["image_path"]):
            b64 = encode_image_b64(ex["image_path"])
            fewshot_parts.append(types.Part.from_bytes(
                data=base64.b64decode(b64),
                mime_type="image/jpeg"
            ))
            fewshot_parts.append(types.Part.from_text(
                text=f"Answer: {ex['answer']}"
            ))

    for fname in image_files:
        path = os.path.join(IMAGES_FOLDER, fname)
        b64 = encode_image_b64(path)
        img_part = types.Part.from_bytes(
            data=base64.b64decode(b64),
            mime_type="image/jpeg"
        )
        results[fname] = {}

        # Zero-shot
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=[img_part, types.Part.from_text(text=ZERO_SHOT_PROMPT)]
            )
            results[fname]["zero_shot"] = response.text
        except Exception as e:
            results[fname]["zero_shot"] = f"ERROR: {e}"
        time.sleep(1.5)

        # Chain-of-thought
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=[img_part, types.Part.from_text(text=COT_PROMPT)]
            )
            results[fname]["chain_of_thought"] = response.text
        except Exception as e:
            results[fname]["chain_of_thought"] = f"ERROR: {e}"
        time.sleep(1.5)

        # Few-shot
        try:
            parts = fewshot_parts + [img_part, types.Part.from_text(text=FEWSHOT_INSTRUCTION)]
            response = client.models.generate_content(
                model=model_id,
                contents=parts
            )
            results[fname]["few_shot"] = response.text
        except Exception as e:
            results[fname]["few_shot"] = f"ERROR: {e}"
        time.sleep(1.5)

        print(f"Gemini done: {fname}")

    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {OUTPUT_FILE}")


if __name__ == "__main__":
    run_gemini()
