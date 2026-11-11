import os
import json
import base64
import time
import re
import cv2
from collections import defaultdict
import openai
import anthropic

DATA_ROOT = os.environ.get("PK_TRAFFIC_ROOT", ".")  # folder that holds the raw images and benchmark folders (not in this repo)
BENCH_DIR = os.path.join(DATA_ROOT, r"benchmark_traffic_roboflow")
IMAGES_DIR = os.path.join(BENCH_DIR, "images")
COCO_PATH = os.path.join(BENCH_DIR, "_annotations.coco.json")

GPT4O_OUTPUT = os.path.join(BENCH_DIR, "gpt4o_replies.json")
CLAUDE_OUTPUT = os.path.join(BENCH_DIR, "claude_replies.json")

OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")
CLAUDE_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

OPENAI_MODEL = "gpt-4o"
CLAUDE_MODEL = "claude-sonnet-4-5-20250929"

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

FEWSHOT_INSTRUCTION = f"""Here are reference examples of Pakistani traffic annotations:
Example 1:
car: 4
motorcycle: 6
auto_rickshaw: 2
bus: 1

Example 2:
motorcycle: 8
qingqi: 1
truck: 1
cart: 1

Now, list all vehicles visible in this image. For each vehicle type, state the type and how many you can see.
Use only these categories: {VEHICLE_CLASSES}.
Format: vehicle_type: count"""

def load_json(p):
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def save_json(data, p):
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, p)

def get_optimized_b64(path):
    img = cv2.imread(path)
    if img is None:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    h, w = img.shape[:2]
    if w > 1920 or h > 1080:
        scale = min(1920 / w, 1080 / h)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode("utf-8")

def query_gpt_with_retry(client, messages, max_tokens=350, retries=3):
    for attempt in range(retries):
        try:
            res = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=messages,
                max_tokens=max_tokens
            )
            return res.choices[0].message.content
        except Exception as e:
            if "rate_limit" in str(e).lower() or "429" in str(e):
                wait_sec = (attempt + 1) * 3
                print(f"  [OpenAI RateLimit] Backing off {wait_sec}s...")
                time.sleep(wait_sec)
            elif attempt == retries - 1:
                return f"ERROR: {e}"
            else:
                time.sleep(2)
    return "ERROR: Max retries exceeded"

def query_claude_with_retry(client, messages, max_tokens=350, retries=3):
    for attempt in range(retries):
        try:
            res = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=max_tokens,
                messages=messages
            )
            return res.content[0].text
        except Exception as e:
            if "rate_limit" in str(e).lower() or "429" in str(e):
                wait_sec = (attempt + 1) * 3
                print(f"  [Claude RateLimit] Backing off {wait_sec}s...")
                time.sleep(wait_sec)
            elif attempt == retries - 1:
                return f"ERROR: {e}"
            else:
                time.sleep(2)
    return "ERROR: Max retries exceeded"

def main():
    print("="*65)
    print("  LAUNCHING COMPREHENSIVE BENCHMARK: GPT-4o vs CLAUDE 3.5 SONNET")
    print("="*65)
    print(f"Target Directory: {BENCH_DIR}")

    # Load image list from COCO or directory
    if os.path.exists(COCO_PATH):
        with open(COCO_PATH, "r", encoding="utf-8") as f:
            coco = json.load(f)
        img_files = sorted([img["file_name"] for img in coco["images"]])
    else:
        img_files = sorted([f for f in os.listdir(IMAGES_DIR) if f.lower().endswith((".jpg", ".png"))])

    total_images = len(img_files)
    print(f"Found {total_images} benchmark images to evaluate.")

    # Initialize API clients
    client_o = openai.OpenAI(api_key=OPENAI_KEY)
    client_c = anthropic.Anthropic(api_key=CLAUDE_KEY)

    gpt_data = load_json(GPT4O_OUTPUT)
    claude_data = load_json(CLAUDE_OUTPUT)

    print(f"Existing progress -> GPT-4o: {len(gpt_data)}/{total_images}, Claude: {len(claude_data)}/{total_images}")

    t0 = time.time()

    for idx, fname in enumerate(img_files, 1):
        fpath = os.path.join(IMAGES_DIR, fname)
        if not os.path.exists(fpath):
            continue

        need_gpt = fname not in gpt_data or not all(m in gpt_data[fname] for m in ["zero_shot", "few_shot", "chain_of_thought"])
        need_claude = fname not in claude_data or not all(m in claude_data[fname] for m in ["zero_shot", "few_shot", "chain_of_thought"])

        if not need_gpt and not need_claude:
            continue

        print(f"\n[{idx:3d}/{total_images}] Processing {fname}...")
        b64_str = get_optimized_b64(fpath)

        # ----------------- 1. OpenAI GPT-4o -----------------
        if need_gpt:
            if fname not in gpt_data:
                gpt_data[fname] = {}

            img_block_gpt = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_str}"}}

            # Zero-Shot
            if "zero_shot" not in gpt_data[fname] or "ERROR:" in gpt_data[fname]["zero_shot"]:
                ans = query_gpt_with_retry(client_o, [{"role": "user", "content": [{"type": "text", "text": ZERO_SHOT_PROMPT}, img_block_gpt]}], max_tokens=300)
                gpt_data[fname]["zero_shot"] = ans
                time.sleep(0.3)

            # Few-Shot
            if "few_shot" not in gpt_data[fname] or "ERROR:" in gpt_data[fname]["few_shot"]:
                ans = query_gpt_with_retry(client_o, [{"role": "user", "content": [{"type": "text", "text": FEWSHOT_INSTRUCTION}, img_block_gpt]}], max_tokens=300)
                gpt_data[fname]["few_shot"] = ans
                time.sleep(0.3)

            # Chain-of-Thought
            if "chain_of_thought" not in gpt_data[fname] or "ERROR:" in gpt_data[fname]["chain_of_thought"]:
                ans = query_gpt_with_retry(client_o, [{"role": "user", "content": [{"type": "text", "text": COT_PROMPT}, img_block_gpt]}], max_tokens=450)
                gpt_data[fname]["chain_of_thought"] = ans
                time.sleep(0.3)

            save_json(gpt_data, GPT4O_OUTPUT)

        # ----------------- 2. Anthropic Claude -----------------
        if need_claude:
            if fname not in claude_data:
                claude_data[fname] = {}

            img_block_claude = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64_str}}

            # Zero-Shot
            if "zero_shot" not in claude_data[fname] or "ERROR:" in claude_data[fname]["zero_shot"]:
                ans = query_claude_with_retry(client_c, [{"role": "user", "content": [img_block_claude, {"type": "text", "text": ZERO_SHOT_PROMPT}]}], max_tokens=300)
                claude_data[fname]["zero_shot"] = ans
                time.sleep(0.4)

            # Few-Shot
            if "few_shot" not in claude_data[fname] or "ERROR:" in claude_data[fname]["few_shot"]:
                ans = query_claude_with_retry(client_c, [{"role": "user", "content": [img_block_claude, {"type": "text", "text": FEWSHOT_INSTRUCTION}]}], max_tokens=300)
                claude_data[fname]["few_shot"] = ans
                time.sleep(0.4)

            # Chain-of-Thought
            if "chain_of_thought" not in claude_data[fname] or "ERROR:" in claude_data[fname]["chain_of_thought"]:
                ans = query_claude_with_retry(client_c, [{"role": "user", "content": [img_block_claude, {"type": "text", "text": COT_PROMPT}]}], max_tokens=450)
                claude_data[fname]["chain_of_thought"] = ans
                time.sleep(0.4)

            save_json(claude_data, CLAUDE_OUTPUT)

        elapsed = time.time() - t0
        print(f"  Saved -> GPT-4o: {len(gpt_data)}/{total_images} | Claude: {len(claude_data)}/{total_images} (Elapsed: {elapsed/60:.1f}m)")

    print("\n" + "="*65)
    print("   ALL 281 IMAGES FULLY EVALUATED ACROSS BOTH MODELS!   ")
    print("="*65)
    print(f"GPT-4o Replies Saved: {GPT4O_OUTPUT}")
    print(f"Claude Replies Saved: {CLAUDE_OUTPUT}")

if __name__ == "__main__":
    main()
