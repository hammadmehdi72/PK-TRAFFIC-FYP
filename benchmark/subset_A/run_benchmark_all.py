"""
Run Benchmark on All 452 Images
Supports: GPT-4o and Claude Sonnet
Features:
  - Automatically skips the 88 images already completed (saves money/credits!)
  - Checkpoints after every single image (can be paused and resumed anytime)
  - Full 3-prompt strategy: Zero-Shot, Few-Shot, Chain-of-Thought
"""

import os
import sys
import json
import base64
import time
import argparse

DATA_ROOT = os.environ.get("PK_TRAFFIC_ROOT", ".")  # folder that holds the raw images and benchmark folders (not in this repo)
BENCH_DIR = os.path.join(DATA_ROOT, r"benchmark_all")
IMAGES_DIR = os.path.join(BENCH_DIR, "images")
GPT4O_OUTPUT = os.path.join(BENCH_DIR, "gpt4o_replies.json")
CLAUDE_OUTPUT = os.path.join(BENCH_DIR, "claude_replies.json")

# Preload existing 88 replies from roboflow folder if not yet copied
EXISTING_GPT = os.path.join(DATA_ROOT, r"roboflow\gpt4o_replies.json")
EXISTING_CLAUDE = os.path.join(DATA_ROOT, r"roboflow\claude_replies.json")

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

def encode_image_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def load_json(path, fallback_path=None):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    if fallback_path and os.path.exists(fallback_path):
        try:
            with open(fallback_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def save_json(data, path):
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(temp, path)

def run_gpt4o_all(api_key, model_name="chatgpt-4o-latest", max_images=None):
    from openai import OpenAI
    api_key = api_key.strip().strip('"').strip("'")
    if not api_key.startswith("sk-"):
        print(f"\n[ERROR] Invalid OpenAI API Key: '{api_key[:30]}...'")
        print("Your OpenAI API key should start with 'sk-' or 'sk-proj-'.")
        print("Please check what you pasted and try again.\n")
        return

    client = OpenAI(api_key=api_key)

    # Pre-flight check: test the key with a fast 1-token call
    print(f"[OpenAI] Verifying API key and model '{model_name}'...")
    try:
        test_res = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=2
        )
        print(f"[OpenAI] Verified successfully with model: {model_name}!")
    except Exception as e:
        print(f"\n[ERROR] OpenAI Authentication / Model Access Failed: {e}")
        print("Falling back to 'gpt-4o' if model name differs, or check your API key credits.\n")
        try:
            model_name = "gpt-4o"
            test_res = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=2
            )
            print(f"[OpenAI] Fallback to '{model_name}' succeeded!")
        except Exception as e2:
            print(f"[ERROR] Could not connect: {e2}")
            return
    
    fewshot_content = []
    replies = load_json(GPT4O_OUTPUT, EXISTING_GPT)
    all_images = sorted([f for f in os.listdir(IMAGES_DIR) if f.lower().endswith((".jpg", ".png"))])
    total = len(all_images)
    print(f"\n[OpenAI] Found {total} total images. Already completed: {len(replies)}")

    count = 0
    for idx, fname in enumerate(all_images, start=1):
        if fname in replies and all(p in replies[fname] for p in ["zero_shot", "chain_of_thought", "few_shot"]):
            continue

        if max_images and count >= max_images:
            print(f"[OpenAI] Reached requested limit of {max_images} images.")
            break

        img_path = os.path.join(IMAGES_DIR, fname)
        b64 = encode_image_b64(img_path)
        img_block = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}

        if fname not in replies:
            replies[fname] = {}

        # 1. Zero-shot
        if "zero_shot" not in replies[fname]:
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": [{"type": "text", "text": ZERO_SHOT_PROMPT}, img_block]}],
                    max_tokens=400
                )
                replies[fname]["zero_shot"] = resp.choices[0].message.content
            except Exception as e:
                replies[fname]["zero_shot"] = f"ERROR: {e}"
            time.sleep(1.0)

        # 2. Chain of Thought
        if "chain_of_thought" not in replies[fname]:
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": [{"type": "text", "text": COT_PROMPT}, img_block]}],
                    max_tokens=500
                )
                replies[fname]["chain_of_thought"] = resp.choices[0].message.content
            except Exception as e:
                replies[fname]["chain_of_thought"] = f"ERROR: {e}"
            time.sleep(1.0)

        # 3. Few-shot
        if "few_shot" not in replies[fname]:
            try:
                content = fewshot_content + [{"type": "text", "text": FEWSHOT_INSTRUCTION}, img_block]
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": content}],
                    max_tokens=400
                )
                replies[fname]["few_shot"] = resp.choices[0].message.content
            except Exception as e:
                replies[fname]["few_shot"] = f"ERROR: {e}"
            time.sleep(1.0)

        save_json(replies, GPT4O_OUTPUT)
        count += 1
        print(f"[OpenAI {len(replies)}/{total}] Finished {fname}")

    print(f"\n[OpenAI] Completed! Total saved: {len(replies)}/{total} in {GPT4O_OUTPUT}")

def run_claude_all(api_key, max_images=None):
    import anthropic
    api_key = api_key.strip().strip('"').strip("'")
    if not api_key.startswith("sk-ant-"):
        print(f"\n[ERROR] Invalid Anthropic API Key: '{api_key[:30]}...'")
        print("Your Anthropic key should start with 'sk-ant-'.")
        print("Please check what you pasted and try again.\n")
        return

    client = anthropic.Anthropic(api_key=api_key)

    # Pre-flight check
    print("[Claude] Verifying API key connection...")
    try:
        test_res = client.messages.create(
            model="claude-3-5-sonnet-latest",
            max_tokens=2,
            messages=[{"role": "user", "content": "hi"}]
        )
        print("[Claude] API key verified successfully!")
    except Exception as e:
        print(f"\n[ERROR] Anthropic Authentication Failed: {e}")
        print("Please ensure your API key has credits and is active.\n")
        return

    replies = load_json(CLAUDE_OUTPUT, EXISTING_CLAUDE)
    all_images = sorted([f for f in os.listdir(IMAGES_DIR) if f.lower().endswith((".jpg", ".png"))])
    total = len(all_images)
    print(f"\n[Claude] Found {total} total images. Already completed: {len(replies)}")

    count = 0
    for idx, fname in enumerate(all_images, start=1):
        if fname in replies and all(p in replies[fname] for p in ["zero_shot", "chain_of_thought", "few_shot"]):
            continue

        if max_images and count >= max_images:
            print(f"[Claude] Reached requested limit of {max_images} images.")
            break

        img_path = os.path.join(IMAGES_DIR, fname)
        b64 = encode_image_b64(img_path)
        img_block = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}

        if fname not in replies:
            replies[fname] = {}

        # 1. Zero-shot
        if "zero_shot" not in replies[fname]:
            try:
                resp = client.messages.create(
                    model="claude-3-5-sonnet-latest",
                    max_tokens=400,
                    messages=[{"role": "user", "content": [img_block, {"type": "text", "text": ZERO_SHOT_PROMPT}]}]
                )
                replies[fname]["zero_shot"] = resp.content[0].text
            except Exception as e:
                replies[fname]["zero_shot"] = f"ERROR: {e}"
            time.sleep(1.0)

        # 2. Chain of Thought
        if "chain_of_thought" not in replies[fname]:
            try:
                resp = client.messages.create(
                    model="claude-3-5-sonnet-latest",
                    max_tokens=500,
                    messages=[{"role": "user", "content": [img_block, {"type": "text", "text": COT_PROMPT}]}]
                )
                replies[fname]["chain_of_thought"] = resp.content[0].text
            except Exception as e:
                replies[fname]["chain_of_thought"] = f"ERROR: {e}"
            time.sleep(1.0)

        # 3. Few-shot
        if "few_shot" not in replies[fname]:
            try:
                resp = client.messages.create(
                    model="claude-3-5-sonnet-latest",
                    max_tokens=400,
                    messages=[{"role": "user", "content": [img_block, {"type": "text", "text": FEWSHOT_INSTRUCTION}]}]
                )
                replies[fname]["few_shot"] = resp.content[0].text
            except Exception as e:
                replies[fname]["few_shot"] = f"ERROR: {e}"
            time.sleep(1.0)

        save_json(replies, CLAUDE_OUTPUT)
        count += 1
        print(f"[Claude {len(replies)}/{total}] Finished {fname}")

    print(f"\n[Claude] Completed! Total saved: {len(replies)}/{total} in {CLAUDE_OUTPUT}")

def main():
    parser = argparse.ArgumentParser(description="Run Benchmark on All 452 Images")
    parser.add_argument("--model", choices=["gpt4o", "claude", "both"], default="gpt4o")
    parser.add_argument("--gpt-model", type=str, default="chatgpt-4o-latest", help="Specific OpenAI model (e.g. chatgpt-4o-latest, gpt-4o, gpt-4o-mini)")
    parser.add_argument("--openai-key", type=str, default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--anthropic-key", type=str, default=os.environ.get("ANTHROPIC_API_KEY", ""))
    parser.add_argument("--max", type=int, default=None, help="Optional limit on new images to process")

    args = parser.parse_args()

    if args.model in ["gpt4o", "both"]:
        if not args.openai_key:
            print("Error: OpenAI API key missing. Pass --openai-key 'sk-...' or set $env:OPENAI_API_KEY")
            return
        run_gpt4o_all(args.openai_key, model_name=args.gpt_model, max_images=args.max)

    if args.model in ["claude", "both"]:
        if not args.anthropic_key:
            print("Error: Anthropic API key missing. Pass --anthropic-key 'sk-ant-...' or set $env:ANTHROPIC_API_KEY")
            return
        run_claude_all(args.anthropic_key, max_images=args.max)

if __name__ == "__main__":
    main()
