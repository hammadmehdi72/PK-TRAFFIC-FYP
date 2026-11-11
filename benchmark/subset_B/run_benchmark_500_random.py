"""
Run LLM Benchmark on 500 Random Pakistani Traffic Images
Target Models: GPT-4o (chatgpt-4o-latest) & Claude 3.5 Sonnet (claude-3-5-sonnet-latest)
Prompts: Zero-Shot, Few-Shot, Chain-of-Thought (CoT)

Features:
  - Supports --model gpt4o, --model claude, or --model both
  - Fast pre-flight check to verify API keys before starting
  - Checkpoint saved after every single image (safe against interruption, resumes automatically)
  - Accepts API keys via command line args (--openai-key, --anthropic-key) or environment variables
  - Supports --max for testing on a small batch first
"""

import os
import sys
import json
import base64
import time
import argparse

DATA_ROOT = os.environ.get("PK_TRAFFIC_ROOT", ".")  # folder that holds the raw images and benchmark folders (not in this repo)
BENCH_DIR = os.path.join(DATA_ROOT, r"benchmark_new_500_random")
IMAGES_DIR = os.path.join(BENCH_DIR, "images")
GPT4O_OUTPUT = os.path.join(BENCH_DIR, "gpt4o_replies.json")
CLAUDE_OUTPUT = os.path.join(BENCH_DIR, "claude_replies.json")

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

def encode_image_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def load_json(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def save_json(data, path):
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(temp, path)

def run_gpt4o(api_key, model_name="chatgpt-4o-latest", max_images=None):
    from openai import OpenAI
    api_key = api_key.strip().strip('"').strip("'")
    if not (api_key.startswith("sk-") or api_key.startswith("sk-proj-")):
        print(f"\n[ERROR] Invalid OpenAI API Key: '{api_key[:25]}...'")
        print("Your OpenAI API key should start with 'sk-' or 'sk-proj-'.\n")
        return

    client = OpenAI(api_key=api_key)

    # Pre-flight check
    print(f"\n[OpenAI] Verifying API key and model '{model_name}'...")
    working_model = None
    candidate_models = [model_name, "gpt-4o", "gpt-4o-2024-08-06", "gpt-4o-2024-05-13", "gpt-4o-mini"]
    for m in candidate_models:
        try:
            client.chat.completions.create(
                model=m,
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=2
            )
            working_model = m
            print(f"[OpenAI] Verified successfully with model: {working_model}!")
            break
        except Exception as e:
            continue

    if not working_model:
        print(f"[ERROR] Could not connect to any OpenAI model.")
        return
    model_name = working_model

    replies = load_json(GPT4O_OUTPUT)
    gt_path = os.path.join(BENCH_DIR, "ground_truth.json")
    if os.path.exists(gt_path):
        with open(gt_path, "r", encoding="utf-8") as f:
            all_images = sorted([img["file_name"] for img in json.load(f)["images"]])
    else:
        all_images = sorted([f for f in os.listdir(IMAGES_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    total = len(all_images)
    print(f"[OpenAI] Target images: {total}. Already completed: {len(replies)}")

    count = 0
    for idx, fname in enumerate(all_images, start=1):
        if fname in replies and all(p in replies[fname] for p in ["zero_shot", "chain_of_thought", "few_shot"]):
            continue

        if max_images is not None and count >= max_images:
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
            time.sleep(0.8)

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
            time.sleep(0.8)

        # 3. Few-shot
        if "few_shot" not in replies[fname]:
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": [{"type": "text", "text": FEWSHOT_INSTRUCTION}, img_block]}],
                    max_tokens=400
                )
                replies[fname]["few_shot"] = resp.choices[0].message.content
            except Exception as e:
                replies[fname]["few_shot"] = f"ERROR: {e}"
            time.sleep(0.8)

        save_json(replies, GPT4O_OUTPUT)
        count += 1
        print(f"[OpenAI {len(replies)}/{total}] Finished {fname}")

    print(f"\n[OpenAI] Finished batch! Total saved: {len(replies)}/{total} in {GPT4O_OUTPUT}")

def run_claude(api_key, model_name="claude-3-5-sonnet-latest", max_images=None):
    import anthropic
    api_key = api_key.strip().strip('"').strip("'")
    if not api_key.startswith("sk-ant-"):
        print(f"\n[ERROR] Invalid Anthropic API Key: '{api_key[:25]}...'")
        print("Your Anthropic key should start with 'sk-ant-'.\n")
        return

    client = anthropic.Anthropic(api_key=api_key)

    # Pre-flight check
    print(f"\n[Claude] Verifying API key and model '{model_name}'...")
    working_model = None
    candidate_models = [model_name, "claude-sonnet-4-5-20250929", "claude-sonnet-4-6", "claude-sonnet-5", "claude-haiku-4-5-20251001"]
    for m in candidate_models:
        try:
            client.messages.create(
                model=m,
                max_tokens=2,
                messages=[{"role": "user", "content": "hello"}]
            )
            working_model = m
            print(f"[Claude] API key verified successfully with model: {working_model}!")
            break
        except Exception as e:
            continue

    if not working_model:
        print(f"[ERROR] Could not connect to any Anthropic Claude model.")
        return
    model_name = working_model

    replies = load_json(CLAUDE_OUTPUT)
    gt_path = os.path.join(BENCH_DIR, "ground_truth.json")
    if os.path.exists(gt_path):
        with open(gt_path, "r", encoding="utf-8") as f:
            all_images = sorted([img["file_name"] for img in json.load(f)["images"]])
    else:
        all_images = sorted([f for f in os.listdir(IMAGES_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    total = len(all_images)
    print(f"[Claude] Target images: {total}. Already completed: {len(replies)}")

    count = 0
    for idx, fname in enumerate(all_images, start=1):
        if fname in replies and all(p in replies[fname] for p in ["zero_shot", "chain_of_thought", "few_shot"]):
            continue

        if max_images is not None and count >= max_images:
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
                    model=model_name,
                    max_tokens=400,
                    messages=[{"role": "user", "content": [img_block, {"type": "text", "text": ZERO_SHOT_PROMPT}]}]
                )
                replies[fname]["zero_shot"] = resp.content[0].text
            except Exception as e:
                replies[fname]["zero_shot"] = f"ERROR: {e}"
            time.sleep(0.8)

        # 2. Chain of Thought
        if "chain_of_thought" not in replies[fname]:
            try:
                resp = client.messages.create(
                    model=model_name,
                    max_tokens=500,
                    messages=[{"role": "user", "content": [img_block, {"type": "text", "text": COT_PROMPT}]}]
                )
                replies[fname]["chain_of_thought"] = resp.content[0].text
            except Exception as e:
                replies[fname]["chain_of_thought"] = f"ERROR: {e}"
            time.sleep(0.8)

        # 3. Few-shot
        if "few_shot" not in replies[fname]:
            try:
                resp = client.messages.create(
                    model=model_name,
                    max_tokens=400,
                    messages=[{"role": "user", "content": [img_block, {"type": "text", "text": FEWSHOT_INSTRUCTION}]}]
                )
                replies[fname]["few_shot"] = resp.content[0].text
            except Exception as e:
                replies[fname]["few_shot"] = f"ERROR: {e}"
            time.sleep(0.8)

        save_json(replies, CLAUDE_OUTPUT)
        count += 1
        print(f"[Claude {len(replies)}/{total}] Finished {fname}")

    print(f"\n[Claude] Finished batch! Total saved: {len(replies)}/{total} in {CLAUDE_OUTPUT}")

def main():
    parser = argparse.ArgumentParser(description="Run Benchmark on 500 Random Pakistani Traffic Images")
    parser.add_argument("--model", choices=["gpt4o", "claude", "both"], default="both", help="Which model(s) to benchmark")
    parser.add_argument("--gpt-model", type=str, default="chatgpt-4o-latest", help="OpenAI model name")
    parser.add_argument("--claude-model", type=str, default="claude-3-5-sonnet-latest", help="Anthropic model name")
    parser.add_argument("--openai-key", type=str, default=os.environ.get("OPENAI_API_KEY", ""), help="OpenAI API Key")
    parser.add_argument("--anthropic-key", type=str, default=os.environ.get("ANTHROPIC_API_KEY", ""), help="Anthropic API Key")
    parser.add_argument("--max", type=int, default=None, help="Optional limit of new images to run (e.g. 5 for testing)")

    args = parser.parse_args()

    if args.model in ["gpt4o", "both"]:
        if not args.openai_key:
            print("[WARN] OpenAI API key missing. Pass --openai-key 'sk-...' or set $env:OPENAI_API_KEY")
            if args.model == "gpt4o":
                return
        else:
            run_gpt4o(args.openai_key, model_name=args.gpt_model, max_images=args.max)

    if args.model in ["claude", "both"]:
        if not args.anthropic_key:
            print("[WARN] Anthropic API key missing. Pass --anthropic-key 'sk-ant-...' or set $env:ANTHROPIC_API_KEY")
            if args.model == "claude":
                return
        else:
            run_claude(args.anthropic_key, model_name=args.claude_model, max_images=args.max)

if __name__ == "__main__":
    main()
