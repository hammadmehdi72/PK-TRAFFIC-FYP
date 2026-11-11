"""
Run GPT-4o and Claude Sonnet on traffic images using 3 prompt strategies:
zero-shot, few-shot, and chain-of-thought (CoT).

Usage:
    1. pip install openai anthropic pillow
    2. Set your API keys below (or as environment variables)
    3. Edit IMAGES_FOLDER to point at your "valid" folder first (to test),
       then switch to "train" for your real evaluation run.
    4. python run_llm_benchmark.py

Output: two JSON files â€” gpt4o_replies.json and claude_replies.json
Each contains, per image, the raw text reply for each of the 3 prompt types.
"""

import os
import json
import base64
import time

# ============ CONFIG â€” EDIT THESE ============
DATA_ROOT = os.environ.get("PK_TRAFFIC_ROOT", ".")  # folder that holds the raw images and benchmark folders (not in this repo)
IMAGES_FOLDER = os.path.join(DATA_ROOT, r"roboflow\groundthruth\valid")  # switch to ...\train for the real run
OUTPUT_GPT4O = "gpt4o_replies.json"
OUTPUT_CLAUDE = "claude_replies.json"

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "PASTE_YOUR_ANTHROPIC_KEY_HERE")

VEHICLE_CLASSES = "car, motorcycle, auto_rickshaw, cycle_rickshaw, bus, truck, qingqi, van, cart"

# Few-shot example images â€” replace with 2 real images + their correct answers from your dataset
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
# ================================================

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


def get_image_files(folder):
    exts = (".jpg", ".jpeg", ".png")
    return sorted([f for f in os.listdir(folder) if f.lower().endswith(exts)])


# ---------------- GPT-4o ----------------
def run_gpt4o(image_paths):
    from openai import OpenAI
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
    results = {}

    fewshot_content = []
    for ex in FEWSHOT_EXAMPLES:
        if os.path.exists(ex["image_path"]):
            b64 = encode_image_b64(ex["image_path"])
            fewshot_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            fewshot_content.append({"type": "text", "text": f"Answer: {ex['answer']}"})

    for fname in image_paths:
        path = os.path.join(IMAGES_FOLDER, fname)
        b64 = encode_image_b64(path)
        img_block = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        results[fname] = {}

        for prompt_type, prompt_text in [("zero_shot", ZERO_SHOT_PROMPT), ("chain_of_thought", COT_PROMPT)]:
            try:
                resp = client.chat.completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": [{"type": "text", "text": prompt_text}, img_block]}],
                    max_tokens=500
                )
                results[fname][prompt_type] = resp.choices[0].message.content
            except Exception as e:
                results[fname][prompt_type] = f"ERROR: {e}"
            time.sleep(1)

        try:
            content = fewshot_content + [{"type": "text", "text": FEWSHOT_INSTRUCTION}, img_block]
            resp = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": content}],
                max_tokens=500
            )
            results[fname]["few_shot"] = resp.choices[0].message.content
        except Exception as e:
            results[fname]["few_shot"] = f"ERROR: {e}"
        time.sleep(1)

        print(f"GPT-4o done: {fname}")

    return results


# ---------------- Claude Sonnet ----------------
def run_claude(image_paths):
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
    results = {}

    fewshot_content = []
    for ex in FEWSHOT_EXAMPLES:
        if os.path.exists(ex["image_path"]):
            b64 = encode_image_b64(ex["image_path"])
            fewshot_content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}})
            fewshot_content.append({"type": "text", "text": f"Answer: {ex['answer']}"})

    for fname in image_paths:
        path = os.path.join(IMAGES_FOLDER, fname)
        b64 = encode_image_b64(path)
        img_block = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}
        results[fname] = {}

        for prompt_type, prompt_text in [("zero_shot", ZERO_SHOT_PROMPT), ("chain_of_thought", COT_PROMPT)]:
            try:
                resp = client.messages.create(
                    model="claude-sonnet-4-6",
                    max_tokens=500,
                    messages=[{"role": "user", "content": [img_block, {"type": "text", "text": prompt_text}]}]
                )
                results[fname][prompt_type] = resp.content[0].text
            except Exception as e:
                results[fname][prompt_type] = f"ERROR: {e}"
            time.sleep(1)

        try:
            content = fewshot_content + [img_block, {"type": "text", "text": FEWSHOT_INSTRUCTION}]
            resp = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=500,
                messages=[{"role": "user", "content": content}]
            )
            results[fname]["few_shot"] = resp.content[0].text
        except Exception as e:
            results[fname]["few_shot"] = f"ERROR: {e}"
        time.sleep(1)

        print(f"Claude done: {fname}")

    return results


if __name__ == "__main__":
    image_files = get_image_files(IMAGES_FOLDER)
    print(f"Found {len(image_files)} images in {IMAGES_FOLDER}")

    print("\n--- Running GPT-4o ---")
    gpt4o_results = run_gpt4o(image_files)
    with open(OUTPUT_GPT4O, "w") as f:
        json.dump(gpt4o_results, f, indent=2)
    print(f"Saved {OUTPUT_GPT4O}")

    print("\n--- Running Claude Sonnet ---")
    claude_results = run_claude(image_files)
    with open(OUTPUT_CLAUDE, "w") as f:
        json.dump(claude_results, f, indent=2)
    print(f"Saved {OUTPUT_CLAUDE}")

    print("\nDone.")
