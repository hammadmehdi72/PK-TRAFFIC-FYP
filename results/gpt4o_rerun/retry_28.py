"""
Re-run ONLY the 28 Subset B photos whose GPT-4o zero-shot call failed (429: no credits).

Same settings as the original benchmark script (run_benchmark_500_random.py):
  - same ZERO_SHOT prompt, max_tokens=400, image sent as data:image/jpeg;base64, no temperature set
  - same model order: chatgpt-4o-latest, then gpt-4o, gpt-4o-2024-08-06, gpt-4o-2024-05-13
    (gpt-4o-mini is NOT used here, so a cheaper/weaker model can never slip in silently)

Safe to run:
  - writes only to replies_rerun.json in this folder (original files are never touched)
  - asks for the API key in a hidden prompt (or uses env OPENAI_API_KEY); the key is never printed or saved
  - runs ONE photo first, shows the reply, and waits for Enter before doing the other 27
  - skips photos that already have a good reply, so it can be stopped and restarted
Cost: roughly $0.004 per photo, about $0.10 for all 28.

Run:   python retry_28.py
"""
import os, sys, json, time, base64, getpass, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
PHOTO_LIST_DIR = os.path.join(HERE, "photos")
ORIG_IMAGES = os.path.join(HERE, "..", "benchmark_new_500_random", "images")
OUT = os.path.join(HERE, "replies_rerun.json")

VEHICLE_CLASSES = "car, motorcycle, auto_rickshaw, cycle_rickshaw, bus, truck, qingqi, van, cart"
ZERO_SHOT_PROMPT = f"""List all vehicles visible in this image. For each vehicle type, state the type and how many you can see.
Use only these categories: {VEHICLE_CLASSES}.
Format: vehicle_type: count"""

CANDIDATES = ["chatgpt-4o-latest", "gpt-4o", "gpt-4o-2024-08-06", "gpt-4o-2024-05-13"]


def load():
    if os.path.exists(OUT):
        with open(OUT, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save(d):
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)
    os.replace(tmp, OUT)


def good(rec):
    return bool(rec) and isinstance(rec.get("reply"), str) and rec["reply"].strip() and not rec["reply"].startswith("ERROR")


def main():
    from openai import OpenAI

    key = os.environ.get("OPENAI_API_KEY", "").strip().strip('"').strip("'")
    if not key:
        key = getpass.getpass("Paste your OpenAI API key (hidden, nothing will show), then press Enter: ").strip().strip('"').strip("'")
    if not (key.startswith("sk-")):
        print("That does not look like an OpenAI key (should start with sk-). Stopping.")
        return
    client = OpenAI(api_key=key)

    files = sorted(f for f in os.listdir(PHOTO_LIST_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    print(f"Photos to re-run: {len(files)}")
    if len(files) != 28:
        print("WARNING: expected 28 photos, found", len(files))

    # find the first model that works (tiny text-only call, costs almost nothing)
    model = None
    for m in CANDIDATES:
        try:
            client.chat.completions.create(model=m, messages=[{"role": "user", "content": "hello"}], max_tokens=2)
            model = m
            break
        except Exception as e:
            print(f"  model {m} not usable: {str(e)[:120]}")
            if "insufficient_quota" in str(e) or "no credits" in str(e).lower():
                print("Your account says no credits. Stopping.")
                return
    if not model:
        print("No GPT-4o model could be reached. Stopping.")
        return
    print(f"Using model: {model}")

    data = load()
    todo = [f for f in files if not good(data.get(f))]
    print(f"Already done: {len(files) - len(todo)}   Still to do: {len(todo)}")
    consecutive_errors = 0
    first = True
    for i, fname in enumerate(todo, 1):
        path = os.path.join(ORIG_IMAGES, fname)
        if not os.path.exists(path):
            path = os.path.join(PHOTO_LIST_DIR, fname)
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        img_block = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": [{"type": "text", "text": ZERO_SHOT_PROMPT}, img_block]}],
                max_tokens=400,
            )
            rec = {
                "reply": resp.choices[0].message.content,
                "model_requested": model,
                "model_returned": getattr(resp, "model", None),
                "prompt_tokens": getattr(resp.usage, "prompt_tokens", None),
                "completion_tokens": getattr(resp.usage, "completion_tokens", None),
                "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            }
            consecutive_errors = 0
        except Exception as e:
            rec = {"reply": f"ERROR: {e}", "model_requested": model,
                   "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
            consecutive_errors += 1
        data[fname] = rec
        save(data)
        print(f"[{i}/{len(todo)}] {fname}: {'OK' if good(rec) else 'FAILED'}")
        if good(rec) and first:
            print("--- first reply (check it looks like a normal answer) ---")
            print(rec["reply"])
            print("model returned:", rec.get("model_returned"))
            print("---------------------------------------------------------")
            input("Looks fine? Press Enter to run the remaining photos (Ctrl+C to stop): ")
        first = False
        if consecutive_errors >= 3:
            print("3 errors in a row. Stopping so no money is wasted. Last error:", rec["reply"][:200])
            break
        time.sleep(0.8)

    ok = sum(1 for f in files if good(data.get(f)))
    print(f"\nDone. Good replies: {ok} / {len(files)}. Saved to: {OUT}")


if __name__ == "__main__":
    main()
