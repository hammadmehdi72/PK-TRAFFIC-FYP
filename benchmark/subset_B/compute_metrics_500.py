"""
Compute Full Benchmark Metrics for 500 Random Pakistani Traffic Images
Generates:
  - Table 7.1: Main Model Comparison by Class & Macro F1 (comparison_results_500.csv)
  - Table 7.2: Traffic Condition & Scenario Breakdown (condition_results_500.csv)
  - Clean formatted summary tables printed to console
"""

import os
import json
import csv
import re
from collections import defaultdict

DATA_ROOT = os.environ.get("PK_TRAFFIC_ROOT", ".")  # folder that holds the raw images and benchmark folders (not in this repo)
BENCH_DIR = os.path.join(DATA_ROOT, r"benchmark_new_500_random")
GROUND_TRUTH_PATH = os.path.join(BENCH_DIR, "ground_truth.json")
CONDITION_TAGS_PATH = os.path.join(BENCH_DIR, "condition_tags.csv")
GPT4O_REPLIES_PATH = os.path.join(BENCH_DIR, "gpt4o_replies.json")
CLAUDE_REPLIES_PATH = os.path.join(BENCH_DIR, "claude_replies.json")

OUTPUT_COMPARISON = os.path.join(BENCH_DIR, "comparison_results_500.csv")
OUTPUT_CONDITION = os.path.join(BENCH_DIR, "condition_results_500.csv")

VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck", "qingqi", "rickshaw", "donkey_cart", "bicycle"]

SYNONYM_MAP = {
    "car": "car", "cars": "car", "sedan": "car", "sedans": "car", "hatchback": "car", "suv": "car", "jeep": "car", "taxi": "car", "van": "car", "vans": "car",
    "motorcycle": "motorcycle", "motorcycles": "motorcycle", "bike": "motorcycle", "bikes": "motorcycle", "scooter": "motorcycle", "scooters": "motorcycle",
    "auto_rickshaw": "rickshaw", "auto rickshaw": "rickshaw", "rickshaw": "rickshaw", "rickshaws": "rickshaw", "tuk tuk": "rickshaw", "cng": "rickshaw", "cycle_rickshaw": "rickshaw", "cycle rickshaw": "rickshaw",
    "bus": "bus", "buses": "bus", "minibus": "bus", "coach": "bus", "coaster": "bus",
    "truck": "truck", "trucks": "truck", "lorry": "truck", "pickup": "truck", "dumper": "truck",
    "qingqi": "qingqi", "qingqis": "qingqi", "loader rickshaw": "qingqi", "qingqi rickshaw": "qingqi", "chingchi": "qingqi",
    "cart": "donkey_cart", "carts": "donkey_cart", "donkey cart": "donkey_cart", "donkey_cart": "donkey_cart", "tonga": "donkey_cart", "horse cart": "donkey_cart", "hand cart": "donkey_cart",
    "bicycle": "bicycle", "bicycles": "bicycle", "cycle": "bicycle"
}

def load_ground_truth():
    with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as f:
        coco = json.load(f)
    img_by_id = {img["id"]: img["file_name"] for img in coco["images"]}
    cat_by_id = {cat["id"]: cat["name"] for cat in coco["categories"]}
    gt = defaultdict(lambda: defaultdict(int))
    for ann in coco["annotations"]:
        fname = img_by_id[ann["image_id"]]
        raw_cat = cat_by_id[ann["category_id"]].lower()
        cls_name = SYNONYM_MAP.get(raw_cat, raw_cat)
        if cls_name in VEHICLE_CLASSES:
            gt[fname][cls_name] += 1
    return gt

def parse_llm_reply(reply_text):
    counts = defaultdict(int)
    if not reply_text or "ERROR:" in reply_text:
        return counts

    for line in reply_text.strip().split("\n"):
        line = re.sub(r"[\*\#\-]", "", line).strip()
        m = re.match(r"^([a-zA-Z_\s]+)\s*[:=]\s*(\d+)", line)
        if m:
            v_type = m.group(1).strip().lower()
            count = int(m.group(2))
            cls_name = SYNONYM_MAP.get(v_type)
            if cls_name in VEHICLE_CLASSES:
                counts[cls_name] += count
    return counts

def compute_metrics(gt, preds):
    classes = VEHICLE_CLASSES
    totals = {c: {"tp": 0, "fp": 0, "fn": 0, "abs_err_sum": 0, "n_eval": 0} for c in classes}

    for fname, gt_counts in gt.items():
        if fname not in preds:
            continue
        p_counts = preds[fname]
        for c in classes:
            g = gt_counts[c]
            p = p_counts[c]
            tp = min(g, p)
            fp = max(0, p - g)
            fn = max(0, g - p)
            totals[c]["tp"] += tp
            totals[c]["fp"] += fp
            totals[c]["fn"] += fn
            totals[c]["abs_err_sum"] += abs(p - g)
            totals[c]["n_eval"] += 1

    per_class = {}
    for c in classes:
        tp = totals[c]["tp"]
        fp = totals[c]["fp"]
        fn = totals[c]["fn"]
        n_eval = max(1, totals[c]["n_eval"])
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        mae = totals[c]["abs_err_sum"] / n_eval
        per_class[c] = {
            "precision": round(prec, 3),
            "recall": round(rec, 3),
            "f1": round(f1, 3),
            "mae": round(mae, 3)
        }

    avg_f1 = sum(v["f1"] for v in per_class.values()) / len(classes)
    avg_mae = sum(v["mae"] for v in per_class.values()) / len(classes)
    return per_class, round(avg_f1, 3), round(avg_mae, 3)

def run_evaluation():
    if not os.path.exists(GROUND_TRUTH_PATH):
        print(f"[ERROR] Ground truth not found at: {GROUND_TRUTH_PATH}")
        return

    gt = load_ground_truth()
    print(f"Loaded Ground Truth for {len(gt)} benchmark images.")

    models_data = {}
    if os.path.exists(GPT4O_REPLIES_PATH):
        with open(GPT4O_REPLIES_PATH, "r", encoding="utf-8") as f:
            models_data["GPT-4o"] = json.load(f)
    if os.path.exists(CLAUDE_REPLIES_PATH):
        with open(CLAUDE_REPLIES_PATH, "r", encoding="utf-8") as f:
            models_data["Claude Sonnet"] = json.load(f)

    if not models_data:
        print("\n[NOTE] Neither gpt4o_replies.json nor claude_replies.json found.")
        print("Run 'python run_benchmark_500_random.py --openai-key ... --anthropic-key ...' to generate replies first.")
        return

    # 1. Main Results (Table 7.1)
    table_rows = []
    print("\n" + "="*80)
    print(f"{'MODEL':<16} | {'PROMPT':<18} | {'EVAL IMGS':<10} | {'MACRO F1':<10} | {'MACRO MAE':<10}")
    print("="*80)

    for model_name, replies in models_data.items():
        for prompt in ["zero_shot", "few_shot", "chain_of_thought"]:
            preds = {}
            for fname, p_dict in replies.items():
                if prompt in p_dict:
                    preds[fname] = parse_llm_reply(p_dict[prompt])

            if not preds:
                continue

            per_class, avg_f1, avg_mae = compute_metrics(gt, preds)
            print(f"{model_name:<16} | {prompt:<18} | {len(preds):<10} | {avg_f1:<10.3f} | {avg_mae:<10.3f}")

            for c, m in per_class.items():
                table_rows.append({
                    "model": model_name,
                    "prompt": prompt,
                    "class": c,
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "mae": m["mae"],
                    "evaluated_images": len(preds)
                })

    if table_rows:
        with open(OUTPUT_COMPARISON, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
            writer.writeheader()
            writer.writerows(table_rows)
        print(f"\nSaved Table 7.1 (Per-Class & Overall) to:\n  -> {OUTPUT_COMPARISON}")

    # 2. Condition Breakdown (Table 7.2)
    if os.path.exists(CONDITION_TAGS_PATH):
        tags = {}
        with open(CONDITION_TAGS_PATH, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                tags[row["filename"]] = row

        cond_rows = []
        for model_name, replies in models_data.items():
            for prompt in ["zero_shot", "few_shot", "chain_of_thought"]:
                preds = {fname: parse_llm_reply(p_dict[prompt]) for fname, p_dict in replies.items() if prompt in p_dict}
                if not preds:
                    continue

                for cond_col in ["density", "lighting", "location", "folder"]:
                    groups = defaultdict(dict)
                    for fname, p in preds.items():
                        if fname in tags:
                            c_val = tags[fname].get(cond_col, "unknown")
                            groups[c_val][fname] = p

                    for val, g_preds in groups.items():
                        sub_gt = {fn: gt[fn] for fn in g_preds.keys() if fn in gt}
                        _, avg_f1, avg_mae = compute_metrics(sub_gt, g_preds)
                        cond_rows.append({
                            "model": model_name,
                            "prompt": prompt,
                            "condition_type": cond_col,
                            "condition_value": val,
                            "macro_f1": avg_f1,
                            "macro_mae": avg_mae,
                            "n_images": len(g_preds)
                        })

        if cond_rows:
            with open(OUTPUT_CONDITION, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(cond_rows[0].keys()))
                writer.writeheader()
                writer.writerows(cond_rows)
            print(f"Saved Table 7.2 (Condition Breakdown) to:\n  -> {OUTPUT_CONDITION}")

if __name__ == "__main__":
    run_evaluation()
