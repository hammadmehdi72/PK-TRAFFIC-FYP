import os
import json
import csv
import re
from collections import defaultdict

DATA_ROOT = os.environ.get("PK_TRAFFIC_ROOT", ".")  # folder that holds the raw images and benchmark folders (not in this repo)
BENCH_DIR = os.path.join(DATA_ROOT, r"benchmark_traffic_roboflow")
COCO_PATH = os.path.join(BENCH_DIR, "_annotations.coco.json")
GPT_PATH = os.path.join(BENCH_DIR, "gpt4o_replies.json")
CLAUDE_PATH = os.path.join(BENCH_DIR, "claude_replies.json")

OUTPUT_CSV = os.path.join(BENCH_DIR, "comparison_results_425.csv")
PAIRED_CSV = os.path.join(BENCH_DIR, "paired_showdown_425.csv")

VEHICLE_CLASSES = ["car", "motorcycle", "auto_rickshaw", "bus", "truck", "qingqi", "donkey_cart", "bicycle"]

SYNONYM_MAP = {
    "car": "car", "cars": "car", "sedan": "car", "sedans": "car", "hatchback": "car", "suv": "car", "jeep": "car", "taxi": "car", "van": "car", "vans": "car",
    "motorcycle": "motorcycle", "motorcycles": "motorcycle", "bike": "motorcycle", "bikes": "motorcycle", "scooter": "motorcycle", "scooters": "motorcycle",
    "auto_rickshaw": "auto_rickshaw", "auto rickshaw": "auto_rickshaw", "rickshaw": "auto_rickshaw", "rickshaws": "auto_rickshaw", "tuk tuk": "auto_rickshaw", "cng": "auto_rickshaw", "cycle_rickshaw": "auto_rickshaw", "cycle rickshaw": "auto_rickshaw",
    "bus": "bus", "buses": "bus", "minibus": "bus", "coach": "bus", "coaster": "bus",
    "truck": "truck", "trucks": "truck", "lorry": "truck", "pickup": "truck", "dumper": "truck",
    "qingqi": "qingqi", "qingqis": "qingqi", "loader rickshaw": "qingqi", "qingqi rickshaw": "qingqi", "chingchi": "qingqi",
    "cart": "donkey_cart", "carts": "donkey_cart", "donkey cart": "donkey_cart", "donkey_cart": "donkey_cart", "tonga": "donkey_cart", "horse cart": "donkey_cart", "hand cart": "donkey_cart",
    "bicycle": "bicycle", "bicycles": "bicycle", "cycle": "bicycle"
}

def load_ground_truth():
    with open(COCO_PATH, "r", encoding="utf-8") as f:
        coco = json.load(f)
    img_by_id = {img["id"]: img["file_name"] for img in coco["images"]}
    cat_by_id = {cat["id"]: cat["name"].lower() for cat in coco["categories"]}
    gt = defaultdict(lambda: defaultdict(int))
    for ann in coco["annotations"]:
        fname = img_by_id[ann["image_id"]]
        raw_cat = cat_by_id[ann["category_id"]]
        cls_name = SYNONYM_MAP.get(raw_cat, raw_cat)
        if cls_name in VEHICLE_CLASSES:
            gt[fname][cls_name] += 1
    return gt, len(coco["images"])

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

def evaluate_model_mode(replies_data, gt, img_list, mode):
    classes = VEHICLE_CLASSES
    totals = {c: {"tp": 0, "fp": 0, "fn": 0, "err": 0} for c in classes}

    for fn in img_list:
        g = gt[fn]
        rep_text = replies_data.get(fn, {}).get(mode, "")
        p = parse_llm_reply(rep_text)

        for c in classes:
            gc = g[c]
            pc = p.get(c, 0)
            tp = min(gc, pc)
            fp = max(0, pc - gc)
            fn_ = max(0, gc - pc)
            totals[c]["tp"] += tp
            totals[c]["fp"] += fp
            totals[c]["fn"] += fn_
            totals[c]["err"] += abs(pc - gc)

    per_class = {}
    for c in classes:
        tp = totals[c]["tp"]
        fp = totals[c]["fp"]
        fn_ = totals[c]["fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn_) if (tp + fn_) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        mae = totals[c]["err"] / len(img_list) if len(img_list) > 0 else 0.0
        per_class[c] = {"p": prec, "r": rec, "f1": f1, "mae": mae}

    macro_prec = sum(v["p"] for v in per_class.values()) / len(classes)
    macro_rec = sum(v["r"] for v in per_class.values()) / len(classes)
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(classes)
    macro_mae = sum(v["mae"] for v in per_class.values()) / len(classes)

    return per_class, macro_prec, macro_rec, macro_f1, macro_mae

def main():
    gt, total_imgs = load_ground_truth()
    print(f"Loaded ground truth for {total_imgs} images.")

    with open(GPT_PATH, "r", encoding="utf-8") as f:
        gpt_data = json.load(f)
    with open(CLAUDE_PATH, "r", encoding="utf-8") as f:
        claude_data = json.load(f)

    img_list = sorted(list(set(gpt_data.keys()) & set(claude_data.keys())))
    print(f"Paired evaluation on {len(img_list)} images.\n")

    models = [("OpenAI GPT-4o", gpt_data), ("Anthropic Claude 3.5 Sonnet", claude_data)]
    modes = ["zero_shot", "few_shot", "chain_of_thought"]

    rows = []
    summary_table = []

    for m_name, m_data in models:
        for mode in modes:
            per_class, p_m, r_m, f1_m, mae_m = evaluate_model_mode(m_data, gt, img_list, mode)
            summary_table.append({
                "model": m_name,
                "mode": mode,
                "precision": round(p_m, 3),
                "recall": round(r_m, 3),
                "f1": round(f1_m, 3),
                "mae": round(mae_m, 3)
            })

            for c in VEHICLE_CLASSES:
                c_metrics = per_class[c]
                rows.append({
                    "model": m_name,
                    "prompt_mode": mode,
                    "class": c,
                    "precision": round(c_metrics["p"], 3),
                    "recall": round(c_metrics["r"], 3),
                    "f1": round(c_metrics["f1"], 3),
                    "mae": round(c_metrics["mae"], 3),
                    "n_images": len(img_list)
                })

    # Save detailed CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Save paired summary CSV
    with open(PAIRED_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_table[0].keys()))
        writer.writeheader()
        writer.writerows(summary_table)

    print("="*80)
    print("      TABLE 7.1: HEAD-TO-HEAD BENCHMARK RESULTS (ALL 425 IMAGES)      ")
    print("="*80)
    print(f"{'Model':<28} | {'Prompt Strategy':<18} | {'Precision':<10} | {'Recall':<8} | {'Macro F1':<10} | {'MAE':<8}")
    print("-"*80)
    for s in summary_table:
        print(f"{s['model']:<28} | {s['mode']:<18} | {s['precision']:<10.3f} | {s['recall']:<8.3f} | {s['f1']:<10.3f} | {s['mae']:<8.3f}")
    print("="*80)

    # Per-Class Zero-Shot Showdown
    gpt_zs_pc, _, _, _, _ = evaluate_model_mode(gpt_data, gt, img_list, "zero_shot")
    claude_zs_pc, _, _, _, _ = evaluate_model_mode(claude_data, gt, img_list, "zero_shot")

    print("\n" + "="*80)
    print("            PER-CLASS ZERO-SHOT PERFORMANCE SHOWDOWN (F1 & MAE)       ")
    print("="*80)
    print(f"{'Vehicle Class':<16} | {'GPT-4o F1':<12} | {'Claude F1':<12} | {'GPT-4o MAE':<12} | {'Claude MAE':<12} | {'Winner':<10}")
    print("-"*80)
    for c in VEHICLE_CLASSES:
        gf1 = gpt_zs_pc[c]["f1"]
        cf1 = claude_zs_pc[c]["f1"]
        gmae = gpt_zs_pc[c]["mae"]
        cmae = claude_zs_pc[c]["mae"]
        winner = "GPT-4o" if gf1 > cf1 else ("Claude" if cf1 > gf1 else "Tie")
        print(f"{c:<16} | {gf1:<12.3f} | {cf1:<12.3f} | {gmae:<12.3f} | {cmae:<12.3f} | {winner:<10}")
    print("="*80)

if __name__ == "__main__":
    main()
