# Results

Class names: car, motorcycle, auto-rickshaw (`auto_rickshaw` / `rickshaw`), bus, truck, qingqi, donkey cart, bicycle.

| File | Content |
|---|---|
| `all_models_subsetB_stats.txt` | **Main result.** All five models on Subset B (427 images): macro/micro P/R/F1, MAE with 95% bootstrap CI, per-class F1, paired Wilcoxon tests. Produced by `analysis/all_models_subsetB_protocol.py` |
| `subsetB_per_image.csv` | Per-image ground truth and predicted counts for all five models on Subset B (427 rows) |
| `ALL_CORRECTLY_BENCHMARKED_DATA_REPLIES.csv` | Zero-shot GPT-4o and Claude counts with ground truth for all 1,313 collected images (`is_annotated = True` gives the 1,280 used). `phase`: Phase 0 = Subset A, Phase 1 & 2 = Subset B, Phase 3 = Subset C |
| `ALL_CORRECTLY_BENCHMARKED_DATA_ALL_PROMPTS_REPLIES.csv` | Same images with the zero-shot, few-shot and chain-of-thought replies |
| `GRAND_OVERALL_BENCHMARK_REPLIES.csv` | Prompt study on Subsets B and C (853 images) |
| `qwen_lora_replies.json`, `qwen_v3_replies.json` | Raw replies of fine-tuned Qwen2-VL v2 and v3 for each Subset B image |
| `qwen_lora_results.csv`, `qwen_v3_results.csv` | Per-class metrics written by the Qwen evaluation notebooks |
| `yolo26_subsetB_counts.csv` | YOLO26m predicted counts per Subset B image (confidence 0.25) |
| `yolo26_subsetB_metrics.csv` | YOLO26m per-class metrics on Subset B |
| `paper_revision_stats/R.json`, `V.json` | Zero-shot and prompt statistics used in the paper. Produced by `analysis/recompute_stats.py` |

Reproduce: `python analysis/all_models_subsetB_protocol.py` and `python analysis/recompute_stats.py` (both reproduce these files exactly).

**GPT-4o re-run (21 Nov 2026).** The 28 Subset B photos whose first GPT-4o zero-shot call failed (API error 429) were sent again. `all_models_subsetB_stats.txt`, `subsetB_per_image.csv` and `paper_revision_stats/` now include the re-run answers. The raw reply CSVs here are unchanged (they still hold the failed rows). First-run numbers, scripts and evidence: `gpt4o_rerun/`.
