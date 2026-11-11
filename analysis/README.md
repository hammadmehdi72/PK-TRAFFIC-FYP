# Analysis

Both scripts read their inputs from `results/` and reproduce the published numbers exactly.

| Script | Output | Paper section |
|---|---|---|
| `all_models_subsetB_protocol.py` | printed table = `results/all_models_subsetB_stats.txt` | fine-tuning results on Subset B (all five models, CIs, paired tests) |
| `recompute_stats.py` | `results/paper_revision_stats/R.json`, `V.json` | zero-shot results and the prompt study |

```bash
pip install numpy pandas scipy
python analysis/all_models_subsetB_protocol.py
python analysis/recompute_stats.py
```

Metrics are count-based, per image and class: matched = min(true, predicted), FP = max(0, predicted − true), FN = max(0, true − predicted). Confidence intervals use 1,000 bootstrap resamples (whole sequences for Subset C), and paired tests use the Wilcoxon signed-rank test.
