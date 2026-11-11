# Benchmark scripts

Scripts used to query the commercial models zero-shot, compute per-subset metrics and prepare the labelled data.

| Path | Purpose |
|---|---|
| `subset_A/run_benchmark_all.py`, `subset_A/compute_metrics_all.py` | Subset A (low-resolution web images): query GPT-4o / Claude, compute metrics |
| `subset_B/run_benchmark_500_random.py`, `subset_B/compute_metrics_500.py` | Subset B (multi-city video frames); `compute_metrics_500.py` also holds the shared reply parser used for every model |
| `subset_C/run_benchmark_roboflow.py`, `subset_C/compute_metrics_425.py` | Subset C (high-density congestion frames) |
| `run_llm_benchmark.py`, `benchmark.py`, `run_gemini.py` | early GPT-4o / Claude / Gemini querying scripts with zero-shot, few-shot and chain-of-thought prompts |
| `auto_annotate_pipeline.py`, `annotate_class_folders.py`, `annotate_traffic_conditions.py` | labelling and scene-condition tagging helpers |
| `prepare_clean_benchmark.py`, `rename_and_make_benchmark_ready.py` | build the benchmark folders from the Roboflow export |

## Configuration
- **API keys** are read from environment variables: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`.
- **Data location:** the images are not part of this repository. Set `PK_TRAFFIC_ROOT` to the folder that holds the benchmark folders and images (default: the current directory).

```bash
export PK_TRAFFIC_ROOT=/path/to/pk-traffic-data
export OPENAI_API_KEY=...
python benchmark/subset_B/run_benchmark_500_random.py --help
```
