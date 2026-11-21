# GPT-4o zero-shot: re-run of the 28 failed calls

On the first run, 28 Subset B photos got no GPT-4o zero-shot answer (API error 429, the OpenAI account was out of credits). They were counted as 0 vehicles. On 21 Nov 2026 the same 28 photos were sent again with the same zero-shot prompt, max_tokens 400, no temperature, JPEG input and the same reply parser. The API answered with `gpt-4o-2024-08-06` (the snapshot of the first run was not recorded). Cost about 0.08 USD. Nothing was invented or filled in by hand.

`RESULT.txt` has the numbers side by side (first run, with re-run, without the 28 photos). Raw evidence: `replies_rerun.json` (raw replies, model name, tokens). The original failed rows are still in `../ALL_CORRECTLY_BENCHMARKED_DATA_REPLIES.csv` unchanged.

| Folder / file | What it is |
|---|---|
| `retry_28.py` | the script that made the calls (the API key is typed into a hidden prompt, never stored) |
| `score_rerun.py` | scores the 28 answers and the three versions of the results |
| `protocol_output_first_run.txt`, `protocol_output_with_rerun.txt` | output of the unchanged Subset B protocol script (first run / with re-run). The first-run file is identical to the earlier `all_models_subsetB_stats.txt` |
| `stats_first_run/`, `stats_with_rerun/` | `R.json`, `V.json` from the unchanged `analysis/recompute_stats.py` logic, both versions |
| `make_*_variant.py`, `protocol_with_rerun.py`, `recompute_stats_with_rerun.py` | the protocol scripts with one change: failed GPT-4o rows are replaced by the re-run answers (`--no-rerun` gives the first run). They use paths on the author's PC, edit the paths at the top to run them |
| `compare_json.py`, `compare_out.txt` | which numbers changed between the two versions |

The files in `results/` (`all_models_subsetB_stats.txt`, `subsetB_per_image.csv`, `paper_revision_stats/`) and the paper now use the version with the re-run. `analysis/all_models_subsetB_protocol.py` run on the unchanged reply CSVs still gives the first-run numbers.
