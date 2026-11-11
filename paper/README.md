# Paper (v5)

IEEE conference-format paper: *Benchmarking Vision-Language Models on Pakistani Traffic Scenes* (PK-Traffic-1280).

| File | Content |
|---|---|
| `main.tex` | the paper (IEEEtran) |
| `figures/fig_pipeline.tex` | Fig. 1, study design (TikZ) |
| `figures/fig_density_recall.pdf` | zero-shot recall by vehicle density |
| `figures/fig_subsetB_results.pdf` | Subset B results: MAE with CI, precision vs recall, signed error |
| `figures/fig_examples.pdf` | labelled examples and per-class counts |
| `figures/source/` | data and `make_figs.py` used to draw the figures |
| `PK-Traffic_Paper_v5_preview.pdf` | quick preview (article class); compile `main.tex` for the final IEEE layout |

## Compile on Overleaf
1. Zip the contents of this folder (`main.tex` and `figures/`).
2. On overleaf.com choose **New Project → Upload Project** and select the zip.
3. Open `main.tex` and click **Recompile**. IEEEtran is built into Overleaf.

## Where the numbers come from
- Zero-shot sections: `analysis/recompute_stats.py` → `results/paper_revision_stats/R.json`, `V.json`
- Fine-tuning section: `analysis/all_models_subsetB_protocol.py` → `results/all_models_subsetB_stats.txt`
- Figures: `python figures/source/make_figs.py`
