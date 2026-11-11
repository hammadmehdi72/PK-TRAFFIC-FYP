PK-Traffic paper (v5) - Overleaf project

How to open on Overleaf
1. Go to overleaf.com > New Project > Upload Project.
2. Select this zip file (do not unzip it).
3. Open main.tex and click Recompile. The IEEEtran class is built into Overleaf.

Files
- main.tex: the paper
- figures/fig_pipeline.tex: Fig. 1, study design (TikZ, editable text)
- figures/fig_density_recall.pdf: recall by density (zero-shot)
- figures/fig_subsetB_results.pdf: Subset B results (MAE with CI, precision vs recall, bias)
- figures/fig_examples.pdf: labelled examples and per-class counts

Every number in the paper can be reproduced from the FYP folder:
- zero-shot sections: paper_revision_stats/recompute_stats.py (R.json, V.json)
- fine-tuning section: all_models_subsetB_protocol.py (all_models_subsetB_stats.txt)

figures/source/
- B_example.jpg, B_example.json: Subset B test frame and its hand-labelled boxes and model counts
- C_example.jpg, C_example.txt: Subset C training frame and its YOLO-format labels
- subsetB_per_image.csv: per-image counts for all 5 models on Subset B
- make_figs.py: run "python make_figs.py" here to rebuild fig_subsetB_results.pdf and fig_examples.pdf
