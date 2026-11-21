# Posters

Four designs, each in two sizes. All numbers come from Subset B (427 held-out images, 3,941 vehicles), see `results/all_models_subsetB_stats.txt`.

| Design | Standee, 35 x 78 in | A1 portrait |
|---|---|---|
| A Sunset: dusk street illustration, warm colours | `standee_35x78in/PK-Traffic_Standee_A_Sunset.pdf` | `A1/PK-Traffic_A1_A_Sunset.pdf` |
| B Daylight: light background, real labelled frame | `standee_35x78in/PK-Traffic_Standee_B_Daylight.pdf` | `A1/PK-Traffic_A1_B_Daylight.pdf` |
| C Control Room: dark dashboard with recall gauges | `standee_35x78in/PK-Traffic_Standee_C_ControlRoom.pdf` | `A1/PK-Traffic_A1_C_ControlRoom.pdf` |
| D Cartoon Street: same characters as the explainer video | `standee_35x78in/PK-Traffic_Standee_D_CartoonStreet.pdf` | `A1/PK-Traffic_A1_D_CartoonStreet.pdf` |

The standees tell the full story (problem, dataset, contest, results, limits, live app). The A1 versions are shorter: they leave out the dataset breakdown, the bias chart and the app photos.

Print at 100% (actual size). The PDFs have no bleed; for a print shop, ask for the background to be extended by 3 mm or accept a thin white edge. The QR code opens this repository, so it must be public before the posters are shown.

**GPT-4o numbers.** The posters show the numbers after the GPT-4o re-run (see `results/gpt4o_rerun/`): MAE 0.519, recall 60%, precision 93%, bias -3.27, YOLO26 13% lower error. They were updated in the finished PDFs directly (the original design sources were not kept), so the old digits were covered and redrawn on top.
