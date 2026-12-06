# Figures of the manuscript and how each one was made

Scripts are in `R/` (R 4.3.3, ggplot2 3.4.4, patchwork 1.2.0, ragg 1.2.7, dplyr, tidyr; font Liberation Sans).
Rebuild the figures that have scripts with `cd R && sh run_all.sh` (writes the PNGs next to the scripts).
The final images used in the article are in `images/`.

| Figure | File in `images/` | How it was made | Input |
|---|---|---|---|
| TOC graphic | `toc.png` | `R/toc.R` | `R/p01.png` (lupeol derivative drawn with RDKit) |
| Figure 1 (architecture) | `fig1_u.png` | `R/diagrams.R` | none (schematic) |
| Figure 2 (generator flow) | `fig2_u.png` | `R/diagrams.R` | none (schematic) |
| Figure 3 (three readings) | `fig3.png` | `R/diagrams.R` | none (schematic) |
| QSAR model families | `fig_qsar.png` | `R/fig_qsar.R` | values transcribed from Tables 4 and 5, in the script |
| Scaffold-split models | `fig_scaf.png` | `R/fig_scaf.R` | values transcribed from the article tables, in the script |
| Size diagnostic of the affinity surrogates | `fig_size.png` | `R/fig_size.R` | values from the affinity report (3.96.0), in the script |
| Re-docking and surrogate validation | `fig_val.png` | `R/fig_val.R` | Table 8 and the model metadata (`data/generative_rl/afinidade/*/meta.json`), in the script |
| Cliff's delta, 20 parameters | `x-008.png` | taken from the source manuscript; **not redrawn** | `R/fig_delta.R` expects `R/dados/delta_cliff.csv`, not available |
| 254 derivatives, mass and logP planes | `x-009.png` | taken from the source manuscript; **not redrawn** | `R/fig_scatter254.R` expects `R/dados/derivados_254.csv`, not available |
| Twelve lupeol derivatives | `fig_derivados.png` | page of the platform report (version 3.58.0, 19 Oct 2026) with the added group highlighted | derivative report of the public instance |

Supporting Information figures: `supporting_information/` holds the interface captures of the public instance
(`web-01` to `web-05`, version 3.99.0, 5 Dec 2026), the reopened-job capture (`x-005.jpg`, version 3.58.0) and the
affinity validation panel (`x-010.png`, labels in Portuguese). The panel is produced by
`tools/figuras_afinidade.py` (`--lang en` for English labels) from the out-of-fold files of the four trainings; the
repository holds only the 5USF file, `docs/resultados_treino/afinidade/afinidade_oof.csv.gz`.
The size-bin figure is produced by `tools/figuras_afinidade_tamanho.py`.

## Update: Figures 1-3 (diagrams)

Figures 1, 2 and 3 of the manuscript were composed in BioRender (biorender.com) from text and layout specified by the authors and are stored as `images/fig1_biorender.png`, `images/fig2_biorender.png` and `images/fig3_biorender.png` (2752 x 1536 px; Fig. 3 cropped). Figure 1 (colour-icon version) had the Module 3 to Module 6 connector redrawn, and Figure 2 (colour-icon version) had a connector that wrongly started at the ranked derivatives removed, by pixel editing. These three are not produced by the R scripts; the earlier R versions (`fig1_u.png`, `fig2_u.png`, `fig3.png`) remain for reference.

## Equations figure

`images/fig_equations.png` summarises the five equations of the generator and ranking (Methods, "Ranking Functions"). It is drawn in Python/matplotlib by `R/fig_equations.py` (`python R/fig_equations.py out.png`); it does not use R or BioRender.
