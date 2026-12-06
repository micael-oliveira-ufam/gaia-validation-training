# GAIA — validation and training code

Code and data that support the numbers reported in the GAIA manuscript (J. Chem. Inf. Model., submitted):
QSAR validation, affinity-surrogate training and validation, generator/RL training, and the R scripts
for the figures. Snapshot taken from GAIA version **3.100.1** (the manuscript describes 3.98.2; the
versions in between changed no model, metric or published number — see the changelog in the manuscript).

**This repository does not contain the GAIA platform server.** Only the seven `backend/app/core/` modules
imported by the training scripts are included, so that training can be re-run. The server, the
front end and the MDeep component are not deposited; they are available from the corresponding
author on reasonable request (douglas.mota@ufam.edu.br).

## Layout

| Path | Content |
|---|---|
| `tools/validacao_qsar.py` | QSAR validation (scaffold GroupKFold, fixed seeds 42, 43, 44) |
| `tools/preparar_afinidades.py`, `treinar_afinidade.py` | Affinity tables and surrogate training |
| `tools/figuras_afinidade*.py` | Affinity validation figures |
| `tools/treinar_gerador_derivados.py`, `treinar_gaia.py` | Generator and RL training |
| `tools/gerar_derivados_rl_farmacocinetica.py`, `verificar_estereoquimica.py` | Derivative generation and stereochemistry check |
| `tools/qsar_leishmania.py`, `conferir_metricas.py` | QSAR module script and metric cross-check |
| `backend/app/core/` | `afinidade`, `dispositivo`, `ambiente`, `gerador_lm`, `gerador_rl`, `nucleos`, `qsar` (imported by the scripts) |
| `data/qsar/` | HTS table `leishmania_major_hts.csv.gz`, affinity tables `afinidade_*.csv.gz` and preparation reports |
| `data/generative_rl/` | Manifest, `meta.json` and trained weights of the four affinity models, RL generator, activity oracle |
| `docs/validacao_*`, `docs/resultados_treino` | Reports of the validation and training runs |
| `envs/afinidade/requirements.txt`, `tools/requirements.txt` | Dependencies |

## Reproducing

```bash
pip install -r tools/requirements.txt
python tools/validacao_qsar.py --hts data/qsar/leishmania_major_hts.csv.gz --saida out/
```

Run scripts from the repository root. Comments and documentation in the code are in Portuguese.

## Licence

Apache-2.0 (`LICENSE`, `NOTICE`). Third-party components keep their own licences.
Cite with `CITATION.cff` and the Zenodo DOI of the archived release.
