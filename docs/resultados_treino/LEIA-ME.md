# Resultados de treino (QSAR, afinidade e gerador RL)

Origem: `resultados_gaia.tar.gz` do treino local do orquestrador 3.61.0
(pasta `resultados_gaia/`). Aqui ficam os **relatórios**, para reprodutibilidade.
Os arquivos que a plataforma **lê para prever** estão em `data/generative_rl/`.

## O que a plataforma lê para prever (testado)

| Arquivo | Onde está | Para quê | Sem ele |
|---|---|---|---|
| `manifesto.json` | `data/generative_rl/` | Libera a abordagem RL e alimenta o painel de métricas da tela | RL aparece como "não treinada" (HTTP 409) |
| `rl.pt` | `data/generative_rl/` | Pesos do gerador ajustado por RL | RL indisponível |
| `rl.vocab.json` | `data/generative_rl/` | Vocabulário de caracteres do gerador | RL indisponível |
| `oraculo_atividade.joblib` | `data/generative_rl/` | Oráculo clássico de atividade (XGBoost sobre ECFP4); recompensa e ordenação | Foco em Leishmania sem oráculo clássico (aviso na resposta) |
| `meta.json` + `modelo.pt` | `data/generative_rl/afinidade/<receptor>/` | Afinidade prevista (substituto do docking) | Receptor sem afinidade prevista |

## O que NÃO é lido na predição (só relatório)

- Tudo em `qsar/` (CSVs, figuras, `relatorio.json`): o módulo QSAR da plataforma
  recalcula a partir de `data/qsar/*.csv.gz`; não carrega modelo treinado.
  O `modelo_qsar.joblib` citado em `manifesto_treino.json` **não veio** no
  arquivo recebido e a plataforma não o usa.
- `gerador/prior.pt` e `prior.vocab.json`: modelo-base antes do RL, usado só na
  comparação prior × final registrada no manifesto.
- `gerador/amostras_geradas.csv`, `gerador/graficos/`, `afinidade/afinidade_oof.csv.gz`,
  `afinidade/relatorio_afinidade.json`, `manifesto_treino.json`.

## Afinidade 5USF: não substituída

O arquivo recebido tem o modelo 5USF treinado na 3.61.0; a instalação já tinha um
5USF treinado na 3.70.0 (mesma arquitetura e mesmos 194.558 compostos, Spearman de
validação 0,9029 contra 0,9032). Foi mantido o mais novo. Os relatórios do 3.61.0
ficam aqui; o `modelo.pt` antigo não foi copiado.
