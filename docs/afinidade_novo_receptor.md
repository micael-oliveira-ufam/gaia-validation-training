# Treino local do substituto de afinidade para um receptor novo (ex.: 4JZX)

Este guia acompanha o pacote exportado por `tools/exportar_pacote_afinidade.py`
e também vale dentro do repositório completo. Ele serve para rodar, na sua
máquina (de preferência com GPU), o treino do modelo que prevê a **energia de
docking do AutoDock Vina** de um receptor, a partir das afinidades que a
plataforma já calculou.

## O que o modelo é (e não é)

* É um **substituto da pontuação do Vina**: prevê o `afinidade_kcal_mol` do
  docking, não a afinidade experimental (Kd, Ki, IC50).
* Um modelo por receptor. O modelo de um receptor não serve para outro.
* A tabela de treino herda os vieses do HTS de *Leishmania* (ponto único, sem
  dose-resposta, sem estereoquímica) e os do próprio Vina (a energia cresce com o
  tamanho da molécula). O treinador compara com uma linha de base que só usa
  propriedades globais; **se o ganho sobre ela for pequeno (< 0,05 de
  Spearman), o modelo só aprendeu tamanho**, e o relatório avisa.

## Receptores já registrados

| Código | Alvo |
|--------|------|
| 5USF | tirosil-tRNA sintetase de *L. donovani* |
| 2WUU | N-miristoiltransferase (NMT) de *L. donovani* |
| 9N67 | dihidroorotato desidrogenase (DHODH) de *L. braziliensis* |
| 4JZX | farnesil pirofosfato sintase (FPPS) de *L. major* (registrado na 3.91.0; **o modelo ainda não existe**, nasce do treino local) |

A identificação do 4JZX veio do relatório de validação do RCSB (ligante de
código 476, um bisfosfonato; IPE; Ca²⁺). Confira no RCSB antes de citar no texto.

No pacote vão as tabelas de afinidade do 5USF e do 2WUU (exemplos de formato e
dados reais). **A tabela do 9N67 não está no repositório**; só o modelo dele.

## Passo a passo

### 1. Ambiente

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# PyTorch primeiro, da roda que serve à sua placa (https://pytorch.org/get-started/locally/)
pip install torch
pip install -r envs/afinidade/requirements.txt openpyxl
```

`tools/criar_ambientes.py` faz o mesmo de forma guiada, se preferir.

### 2. Exportar as afinidades do docking do 4JZX

Na plataforma: Triagem em lote com docking contra o 4JZX e exportação
`afinidades_triagem_*.xlsx`. Pontos que mudam o resultado:

* **Caixa de docking.** Centre no ligante co-cristalizado (código 476) e use a
  mesma caixa em toda a triagem. Caixa diferente muda a energia e mistura
  protocolos na mesma tabela.
* **Metal e difosfato.** O sítio do FPPS tem Ca²⁺/Mg²⁺ e cadeias de difosfato.
  O Vina não modela coordenação metálica; a energia de bisfosfonatos e
  difosfatos é a menos confiável. Declare isso junto do resultado.
* **O nome do alvo no docking deve começar pelo código**, ex. `4JZX_...`: o
  preparador lê o receptor de `alvo_docking` (texto antes do primeiro `_`).

### 3. Preparar a tabela

```bash
python tools/preparar_afinidades.py \
    --hts data/qsar/leishmania_major_hts.csv.gz \
    --xlsx afinidades_triagem_*.xlsx \
    --saida data/qsar/afinidade_4JZX.csv.gz
```

**Confira o `afinidade_4JZX_relatorio.json` antes de treinar:**

* `receptor_assumido_linhas` deve ser **0**. Se o receptor não foi lido da
  planilha, o preparador assume **5USF** e marca `receptor_assumido=1`: essas
  linhas NÃO são do 4JZX. Corrija o nome do alvo na planilha ou separe-as.
* Veja quantas linhas tiveram energia positiva (inválidas, ficam de fora) e
  quantas não casaram com o HTS.

### 4. Treinar

```bash
python tools/treinar_afinidade.py --receptor 4JZX \
    --tabela data/qsar/afinidade_4JZX.csv.gz --saida resultados_afinidade_4JZX
```

Sem `--instalar` nada é copiado para a plataforma. Teste rápido de encanamento
(não é resultado): acrescente `--max-moleculas 2000 --arvores 50 --epocas 2`.

### 5. Ler o resultado com honestidade

Em `resultados_afinidade_4JZX/relatorio_afinidade.json`: Spearman/RMSE por
modelo na validação cruzada **agrupada por arcabouço**, a linha de base de
propriedades globais, o dispositivo usado e as contagens. Reporte o ganho sobre
a linha de base, não só o Spearman bruto. `afinidade_oof.csv.gz` traz a previsão
fora-da-dobra de cada molécula.

### 6. Instalar na plataforma

Só depois de aprovar o relatório:

```bash
python tools/treinar_afinidade.py --receptor 4JZX --tabela data/qsar/afinidade_4JZX.csv.gz --instalar
```

Copia para `data/generative_rl/afinidade/4JZX/`. O pacote exportado é
independente da plataforma; para instalar, copie essa pasta para o mesmo caminho
no repositório completo (a interface já lista o 4JZX na versão 3.91.0 ou
posterior).

## Regras para o Claude Code que rodar isso

Leia `AGENTS.md` (incluso) antes de qualquer alteração. Em resumo: não invente
dado, métrica ou citação; diga exatamente o que foi testado e com que dados;
teste com dado de enchimento ou amostra pequena é declarado como tal; investigue
a causa raiz em vez de remendar; código, comentários e mensagens em português do
Brasil; limitações ao lado do resultado; no fim, resumo na ordem: feito /
testado / não testado / pendente.
