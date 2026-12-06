#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QSAR farmacocinético para atividade contra *Leishmania*
=======================================================

O que este programa faz
-----------------------
1. Junta a tabela de predições ADMET (ADMET-AI, 41 desfechos + descritores
   físico-químicos) com os rótulos de atividade do ensaio de alto rendimento
   (HTS) de *Leishmania major*, molécula a molécula, pelo SMILES.
2. Mede, parâmetro a parâmetro, **o quanto cada um separa ativas de inativas**:
   teste de Mann-Whitney, delta de Cliff (tamanho de efeito) com intervalo de
   confiança por bootstrap, e AUC univariada.
3. Treina um painel de classificadores — regressão logística, random forest,
   extra trees, gradient boosting histogramado, XGBoost, random forest do
   XGBoost, LightGBM, CatBoost, perceptron multicamadas — em GPU ou CPU, com validação cruzada estratificada, e compara
   todos pelas métricas que importam em triagem virtual (PR-AUC e fator de
   enriquecimento), não só por acurácia.
4. Explica o melhor modelo: importância por permutação e, quando o `shap`
   estiver instalado, o diagrama de enxame que mostra **em que direção** cada
   parâmetro empurra a predição.
5. Grava o modelo em disco e prediz, para um SMILES digitado, a probabilidade
   de ele ser ativo.

Todas as figuras saem em 300 dpi, PNG e PDF, com a mesma identidade visual,
prontas para submissão.

Como rodar
----------
    # análise completa + treino
    python3 qsar_leishmania.py \\
        --admet resultados_ADMET_196k_moleculas.csv \\
        --hts   leishmania_major_hts.csv \\
        --saida resultados_qsar

    # predição de um SMILES novo, com o modelo já treinado
    python3 qsar_leishmania.py --prever "CC(=O)Oc1ccccc1C(=O)O" \\
                               --modelo resultados_qsar/modelo_qsar.joblib

Processamento
-------------
Todos os núcleos do processador são usados (``n_jobs=-1`` em tudo que aceita).
A GPU é usada pelo XGBoost (``device="cuda"``), pelo LightGBM e pelo CatBoost
quando houver placa compatível; a detecção é automática e, sem GPU, cada um cai
para CPU sem o usuário precisar mudar nada. Veja ``detectar_gpu()``.

Ressalva de método, que vale para tudo que sai daqui
----------------------------------------------------
Os rótulos vêm de **ensaio de ponto único**, sem confirmação dose-resposta, e o
conjunto não traz estereoquímica. Além disso, é um fenótipo celular: em ensaios
desse tipo as moléculas ativas tendem a ser mais lipofílicas e mais promíscuas
que as inativas, e parte do que o modelo aprende é esse viés de triagem — não
necessariamente mecanismo antiparasitário. Os parâmetros que mais separam as
classes neste conjunto (hERG, inibição de CYP2D6, logP, substrato de P-gp,
painéis de estresse oxidativo) são exatamente os que acompanham lipofilia e
promiscuidade, e isso está dito nas figuras e no relatório. O modelo é um
**priorizador de candidatos**, não um veredicto de atividade.

Referências dos métodos
-----------------------
- ADMET-AI: Swanson et al., *Bioinformatics*, 2024.
- Delta de Cliff: Cliff, *Psychological Bulletin*, 1993.
- Random forest: Breiman, *Machine Learning*, 2001.
- Extra trees: Geurts, Ernst & Wehenkel, *Machine Learning*, 2006.
- XGBoost: Chen & Guestrin, *KDD*, 2016.
- LightGBM: Ke et al., *NeurIPS*, 2017.
- CatBoost: Prokhorenkova et al., *NeurIPS*, 2018.
- Importância por permutação: Breiman, 2001; Altmann et al., *Bioinformatics*, 2010.
- SHAP: Lundberg & Lee, *NeurIPS*, 2017.
- Fator de enriquecimento em triagem virtual: Truchon & Bayly,
  *J Chem Inf Model*, 2007.
- Descritores e impressões digitais de Morgan: Rogers & Hahn,
  *J Chem Inf Model*, 2010 (RDKit).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

VERSAO = "1.0.0"

# ---------------------------------------------------------------------------
# 1. Identidade visual das figuras
# ---------------------------------------------------------------------------
# Paleta validada para daltonismo (deuteranopia/protanopia/tritanopia) e para
# contraste sobre fundo claro: azul e laranja são o par de maior separação
# disponível, e é por isso que são as DUAS classes; o verde entra só quando um
# terceiro nível é inevitável. Não trocar por "azul e vermelho" — essa dupla
# some em deuteranopia, que é o caso mais comum.
COR_INATIVA = "#2a78d6"   # azul
COR_ATIVA = "#eb6834"     # laranja
COR_TERCEIRA = "#1baf7a"  # verde-água
COR_NEUTRA = "#8a8984"
TINTA = "#16161a"
TINTA_SUAVE = "#52514e"
GRADE = "#e3e2de"
SUPERFICIE = "#ffffff"

# Divergente para tamanho de efeito: azul ↔ vermelho com cinza no meio. O
# ponto neutro PRECISA ser cinza: um matiz no meio faz "efeito nulo" parecer
# uma categoria.
DIVERGENTE = ("#184f95", "#2a78d6", "#9ec5f4", "#f0efec", "#f3a3a2", "#e34948", "#9c2423")


def preparar_estilo() -> None:
    """Estilo único para todas as figuras, em corpo de texto de publicação."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": SUPERFICIE,
        "figure.facecolor": SUPERFICIE,
        "axes.facecolor": SUPERFICIE,
        # Pilha de fontes sem serifa: a primeira que existir na máquina vence.
        # Nenhuma fonte é baixada — o programa roda offline.
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans"],
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelcolor": TINTA,
        "axes.edgecolor": GRADE,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "axes.axisbelow": True,
        # Eixo superior e direito fora: moldura fechada é tinta sem informação.
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRADE,
        "grid.linewidth": 0.7,
        "xtick.color": TINTA_SUAVE,
        "ytick.color": TINTA_SUAVE,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 2.0,
        "lines.markersize": 5.5,
        "text.color": TINTA,
        "pdf.fonttype": 42,     # fonte embutida como TrueType: editável no Illustrator
        "ps.fonttype": 42,
    })


def salvar(fig, pasta: Path, nome: str, registrar=print) -> None:
    """Grava a figura em PNG (para ver) e PDF vetorial (para submeter)."""
    import matplotlib.pyplot as plt
    pasta.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(pasta / f"{nome}.{ext}")
    plt.close(fig)
    registrar(f"   figura: {nome}.png / .pdf")


def _rodape(fig, texto: str, y: float = -0.015) -> None:
    """
    Nota de método no pé da figura. Limitação dita junto do resultado.

    `y` desce a nota em figuras que têm legenda embaixo — sem isso as duas se
    sobrepõem (foi o que acontecia no painel de distribuições).
    """
    fig.text(0.5, y, texto, ha="center", va="top",
             fontsize=7.2, color=TINTA_SUAVE, style="italic", wrap=True)


# ---------------------------------------------------------------------------
# 2. Processamento: núcleos e GPU
# ---------------------------------------------------------------------------
def lightgbm_executa_na_gpu() -> bool:
    """
    Prova, com um treino minúsculo, que ESTE LightGBM consegue usar a GPU.

    Era opt-in (``--lightgbm-gpu``) porque a roda do pip é compilada sem
    OpenCL e ``device="gpu"`` nela morre no ``fit`` com "No OpenCL device
    found" mesmo com placa NVIDIA — ter GPU não é ter LightGBM capaz de
    usá-la. Em vez de deixar o usuário descobrir isso, a sonda tenta: se o
    LightGBM aceitar, a GPU entra sozinha como no XGBoost e no CatBoost; se
    levantar, segue na CPU sem alarde. Aqui a sonda por treino é válida
    (ao contrário do XGBoost, que cai para CPU em silêncio) porque o
    LightGBM levanta de verdade.
    """
    try:
        import numpy as np
        import lightgbm as lgb
        x = np.random.RandomState(0).rand(64, 4)
        y = (x[:, 0] > 0.5).astype(int)
        lgb.LGBMClassifier(n_estimators=2, device="gpu", verbose=-1).fit(x, y)
        return True
    except Exception:  # noqa: BLE001 — qualquer falha significa "este LightGBM não usa GPU"
        return False


def detectar_gpu() -> Dict[str, Any]:
    """
    Descobre se há GPU NVIDIA utilizável, sem exigir que nada esteja instalado.

    A checagem é feita uma vez e passada adiante, porque algumas bibliotecas só
    falham na hora de treinar — e aí já se perdeu uma rodada inteira.

    Não serve sondar com um treino em ``device="cuda"``: o XGBoost 3.x NÃO
    levanta exceção sem placa, ele avisa e cai para CPU em silêncio. A sonda
    passava, o programa anunciava GPU que não existia e o LightGBM — que
    levanta de verdade — morria com "No OpenCL device found". Por isso a
    detecção olha o driver, que é o fato: ``torch.cuda`` quando houver torch,
    senão o ``nvidia-smi`` e os dispositivos em /dev.
    """
    info = {"disponivel": False, "nome": "", "fonte": "", "n_gpus": 0}
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            # `is_available()` só confirma driver e dispositivo. Ela devolve
            # True quando a roda do PyTorch instalada NÃO tem kernels para a
            # arquitetura da placa (GPU nova demais, ou antiga demais), e aí o
            # erro só aparece no primeiro kernel, dentro do treino:
            #   RuntimeError: CUDA error: no kernel image is available for
            #   execution on the device
            # Uma multiplicação minúscula resolve a dúvida em microssegundos,
            # antes de o XGBoost e o CatBoost receberem device="cuda".
            import warnings as _w
            try:
                with _w.catch_warnings():
                    _w.simplefilter("ignore")   # silencia o aviso do torch
                    maior, menor = torch.cuda.get_device_capability(0)
                    arqs = list(torch.cuda.get_arch_list() or [])
                    alvo = f"sm_{maior}{menor}"
                    if arqs and alvo not in arqs:
                        info["motivo"] = (
                            f"a GPU é {alvo} e o PyTorch instalado só traz "
                            f"kernels para {', '.join(arqs)}; tudo seguirá na CPU")
                        return info
                    a = torch.zeros(8, 8, device="cuda")
                    (a @ a).sum().item()
            except Exception as exc:  # noqa: BLE001
                info["motivo"] = (f"a GPU existe, mas não executou "
                                  f"({type(exc).__name__}); tudo seguirá na CPU")
                return info
            info.update(disponivel=True, fonte="torch",
                        nome=torch.cuda.get_device_name(0),
                        n_gpus=torch.cuda.device_count())
            return info
    except Exception:  # noqa: BLE001  (torch é opcional)
        pass

    import shutil
    import subprocess
    if shutil.which("nvidia-smi"):
        try:
            saida = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=12, check=False)
            nomes = [ln.strip() for ln in saida.stdout.splitlines() if ln.strip()]
            if saida.returncode == 0 and nomes:
                info.update(disponivel=True, fonte="nvidia-smi",
                            nome=nomes[0], n_gpus=len(nomes))
                return info
        except Exception:  # noqa: BLE001
            pass

    if any(Path(f"/dev/nvidia{i}").exists() for i in range(4)):
        info.update(disponivel=True, fonte="/dev/nvidia*", nome="GPU NVIDIA", n_gpus=1)
    return info


def _carregar_nucleos():
    """Carrega ``backend/app/core/nucleos.py`` pelo caminho, sem importar o
    pacote ``app`` (este script também roda sozinho, fora da plataforma)."""
    import importlib.util
    caminho = Path(__file__).resolve().parents[1] / "backend" / "app" / "core" / "nucleos.py"
    spec = importlib.util.spec_from_file_location("gaia_nucleos", caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


nucleos = _carregar_nucleos()


def n_nucleos() -> int:
    """Núcleos a usar: o limite pedido (``--nucleos``), senão todos os
    disponíveis ao processo, não os da máquina."""
    if nucleos.limite_atual() > 0:
        return nucleos.limite_atual()
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:          # macOS e Windows não têm sched_getaffinity
        return os.cpu_count() or 1


# ---------------------------------------------------------------------------
# 3. Dados
# ---------------------------------------------------------------------------
# Colunas que não são parâmetro: identificação, controle de execução e os
# percentis do DrugBank (que são uma recodificação monotônica do próprio valor,
# e entrariam no modelo como cópia perfeita de outra coluna).
COLUNAS_NAO_PARAMETRO = {
    "indice", "rotulo", "smiles", "smiles_canonico", "formula", "estado",
    "segundos", "erro", "ativo", "SMILES", "cid", "aid",
}

# Pares de colunas que são a mesma grandeza com dois nomes (a tabela vem do
# preparo da GAIA, que grava o descritor do RDKit e o do ADMET-AI). Manter as
# duas infla a importância do parâmetro e atrapalha a leitura das figuras.
SINONIMOS = {
    "logp": "logP",
    "massa_g_mol": "molecular_weight",
    "hbd": "hydrogen_bond_donors",
    "hba": "hydrogen_bond_acceptors",
}

# Nome legível de cada parâmetro, para as figuras. O que não estiver aqui
# aparece com o nome da coluna — é melhor um nome técnico do que um rótulo
# inventado.
ROTULOS = {
    "hERG": "hERG (bloqueio)", "CYP2D6_Veith": "Inibição de CYP2D6",
    "CYP3A4_Veith": "Inibição de CYP3A4", "CYP2C9_Veith": "Inibição de CYP2C9",
    "CYP1A2_Veith": "Inibição de CYP1A2", "CYP2C19_Veith": "Inibição de CYP2C19",
    "CYP2C9_Substrate_CarbonMangels": "Substrato de CYP2C9",
    "CYP2D6_Substrate_CarbonMangels": "Substrato de CYP2D6",
    "CYP3A4_Substrate_CarbonMangels": "Substrato de CYP3A4",
    "logP": "logP", "molecular_weight": "Massa molecular (g/mol)",
    "Pgp_Broccatelli": "Substrato de P-gp", "QED": "QED (semelhança a fármaco)",
    "tpsa": "TPSA (Å²)", "hydrogen_bond_donors": "Doadores de ligação de H",
    "hydrogen_bond_acceptors": "Aceptores de ligação de H",
    "stereo_centers": "Estereocentros", "Lipinski": "Regras de Lipinski cumpridas",
    "Lipophilicity_AstraZeneca": "Lipofilia (AstraZeneca)",
    "Solubility_AqSolDB": "Solubilidade aquosa (log mol/L)",
    "HydrationFreeEnergy_FreeSolv": "Energia livre de hidratação",
    "Caco2_Wang": "Permeabilidade Caco-2", "PAMPA_NCATS": "Permeabilidade PAMPA",
    "HIA_Hou": "Absorção intestinal humana", "Bioavailability_Ma": "Biodisponibilidade oral",
    "BBB_Martins": "Barreira hematoencefálica", "PPBR_AZ": "Ligação a proteínas plasmáticas (%)",
    "VDss_Lombardo": "Volume de distribuição", "Half_Life_Obach": "Meia-vida (h)",
    "Clearance_Hepatocyte_AZ": "Depuração (hepatócitos)",
    "Clearance_Microsome_AZ": "Depuração (microssomos)",
    "AMES": "Mutagenicidade (Ames)", "DILI": "Lesão hepática induzida por fármaco",
    "ClinTox": "Toxicidade clínica", "Carcinogens_Lagunin": "Carcinogenicidade",
    "LD50_Zhu": "DL50 aguda (log)", "Skin_Reaction": "Reação cutânea",
    "NR-AR": "Receptor de androgênio", "NR-AR-LBD": "Receptor de androgênio (LBD)",
    "NR-AhR": "Receptor de aril-hidrocarboneto", "NR-Aromatase": "Aromatase",
    "NR-ER": "Receptor de estrogênio", "NR-ER-LBD": "Receptor de estrogênio (LBD)",
    "NR-PPAR-gamma": "PPAR-γ", "SR-ARE": "Resposta antioxidante (ARE)",
    "SR-ATAD5": "Dano ao DNA (ATAD5)", "SR-HSE": "Choque térmico (HSE)",
    "SR-MMP": "Potencial de membrana mitocondrial", "SR-p53": "Via p53",
    "violacoes_lipinski": "Violações de Lipinski", "passa_lipinski": "Passa em Lipinski",
}


def rotulo(col: str) -> str:
    return ROTULOS.get(col, col)


def carregar_e_juntar(caminho_admet: Path, caminho_hts: Path,
                      registrar=print) -> Tuple[pd.DataFrame, List[str]]:
    """
    Lê as duas tabelas e junta pelo SMILES. Devolve o quadro e a lista de
    parâmetros numéricos aproveitáveis.
    """
    registrar(f"Lendo ADMET: {caminho_admet}")
    adm = pd.read_csv(caminho_admet, low_memory=False)
    registrar(f"   {len(adm):,} linhas, {adm.shape[1]} colunas")

    registrar(f"Lendo HTS:   {caminho_hts}")
    hts = pd.read_csv(caminho_hts)
    col_smiles_hts = "SMILES" if "SMILES" in hts.columns else hts.columns[0]
    col_ativo = "ativo" if "ativo" in hts.columns else hts.columns[1]
    registrar(f"   {len(hts):,} linhas")

    if "estado" in adm.columns:
        antes = len(adm)
        adm = adm[adm["estado"].astype(str) == "pronto"]
        if antes != len(adm):
            registrar(f"   {antes - len(adm)} linha(s) sem predição descartada(s)")

    col_smiles_adm = "smiles" if "smiles" in adm.columns else "smiles_canonico"
    df = adm.merge(hts[[col_smiles_hts, col_ativo]].rename(
        columns={col_smiles_hts: "_smi_hts", col_ativo: "ativo"}),
        left_on=col_smiles_adm, right_on="_smi_hts", how="inner")

    if df.empty:
        raise SystemExit(
            "Nenhuma molécula em comum entre as duas tabelas. Confira se o "
            "arquivo ADMET foi gerado a partir deste mesmo conjunto de HTS."
        )

    n_at = int(df["ativo"].sum())
    registrar(f"Juntadas: {len(df):,} moléculas | ativas {n_at:,} "
              f"({100 * n_at / len(df):.1f}%) | inativas {len(df) - n_at:,}")

    # Parâmetros: numéricos, sem percentil do DrugBank, sem sinônimo, com
    # variação e sem buraco grande.
    #
    # Colunas terminadas em ".1", ".2"…: a tabela ADMET traz "tpsa" duas vezes
    # (o descritor do RDKit e o do ADMET-AI, com o mesmo nome), e o pandas
    # desempata renomeando a segunda. São a mesma grandeza — entravam as duas,
    # dividiam importância e a figura mostrava um "tpsa.1" sem significado.
    import re as _re
    duplicadas = {c for c in df.columns
                  if _re.fullmatch(r"(.+)\.\d+", str(c))
                  and _re.fullmatch(r"(.+)\.\d+", str(c)).group(1) in df.columns}
    if duplicadas:
        registrar(f"   {len(duplicadas)} coluna(s) duplicada(s) descartada(s): "
                  + ", ".join(sorted(duplicadas)))

    cols = []
    for c in df.columns:
        if c in COLUNAS_NAO_PARAMETRO or c.startswith("_") or c in duplicadas:
            continue
        if c.endswith("_drugbank_approved_percentile"):
            continue
        if c in SINONIMOS:
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        v = df[c].to_numpy(dtype=float)
        if np.nanstd(v) == 0 or np.isfinite(v).sum() < 0.5 * len(v):
            continue
        cols.append(c)

    registrar(f"Parâmetros farmacocinéticos aproveitáveis: {len(cols)}")
    return df, cols


def anexar_afinidade(df: pd.DataFrame, caminho_tabela: Path | None,
                     caminho_oof: Path | None, registrar=print) -> Dict[str, List[str]]:
    """
    Junta ao quadro a afinidade de docking (medida) e/ou a prevista fora-da-dobra.
    A chave é o SMILES do HTS (coluna ``_smi_hts``), igual nas duas tabelas.
    Devolve {bloco: [colunas]} com os blocos de características extras.
    """
    blocos: Dict[str, List[str]] = {}
    if "_smi_hts" not in df.columns:
        registrar("   (sem coluna _smi_hts: afinidade não pôde ser ligada)")
        return blocos
    if caminho_tabela:
        t = pd.read_csv(caminho_tabela, low_memory=False)
        t = t.drop_duplicates("SMILES")
        t["afinidade_docking"] = np.where(t["afinidade_valida"] == 1, t["afinidade_kcal_mol"], np.nan)
        t["eficiencia_ligante"] = np.where(t["afinidade_valida"] == 1, t["eficiencia_ligante"], np.nan)
        t["docking_nao_coube"] = (t["afinidade_valida"] == 0).astype(float)
        t = t[["SMILES", "afinidade_docking", "eficiencia_ligante", "docking_nao_coube"]]
        n0 = len(df)
        df[["afinidade_docking", "eficiencia_ligante", "docking_nao_coube"]] = \
            df[["_smi_hts"]].merge(t, left_on="_smi_hts", right_on="SMILES", how="left") \
            [["afinidade_docking", "eficiencia_ligante", "docking_nao_coube"]].to_numpy()
        com = int(df["afinidade_docking"].notna().sum())
        registrar(f"   afinidade de docking (5USF): {com:,} de {n0:,} moléculas "
                  f"({100 * com / n0:.1f}%); as demais ficam vazias e são imputadas")
        blocos["docking_medido"] = ["afinidade_docking", "eficiencia_ligante", "docking_nao_coube"]
    if caminho_oof:
        o = pd.read_csv(caminho_oof, low_memory=False).drop_duplicates("SMILES")
        df["afinidade_prevista_oof"] = df[["_smi_hts"]].merge(
            o, left_on="_smi_hts", right_on="SMILES", how="left")["afinidade_prevista_oof"].to_numpy()
        com = int(df["afinidade_prevista_oof"].notna().sum())
        registrar(f"   afinidade prevista (fora-da-dobra): {com:,} moléculas")
        blocos["docking_previsto"] = ["afinidade_prevista_oof"]
    return blocos


# ---------------------------------------------------------------------------
# 4. O que separa ativas de inativas
# ---------------------------------------------------------------------------
def _cliffs_delta_ic(a: np.ndarray, i: np.ndarray, n_boot: int,
                     semente: int) -> Tuple[float, float]:
    """
    Intervalo de confiança de 95% do delta de Cliff por bootstrap percentil.

    Em 180 mil inativas, reamostrar tudo em cada repetição não cabe no tempo;
    um subconjunto de no máximo 4 000 por classe dá um intervalo honesto e
    roda em segundos. O delta publicado é o da amostra inteira — o bootstrap
    só mede a incerteza dele.
    """
    from scipy.stats import mannwhitneyu
    rng = np.random.default_rng(semente)
    tam_a, tam_i = min(len(a), 4000), min(len(i), 4000)
    saida = np.empty(n_boot)
    for b in range(n_boot):
        aa = rng.choice(a, tam_a, replace=True)
        ii = rng.choice(i, tam_i, replace=True)
        u = mannwhitneyu(aa, ii, alternative="two-sided").statistic
        saida[b] = 2 * (u / (tam_a * tam_i)) - 1
    return float(np.percentile(saida, 2.5)), float(np.percentile(saida, 97.5))


def analisar_separacao(df: pd.DataFrame, cols: Sequence[str], n_boot: int = 200,
                       semente: int = 42, registrar=print) -> pd.DataFrame:
    """
    Para cada parâmetro: médias e medianas por classe, teste de Mann-Whitney,
    delta de Cliff com IC95%, e AUC univariada.

    Por que delta de Cliff e não diferença de médias: com 195 mil moléculas
    qualquer diferença, por menor que seja, sai com p astronômicamente pequeno.
    O valor de p aqui não separa o que importa do que não importa — o tamanho
    de efeito separa. O delta é a probabilidade de uma ativa sorteada ter valor
    maior que uma inativa sorteada, reescalada para −1..+1, e é exatamente
    2·AUC−1, o que amarra as duas leituras numa só.
    """
    from scipy.stats import mannwhitneyu

    y = df["ativo"].to_numpy(dtype=int)
    linhas = []
    for c in cols:
        v = df[c].to_numpy(dtype=float)
        ok = np.isfinite(v)
        a, i = v[ok & (y == 1)], v[ok & (y == 0)]
        if len(a) < 30 or len(i) < 30:
            continue
        u, p = mannwhitneyu(a, i, alternative="two-sided")
        auc = u / (len(a) * len(i))
        delta = 2 * auc - 1
        lo, hi = _cliffs_delta_ic(a, i, n_boot, semente)
        # Diferença padronizada (g de Hedges), para quem prefere ler em desvios
        dp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(i) - 1) * i.var(ddof=1))
                     / max(len(a) + len(i) - 2, 1))
        g = (a.mean() - i.mean()) / dp if dp > 0 else 0.0
        linhas.append({
            "parametro": c, "rotulo": rotulo(c),
            "n_ativas": len(a), "n_inativas": len(i),
            "media_ativas": a.mean(), "media_inativas": i.mean(),
            "mediana_ativas": np.median(a), "mediana_inativas": np.median(i),
            "dp_ativas": a.std(ddof=1), "dp_inativas": i.std(ddof=1),
            "auc_univariada": auc, "cliffs_delta": delta,
            "ic95_inf": lo, "ic95_sup": hi,
            "hedges_g": g, "p_mannwhitney": p,
            "abs_delta": abs(delta),
        })

    R = pd.DataFrame(linhas).sort_values("abs_delta", ascending=False).reset_index(drop=True)
    # Controle de falsas descobertas, mesmo com p minúsculo: é o que a revisão
    # vai perguntar quando houver 50 testes na mesma tabela.
    R["p_bh"] = _benjamini_hochberg(R["p_mannwhitney"].to_numpy())
    registrar(f"Separação medida em {len(R)} parâmetros. "
              f"Os cinco maiores efeitos: "
              + ", ".join(f"{r.rotulo} (δ={r.cliffs_delta:+.2f})"
                          for r in R.head(5).itertuples()))
    return R


def _benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Correção de Benjamini-Hochberg (FDR). Ordem preservada na saída."""
    n = len(p)
    ordem = np.argsort(p)
    ajust = np.empty(n)
    menor = 1.0
    for posto, idx in enumerate(reversed(ordem), start=1):
        menor = min(menor, p[idx] * n / (n - posto + 1))
        ajust[idx] = menor
    return np.clip(ajust, 0, 1)


# ---------------------------------------------------------------------------
# 5. Figuras da análise QSAR
# ---------------------------------------------------------------------------
def figura_medias(R: pd.DataFrame, pasta: Path, n: int = 28, registrar=print) -> None:
    """
    A média de CADA parâmetro nas duas classes, no mesmo gráfico.

    As grandezas vão de probabilidade (0–1) a massa molecular (centenas), então
    a posição é padronizada (z em relação ao conjunto todo) para caberem num
    eixo só; o valor bruto de cada média vai escrito ao lado, que é o número que
    se cita. Barras empilhadas ou dois eixos y resolveriam isso de um jeito que
    engana: duas escalas num gráfico fazem qualquer diferença parecer o que o
    desenhista quiser.
    """
    import matplotlib.pyplot as plt

    d = R.head(n).iloc[::-1]
    # Padronização pela média e desvio do conjunto inteiro (ativas + inativas),
    # reconstruídos a partir das estatísticas por classe.
    za, zi = [], []
    for r in d.itertuples():
        n_t = r.n_ativas + r.n_inativas
        mu = (r.media_ativas * r.n_ativas + r.media_inativas * r.n_inativas) / n_t
        var = ((r.n_ativas * (r.dp_ativas ** 2 + (r.media_ativas - mu) ** 2)
                + r.n_inativas * (r.dp_inativas ** 2 + (r.media_inativas - mu) ** 2)) / n_t)
        s = np.sqrt(var) if var > 0 else 1.0
        za.append((r.media_ativas - mu) / s)
        zi.append((r.media_inativas - mu) / s)

    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8.6, 0.33 * len(d) + 1.9))

    # Haltere: a linha é a distância entre as médias, os pontos são as médias.
    for k in y:
        ax.plot([zi[k], za[k]], [k, k], color=GRADE, lw=2.4, zorder=1,
                solid_capstyle="round")
    ax.scatter(zi, y, s=46, color=COR_INATIVA, zorder=3, label="Inativas",
               edgecolor=SUPERFICIE, linewidth=1.1)
    ax.scatter(za, y, s=46, color=COR_ATIVA, zorder=3, label="Ativas",
               edgecolor=SUPERFICIE, linewidth=1.1)

    ax.axvline(0, color=COR_NEUTRA, lw=0.9, ls=(0, (4, 3)), zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([r.rotulo for r in d.itertuples()])
    ax.set_xlabel("Média padronizada (z do conjunto completo)")
    ax.set_title("Média de cada parâmetro farmacocinético, por classe de atividade",
                 loc="left", pad=12)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=2)

    # Os valores brutos, que é o que se cita no texto do artigo.
    lim = ax.get_xlim()
    folga = (lim[1] - lim[0]) * 0.012
    ax.set_xlim(lim[0], lim[1] + (lim[1] - lim[0]) * 0.22)
    for k, r in enumerate(d.itertuples()):
        x = max(za[k], zi[k]) + folga
        ax.text(x, k, f"{r.media_ativas:.3g} vs {r.media_inativas:.3g}",
                va="center", ha="left", fontsize=7.4, color=TINTA_SUAVE)

    _rodape(fig, f"n = {int(d.iloc[0].n_ativas + d.iloc[0].n_inativas):,} moléculas. "
                 "Rótulos de ensaio de ponto único, sem confirmação dose-resposta. "
                 "Os pontos são médias padronizadas; os números à direita são as médias brutas "
                 "(ativas vs inativas).")
    salvar(fig, pasta, "fig01_medias_por_parametro", registrar)


def figura_tamanho_efeito(R: pd.DataFrame, pasta: Path, n: int = 28,
                          registrar=print) -> None:
    """
    Quais parâmetros mais separam as classes, com incerteza.

    Ordenado por |δ|, com a barra de erro do bootstrap. A cor codifica a
    direção (maior nas ativas / maior nas inativas) e é redundante com a
    posição em relação ao zero — ninguém precisa distinguir cor para ler.
    """
    import matplotlib.pyplot as plt

    d = R.head(n).iloc[::-1]
    y = np.arange(len(d))
    cores = [COR_ATIVA if v > 0 else COR_INATIVA for v in d["cliffs_delta"]]

    fig, ax = plt.subplots(figsize=(8.0, 0.33 * len(d) + 1.9))
    ax.barh(y, d["cliffs_delta"], color=cores, height=0.62, zorder=2)
    ax.errorbar(d["cliffs_delta"], y,
                xerr=[d["cliffs_delta"] - d["ic95_inf"], d["ic95_sup"] - d["cliffs_delta"]],
                fmt="none", ecolor=TINTA_SUAVE, elinewidth=0.9, capsize=2.2, zorder=3)
    ax.axvline(0, color=TINTA, lw=1.0, zorder=4)

    # Faixas de leitura do tamanho de efeito (Romano et al., 2006, para δ):
    # desprezível < 0,147; pequeno < 0,33; médio < 0,474; grande acima.
    for limiar in (0.147, 0.33, 0.474):
        for s in (-1, 1):
            ax.axvline(s * limiar, color=GRADE, lw=0.8, ls=(0, (2, 3)), zorder=0)

    ax.set_yticks(y)
    ax.set_yticklabels([r.rotulo for r in d.itertuples()])
    # A direção vai no próprio rótulo do eixo, não em notas flutuantes acima
    # dele: ancoradas no topo dos eixos, elas batiam no título à esquerda em
    # qualquer figura com título dessa largura.
    ax.set_xlabel("Delta de Cliff  (−1 … +1)\n"
                  "◀ maior nas inativas          maior nas ativas ▶")
    ax.set_title("Quanto cada parâmetro separa ativas de inativas", loc="left", pad=14)
    ax.grid(axis="y", visible=False)

    _rodape(fig, "Barras: delta de Cliff (δ = 2·AUC − 1). Hastes: IC 95% por bootstrap. "
                 "Linhas pontilhadas: limiares de efeito desprezível, pequeno e médio "
                 "(Romano et al., 2006). Todos os p de Mann-Whitney corrigidos por "
                 "Benjamini-Hochberg estão na planilha.")
    salvar(fig, pasta, "fig02_tamanho_de_efeito", registrar)


def figura_auc_univariada(R: pd.DataFrame, pasta: Path, n: int = 28,
                          registrar=print) -> None:
    """Poder de discriminação de cada parâmetro sozinho, como classificador."""
    import matplotlib.pyplot as plt

    d = R.head(n).copy()
    # AUC "espelhada": um parâmetro com AUC 0,38 discrimina tão bem quanto um
    # com 0,62, só que na direção oposta. Comparar os dois sem espelhar faz o
    # segundo parecer pior que o acaso.
    d["auc_dir"] = np.where(d["auc_univariada"] >= 0.5,
                            d["auc_univariada"], 1 - d["auc_univariada"])
    d = d.sort_values("auc_dir").iloc[-n:]
    y = np.arange(len(d))
    cores = [COR_ATIVA if v >= 0.5 else COR_INATIVA for v in d["auc_univariada"]]

    fig, ax = plt.subplots(figsize=(7.6, 0.33 * len(d) + 1.9))
    ax.barh(y, d["auc_dir"] - 0.5, left=0.5, color=cores, height=0.62, zorder=2)
    ax.axvline(0.5, color=TINTA, lw=1.0, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([r.rotulo for r in d.itertuples()])
    ax.set_xlim(0.5, max(0.56, d["auc_dir"].max() * 1.06))
    ax.set_xlabel("AUC univariada (0,5 = sem discriminação)")
    ax.set_title("Cada parâmetro isolado como classificador de atividade",
                 loc="left", pad=12)
    ax.grid(axis="y", visible=False)
    for k, r in enumerate(d.itertuples()):
        ax.text(r.auc_dir + 0.0022, k, f"{r.auc_dir:.3f}", va="center",
                fontsize=7.6, color=TINTA_SUAVE)
    _rodape(fig, "Laranja: valor maior nas ativas. Azul: maior nas inativas (AUC espelhada "
                 "para 1−AUC, pois discrimina igual na direção oposta). Nenhum parâmetro "
                 "isolado substitui o modelo multivariado.")
    salvar(fig, pasta, "fig03_auc_univariada", registrar)


def figura_distribuicoes(df: pd.DataFrame, R: pd.DataFrame, pasta: Path,
                         n: int = 8, registrar=print) -> None:
    """
    A distribuição inteira dos parâmetros de maior efeito, não só a média.

    Médias escondem bimodalidade e cauda. Violinos partidos põem as duas
    classes no mesmo eixo, com a mediana marcada.
    """
    import matplotlib.pyplot as plt

    alvos = R.head(n)["parametro"].tolist()
    ncol = 4
    nlin = int(np.ceil(len(alvos) / ncol))
    fig, axes = plt.subplots(nlin, ncol, figsize=(3.1 * ncol, 2.65 * nlin))
    axes = np.atleast_1d(axes).ravel()
    y = df["ativo"].to_numpy(dtype=int)

    for ax, col in zip(axes, alvos):
        v = df[col].to_numpy(dtype=float)
        ok = np.isfinite(v)
        a, i = v[ok & (y == 1)], v[ok & (y == 0)]
        for dados, cor, lado in ((i, COR_INATIVA, -1), (a, COR_ATIVA, +1)):
            # orientation= substituiu vert= no Matplotlib 3.11; o nome antigo
            # ainda funciona, mas sai em 3.13 e enche a saída de avisos.
            try:
                partes = ax.violinplot(dados, positions=[0], orientation="horizontal",
                                       widths=1.6, showextrema=False, showmedians=False)
            except TypeError:        # Matplotlib anterior a 3.11
                partes = ax.violinplot(dados, positions=[0], vert=False,
                                       widths=1.6, showextrema=False, showmedians=False)
            for corpo in partes["bodies"]:
                caminho = corpo.get_paths()[0]
                m = caminho.vertices[:, 1].mean()
                # Metade de cada violino: a de cima é ativa, a de baixo inativa.
                caminho.vertices[:, 1] = np.clip(
                    caminho.vertices[:, 1], m, np.inf) if lado > 0 else np.clip(
                    caminho.vertices[:, 1], -np.inf, m)
                corpo.set_facecolor(cor)
                corpo.set_alpha(0.78)
                corpo.set_edgecolor(SUPERFICIE)
                corpo.set_linewidth(0.8)
            med = float(np.median(dados))
            ax.plot([med, med], [0, 0 + 0.52 * lado], color=SUPERFICIE, lw=2.6, zorder=5)
            ax.plot([med, med], [0, 0 + 0.52 * lado], color=TINTA, lw=1.2, zorder=6)
        ax.set_yticks([])
        ax.set_title(rotulo(col), fontsize=9.2, loc="left")
        linha = R[R["parametro"] == col].iloc[0]
        ax.set_xlabel(f"δ = {linha.cliffs_delta:+.2f}", fontsize=8.2, color=TINTA_SUAVE)
        ax.grid(axis="y", visible=False)

    for ax in axes[len(alvos):]:
        ax.axis("off")

    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=COR_ATIVA, label="Ativas (metade superior)"),
                        Patch(facecolor=COR_INATIVA, label="Inativas (metade inferior)")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.035))
    fig.suptitle("Distribuição completa dos parâmetros de maior efeito",
                 x=0.5, y=1.0, fontsize=12, fontweight="bold")
    fig.tight_layout()
    _rodape(fig, "Violinos partidos; traço vertical é a mediana. δ: delta de Cliff.",
            y=-0.075)
    salvar(fig, pasta, "fig04_distribuicoes", registrar)


def figura_correlacao(df: pd.DataFrame, R: pd.DataFrame, pasta: Path,
                      n: int = 24, registrar=print) -> None:
    """
    Quanto os parâmetros repetem uns aos outros.

    Importância de modelo se dilui entre parâmetros correlacionados: dois que
    dizem a mesma coisa dividem o crédito e parecem menos importantes do que a
    informação que carregam. Esta figura é o que permite ler a de importância
    sem tirar conclusão errada.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform

    cols = R.head(n)["parametro"].tolist()
    M = df[cols].astype(float).corr(method="spearman").to_numpy()
    M = np.nan_to_num(M, nan=0.0)
    # Agrupamento por correlação: blocos de parâmetros redundantes ficam juntos.
    d = np.clip(1 - np.abs(M), 0, 2)
    np.fill_diagonal(d, 0.0)
    ordem = leaves_list(linkage(squareform(d, checks=False), method="average"))
    M = M[np.ix_(ordem, ordem)]
    nomes = [rotulo(cols[k]) for k in ordem]

    cmap = LinearSegmentedColormap.from_list("div", DIVERGENTE)
    fig, ax = plt.subplots(figsize=(0.33 * n + 3.4, 0.33 * n + 2.6))
    im = ax.imshow(M, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(nomes)))
    ax.set_xticklabels(nomes, rotation=90, fontsize=7.6)
    ax.set_yticks(range(len(nomes)))
    ax.set_yticklabels(nomes, fontsize=7.6)
    ax.grid(visible=False)
    ax.set_title("Correlação entre os parâmetros (Spearman, agrupada)",
                 loc="left", pad=12)
    cb = fig.colorbar(im, ax=ax, shrink=0.62, pad=0.02)
    cb.set_label("ρ de Spearman", fontsize=8.6)
    cb.outline.set_visible(False)
    _rodape(fig, "Cinza no meio é correlação nula, de propósito: um matiz ali faria "
                 "'sem correlação' parecer uma categoria. Blocos escuros são grupos de "
                 "parâmetros redundantes, que dividem importância entre si no modelo.")
    salvar(fig, pasta, "fig05_correlacao", registrar)


def figura_espaco_pk(X: np.ndarray, y: np.ndarray, pasta: Path,
                     semente: int = 42, registrar=print) -> None:
    """Projeção do espaço farmacocinético em duas componentes principais."""
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(semente)
    # Amostra equilibrada: 180 mil pontos azuis cobririam os laranjas e o
    # gráfico diria só "há mais inativas", que já se sabe.
    idx_a = np.where(y == 1)[0]
    idx_i = np.where(y == 0)[0]
    k = min(6000, len(idx_a), len(idx_i))
    sel = np.concatenate([rng.choice(idx_a, k, replace=False),
                          rng.choice(idx_i, k, replace=False)])
    Z = PCA(n_components=2, random_state=semente).fit_transform(
        StandardScaler().fit_transform(np.nan_to_num(X[sel])))
    ys = y[sel]

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.scatter(Z[ys == 0, 0], Z[ys == 0, 1], s=7, color=COR_INATIVA, alpha=0.30,
               linewidths=0, label=f"Inativas (n={k:,})")
    ax.scatter(Z[ys == 1, 0], Z[ys == 1, 1], s=7, color=COR_ATIVA, alpha=0.30,
               linewidths=0, label=f"Ativas (n={k:,})")
    for classe, cor in ((0, COR_INATIVA), (1, COR_ATIVA)):
        pts = Z[ys == classe]
        ax.scatter(pts[:, 0].mean(), pts[:, 1].mean(), s=180, marker="X",
                   color=cor, edgecolor=SUPERFICIE, linewidth=1.6, zorder=5)
    ax.set_xlabel("Componente principal 1")
    ax.set_ylabel("Componente principal 2")
    ax.set_title("Espaço farmacocinético das duas classes", loc="left", pad=12)
    leg = ax.legend(loc="best", markerscale=2.4)
    for h in leg.legend_handles:
        h.set_alpha(1.0)
    _rodape(fig, "Amostra equilibrada das duas classes, para a classe maior não cobrir a "
                 "menor. X: centroide de cada classe. A sobreposição é o ponto: nenhum "
                 "corte simples no espaço farmacocinético separa as classes.")
    salvar(fig, pasta, "fig06_espaco_farmacocinetico", registrar)


# ---------------------------------------------------------------------------
# 6. Painel de classificadores
# ---------------------------------------------------------------------------
def fator_enriquecimento(y: np.ndarray, p: np.ndarray, fracao: float) -> float:
    """
    Fator de enriquecimento (Truchon & Bayly, 2007): quantas vezes mais ativas
    aparecem no topo da lista ordenada pelo escore do que apareceriam por acaso.

    É a métrica que diz se o modelo serve para triagem virtual. Acurácia não
    serve: com 9% de ativas, chutar "inativa" sempre dá 91% de acerto.
    """
    n = len(y)
    k = max(1, int(round(fracao * n)))
    topo = np.argsort(-p)[:k]
    taxa_topo = y[topo].mean()
    taxa_total = y.mean()
    return float(taxa_topo / taxa_total) if taxa_total > 0 else float("nan")


def construir_modelos(semente: int, gpu: Dict[str, Any], n_jobs: int,
                      registrar=print) -> Dict[str, Any]:
    """
    O painel. Cada família erra de um jeito diferente; comparar várias é o que
    mostra se o sinal está nos dados ou no feitio de um algoritmo.

    Todos recebem compensação de classe (9% de ativas): sem isso o modelo
    aprende a dizer "inativa" e acerta 91% sem ter aprendido nada.
    """
    from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                                  RandomForestClassifier)
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    def com_escala(est):
        """Só os modelos sensíveis a escala passam por padronização."""
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("esc", StandardScaler()), ("est", est)])

    def so_imputa(est):
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("est", est)])

    modelos: Dict[str, Any] = {}

    modelos["Regressão logística"] = com_escala(LogisticRegression(
        max_iter=3000, class_weight="balanced", n_jobs=n_jobs,
        random_state=semente, solver="lbfgs"))

    modelos["Random forest"] = so_imputa(RandomForestClassifier(
        n_estimators=600, min_samples_leaf=2, max_features="sqrt",
        class_weight="balanced_subsample", n_jobs=n_jobs,
        random_state=semente))

    modelos["Extra trees"] = so_imputa(ExtraTreesClassifier(
        n_estimators=600, min_samples_leaf=2, max_features="sqrt",
        class_weight="balanced_subsample", n_jobs=n_jobs,
        random_state=semente))

    # O HistGradientBoosting aceita NaN nativamente — não leva imputador, de
    # propósito: a ausência de uma predição ADMET é informação.
    modelos["Gradient boosting (hist)"] = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
        l2_regularization=1.0, class_weight="balanced",
        early_stopping=True, validation_fraction=0.1, random_state=semente)

    modelos["Perceptron multicamadas"] = com_escala(MLPClassifier(
        hidden_layer_sizes=(256, 128), activation="relu", alpha=1e-4,
        batch_size=512, learning_rate_init=1e-3, max_iter=60,
        early_stopping=True, n_iter_no_change=6, random_state=semente))

    try:
        import xgboost as xgb
        par = dict(n_estimators=700, learning_rate=0.06, max_depth=7,
                   subsample=0.85, colsample_bytree=0.75, min_child_weight=4,
                   reg_lambda=1.5, eval_metric="aucpr", random_state=semente,
                   n_jobs=n_jobs, tree_method="hist")
        if gpu["disponivel"]:
            par["device"] = "cuda"
        modelos["XGBoost"] = xgb.XGBClassifier(**par)
        # Floresta aleatória do XGBoost (3.43.0): mesmo motor do boosting, em
        # GPU ou CPU conforme ``gpu``. Complementa o random forest do
        # scikit-learn (que segue no painel, só CPU) com uma versão que usa
        # a placa. Sem class_weight no XGBRF: compensa pelo peso da positiva.
        modelos["Random forest (XGBoost)"] = xgb.XGBRFClassifier(
            n_estimators=1, num_parallel_tree=400, learning_rate=1.0, max_depth=10,
            subsample=0.8, colsample_bynode=0.3, min_child_weight=2, reg_lambda=1.0,
            eval_metric="aucpr", random_state=semente, n_jobs=n_jobs,
            tree_method="hist", device=par.get("device", "cpu"),
            scale_pos_weight=gpu.get("peso_positiva", 1.0))
    except ImportError:
        registrar("   XGBoost não instalado — família pulada (pip install xgboost)")

    try:
        import lightgbm as lgb
        par = dict(n_estimators=800, learning_rate=0.05, num_leaves=63,
                   min_child_samples=30, subsample=0.85, subsample_freq=1,
                   colsample_bytree=0.75, reg_lambda=1.0, class_weight="balanced",
                   random_state=semente, n_jobs=n_jobs, verbose=-1)
        if gpu.get("lightgbm_gpu"):
            # Só por pedido explícito (--lightgbm-gpu): a roda distribuída pelo
            # pip é compilada SEM OpenCL, e nela device="gpu" falha no fit com
            # "No OpenCL device found" mesmo numa máquina com placa NVIDIA —
            # ter GPU não é o mesmo que ter LightGBM capaz de usá-la.
            par["device"] = "gpu"
        modelos["LightGBM"] = lgb.LGBMClassifier(**par)
    except ImportError:
        registrar("   LightGBM não instalado — família pulada (pip install lightgbm)")

    try:
        from catboost import CatBoostClassifier
        par = dict(iterations=700, learning_rate=0.06, depth=7, l2_leaf_reg=3.0,
                   auto_class_weights="Balanced", random_seed=semente,
                   verbose=0, thread_count=n_jobs)
        if gpu["disponivel"]:
            par["task_type"] = "GPU"
        modelos["CatBoost"] = so_imputa(CatBoostClassifier(**par))
    except ImportError:
        registrar("   CatBoost não instalado — família pulada (pip install catboost)")

    return modelos


def avaliar_modelos(X: np.ndarray, y: np.ndarray, modelos: Dict[str, Any],
                    k: int = 5, semente: int = 42, registrar=print
                    ) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """
    Validação cruzada estratificada de k dobras para todos os modelos.

    Guarda as probabilidades fora-da-dobra de cada um: é com elas que as curvas
    ROC e precisão-revocação são desenhadas, e é a única forma honesta de
    comparar — curva feita no conjunto de treino mede memorização.
    """
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                                 f1_score, matthews_corrcoef, roc_auc_score)

    dobras = StratifiedKFold(n_splits=k, shuffle=True, random_state=semente)
    particoes = list(dobras.split(X, y))
    linhas, guardado = [], {}

    for nome, modelo in modelos.items():
        t0 = time.time()
        p_oof = np.full(len(y), np.nan)
        try:
            for treino, teste in particoes:
                m = clone(modelo)
                m.fit(X[treino], y[treino])
                p_oof[teste] = m.predict_proba(X[teste])[:, 1]
        except Exception as exc:  # noqa: BLE001
            # Uma família que não roda nesta máquina (GPU ausente, biblioteca
            # pela metade) não pode derrubar a comparação inteira.
            registrar(f"   {nome}: falhou e foi descartado — {type(exc).__name__}: {exc}"[:160])
            continue

        dur = time.time() - t0
        pred = (p_oof >= 0.5).astype(int)
        linhas.append({
            "modelo": nome,
            "roc_auc": roc_auc_score(y, p_oof),
            "pr_auc": average_precision_score(y, p_oof),
            "mcc": matthews_corrcoef(y, pred),
            "acuracia_equilibrada": balanced_accuracy_score(y, pred),
            "f1": f1_score(y, pred),
            "ef_1pct": fator_enriquecimento(y, p_oof, 0.01),
            "ef_5pct": fator_enriquecimento(y, p_oof, 0.05),
            "segundos": dur,
        })
        guardado[nome] = {"p_oof": p_oof}
        registrar(f"   {nome:<26s} ROC-AUC {linhas[-1]['roc_auc']:.4f} | "
                  f"PR-AUC {linhas[-1]['pr_auc']:.4f} | "
                  f"EF 1% {linhas[-1]['ef_1pct']:.2f}× | {dur:.0f}s")

    if not linhas:
        raise SystemExit("Nenhum modelo pôde ser treinado nesta máquina.")
    # Ordenação por PR-AUC: com 9% de positivos, é a métrica que reflete o uso
    # real (ordenar uma biblioteca e pegar o topo). ROC-AUC infla com a classe
    # majoritária e empata modelos que se comportam muito diferente no topo.
    tabela = pd.DataFrame(linhas).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    return tabela, guardado


def montar_comite(X: np.ndarray, y: np.ndarray, modelos: Dict[str, Any],
                  tabela: pd.DataFrame, guardado: Dict[str, Dict[str, Any]],
                  criterio: str = "pr_auc", k: int = 3, registrar=print
                  ) -> Tuple[Any, List[str], Dict[str, float]]:
    """
    Junta os `k` melhores algoritmos num comitê de voto suave (média das
    probabilidades) e devolve (comitê treinado, nomes, métricas do comitê).

    Por que um comitê, e não só o primeiro colocado
    -----------------------------------------------
    As famílias erram de jeitos diferentes: o XGBoost erra num canto do
    espaço químico, o extra trees em outro. A média das probabilidades
    cancela parte do erro que não é comum aos dois, e costuma sair à frente
    de qualquer um sozinho — sobretudo no topo da lista ordenada, que é o
    que a triagem virtual usa. Como o comitê tem de ser comparado pelo
    mesmo critério que os demais, as métricas abaixo são calculadas sobre a
    MÉDIA DAS PROBABILIDADES FORA-DA-DOBRA já guardadas, sem re-treinar
    nada: é a comparação honesta, na mesma régua.

    `criterio` escolhe por qual métrica os `k` são selecionados — PR-AUC por
    padrão, ROC-AUC ou acurácia equilibrada se quem roda preferir.
    """
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                                 f1_score, matthews_corrcoef, roc_auc_score)

    if criterio not in tabela.columns:
        criterio = "pr_auc"
    ordenada = tabela.sort_values(criterio, ascending=False)
    nomes = [n for n in ordenada["modelo"].tolist()[:max(1, k)] if n in guardado]
    if len(nomes) < 2:
        return None, nomes, {}

    p_media = np.mean([guardado[n]["p_oof"] for n in nomes], axis=0)
    pred = (p_media >= 0.5).astype(int)
    metricas = {
        "roc_auc": roc_auc_score(y, p_media),
        "pr_auc": average_precision_score(y, p_media),
        "mcc": matthews_corrcoef(y, pred),
        "acuracia_equilibrada": balanced_accuracy_score(y, pred),
        "f1": f1_score(y, pred),
        "ef_1pct": fator_enriquecimento(y, p_media, 0.01),
        "ef_5pct": fator_enriquecimento(y, p_media, 0.05),
    }
    melhor_individual = float(ordenada.iloc[0][criterio])
    metricas["supera_melhor_individual"] = bool(metricas[criterio] > melhor_individual)
    registrar(f"   comitê ({' + '.join(nomes)}): ROC-AUC {metricas['roc_auc']:.4f} | "
              f"PR-AUC {metricas['pr_auc']:.4f} | EF 1% {metricas['ef_1pct']:.2f}×")

    # A média das probabilidades costuma ajudar, mas NÃO é garantida: quando um
    # membro é bem pior que o primeiro colocado, ele puxa a média para baixo.
    # Medido aqui, na mesma régua (fora-da-dobra), e registrado no pacote — é o
    # que permite ao preditor escolher pelo número em vez de pela suposição.
    if not metricas["supera_melhor_individual"]:
        registrar(f"   o comitê NÃO superou {ordenada.iloc[0]['modelo']} em {criterio} "
                  f"({metricas[criterio]:.4f} contra {melhor_individual:.4f}); "
                  "o preditor vai usar o modelo individual.")

    from sklearn.base import clone
    from sklearn.ensemble import VotingClassifier
    comite = VotingClassifier(
        estimators=[(f"m{k_}", clone(modelos[n])) for k_, n in enumerate(nomes)],
        voting="soft", n_jobs=1)     # n_jobs=1: ver nota em figura_importancia
    comite.fit(X, y)
    return comite, nomes, metricas


def figura_curvas(y: np.ndarray, guardado: Dict[str, Dict[str, Any]],
                  tabela: pd.DataFrame, pasta: Path, registrar=print) -> None:
    """Curvas ROC e precisão-revocação, com as probabilidades fora-da-dobra."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    # Até 8 famílias, na ordem fixa da paleta — nunca cores cicladas.
    paleta = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
              "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
    ordem = tabela["modelo"].tolist()[:8]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.9))
    for cor, nome in zip(paleta, ordem):
        p = guardado[nome]["p_oof"]
        fpr, tpr, _ = roc_curve(y, p)
        linha = tabela[tabela["modelo"] == nome].iloc[0]
        ax1.plot(fpr, tpr, color=cor, label=f"{nome} ({linha.roc_auc:.3f})")
        prec, rev, _ = precision_recall_curve(y, p)
        ax2.plot(rev, prec, color=cor, label=f"{nome} ({linha.pr_auc:.3f})")

    ax1.plot([0, 1], [0, 1], color=COR_NEUTRA, lw=1.1, ls=(0, (4, 3)))
    ax1.set_xlabel("Taxa de falsos positivos")
    ax1.set_ylabel("Taxa de verdadeiros positivos")
    ax1.set_title("Curva ROC (área entre parênteses)", loc="left", pad=10)
    ax1.legend(loc="lower right")

    base = y.mean()
    ax2.axhline(base, color=COR_NEUTRA, lw=1.1, ls=(0, (4, 3)))
    ax2.text(0.98, base + 0.012, f"acaso = {base:.3f}", ha="right", fontsize=7.6,
             color=TINTA_SUAVE)
    ax2.set_xlabel("Revocação")
    ax2.set_ylabel("Precisão")
    ax2.set_title("Curva precisão–revocação (área entre parênteses)", loc="left", pad=10)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    _rodape(fig, "Probabilidades fora-da-dobra da validação cruzada estratificada — nunca do "
                 "conjunto de treino. Com 9% de ativas, a curva precisão–revocação é a que "
                 "reflete o uso real: ordenar a biblioteca e examinar o topo.")
    salvar(fig, pasta, "fig07_curvas_roc_pr", registrar)


def figura_metricas(tabela: pd.DataFrame, pasta: Path, registrar=print) -> None:
    """Comparação direta das famílias, métrica a métrica."""
    import matplotlib.pyplot as plt

    metricas = [("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"),
                ("mcc", "MCC"), ("acuracia_equilibrada", "Acurácia equilibrada"),
                ("ef_1pct", "Enriquecimento a 1%")]
    d = tabela.iloc[::-1]
    y = np.arange(len(d))
    fig, axes = plt.subplots(1, len(metricas), figsize=(3.0 * len(metricas), 0.42 * len(d) + 2.4),
                             sharey=True)
    for ax, (col, rot) in zip(np.atleast_1d(axes), metricas):
        # O melhor de cada métrica em laranja; os demais em azul. Cor segue a
        # entidade "melhor desta métrica", não a ordem da linha.
        melhor = d[col].max()
        cores = [COR_ATIVA if abs(v - melhor) < 1e-12 else COR_INATIVA for v in d[col]]
        ax.barh(y, d[col], color=cores, height=0.6)
        ax.set_title(rot, fontsize=9.6, loc="left")
        ax.grid(axis="y", visible=False)
        folga = d[col].max() * 0.015
        for k, v in enumerate(d[col]):
            ax.text(v + folga, k, f"{v:.3f}" if col != "ef_1pct" else f"{v:.1f}×",
                    va="center", fontsize=7.6, color=TINTA_SUAVE)
        ax.set_xlim(0, d[col].max() * 1.26)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(d["modelo"])
    fig.suptitle("Desempenho das famílias de modelos", x=0.009, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    _rodape(fig, "Laranja marca o melhor de cada métrica. Enriquecimento a 1%: quantas vezes "
                 "mais ativas no 1% melhor pontuado do que o esperado por acaso "
                 "(Truchon & Bayly, 2007).")
    salvar(fig, pasta, "fig08_metricas_modelos", registrar)


def figura_importancia(modelo, X: np.ndarray, y: np.ndarray, nomes: Sequence[str],
                       pasta: Path, nome_modelo: str, n: int = 24,
                       semente: int = 42, n_jobs: int = -1, repeticoes: int = 3,
                       teto_amostra: int = 15000, registrar=print) -> pd.DataFrame:
    """
    Quais parâmetros o modelo realmente usa — por permutação.

    Importância por permutação mede a queda de desempenho ao embaralhar uma
    coluna, e por isso vale para qualquer modelo e é comparável entre eles. A
    importância interna das árvores ("gain") favorece variáveis contínuas com
    muitos cortes possíveis e não é comparável entre famílias.
    """
    import matplotlib.pyplot as plt
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split

    # Amostra: a permutação re-prediz o conjunto inteiro uma vez por coluna por
    # repetição. Em 195 mil × 50 colunas isso são horas; 25 mil dão o mesmo
    # ordenamento em minutos. Com menos de 30 mil moléculas não vale separar:
    # pedir test_size=n−1 deixava train_size=1 e o train_test_split recusava,
    # derrubando a rodada no fim, depois de todo o treino.
    if len(y) <= teto_amostra * 1.2:
        Xa, ya = X, y
    else:
        _, Xa, _, ya = train_test_split(X, y, test_size=teto_amostra,
                                        stratify=y, random_state=semente)
    registrar(f"   importância por permutação: {len(nomes)} parâmetros × "
              f"{repeticoes} repetições sobre {len(ya):,} moléculas "
              f"(ajuste com --repeticoes-permutacao e --amostra-permutacao)")
    # n_jobs=1 de propósito, e isto NÃO é desperdício de núcleo: o
    # permutation_importance paralelo manda uma CÓPIA do modelo para cada
    # processo, e uma floresta de 600 árvores treinada em dezenas de milhares
    # de moléculas ocupa centenas de MB — em máquina apertada o sistema mata o
    # processo no meio, depois de todo o treino já pago (foi o que aconteceu
    # aqui, em 8 GB). O próprio estimador já é paralelo: o RandomForest e o
    # ExtraTrees predizem com todos os núcleos internamente, então o trabalho
    # continua distribuído, sem replicar o modelo.
    r = permutation_importance(modelo, Xa, ya, scoring="average_precision",
                               n_repeats=repeticoes, random_state=semente, n_jobs=1)
    imp = pd.DataFrame({"parametro": list(nomes), "importancia": r.importances_mean,
                        "desvio": r.importances_std}).sort_values(
        "importancia", ascending=False).reset_index(drop=True)

    d = imp.head(n).iloc[::-1]
    yy = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7.8, 0.33 * len(d) + 2.0))
    ax.barh(yy, d["importancia"], xerr=d["desvio"], color=COR_ATIVA, height=0.62,
            error_kw=dict(ecolor=TINTA_SUAVE, elinewidth=0.9, capsize=2.2))
    ax.set_yticks(yy)
    ax.set_yticklabels([rotulo(p) for p in d["parametro"]])
    ax.set_xlabel("Queda de PR-AUC ao embaralhar o parâmetro")
    ax.set_title(f"Parâmetros que mais contribuem para a predição — {nome_modelo}",
                 loc="left", pad=12)
    ax.grid(axis="y", visible=False)
    _rodape(fig, f"Importância por permutação ({repeticoes} repetições, amostra estratificada "
                 f"de {len(ya):,} moléculas). Parâmetros correlacionados dividem importância "
                 "entre si: leia esta figura junto da matriz de correlação.")
    salvar(fig, pasta, "fig09_importancia_permutacao", registrar)
    return imp


def figura_shap(modelo, X: np.ndarray, nomes: Sequence[str], pasta: Path,
                semente: int = 42, n_amostra: int = 1500, nome_modelo: str = "",
                registrar=print) -> bool:
    """
    A direção da contribuição: não só QUAIS parâmetros pesam, mas se valor alto
    empurra para ativa ou para inativa. É o que a importância por permutação
    não diz.

    Só roda com `shap` instalado e modelo de árvores. Sem isso, a figura é
    pulada e o relatório registra que faltou — não se inventa um substituto.
    """
    try:
        import shap
    except ImportError:
        registrar("   shap não instalado — figura de direção da contribuição pulada "
                  "(pip install shap)")
        return False

    import matplotlib.pyplot as plt
    # Amostra pequena de propósito: o TreeSHAP exato custa O(árvores × folhas ×
    # profundidade²) por molécula. Num ensemble de 600 árvores profundas isso
    # são horas para alguns milhares de moléculas — o diagrama de enxame não
    # muda de leitura com mais pontos, então 1 500 bastam.
    rng = np.random.default_rng(semente)
    amostra = X[rng.choice(len(X), min(n_amostra, len(X)), replace=False)]
    try:
        explicador = shap.TreeExplainer(modelo)
        valores = explicador.shap_values(np.nan_to_num(amostra))
        if isinstance(valores, list):          # algumas versões devolvem uma lista por classe
            valores = valores[1]
        if valores.ndim == 3:                  # (n, p, classes)
            valores = valores[:, :, 1]
    except Exception as exc:  # noqa: BLE001
        registrar(f"   SHAP não pôde explicar este modelo ({type(exc).__name__}) — figura pulada")
        return False

    fig = plt.figure(figsize=(8.0, 7.2))
    shap.summary_plot(valores, np.nan_to_num(amostra),
                      feature_names=[rotulo(n) for n in nomes],
                      max_display=22, show=False, plot_size=None,
                      cmap=plt.get_cmap("coolwarm"))
    fig = plt.gcf()
    # O shap escreve os próprios rótulos em inglês ("SHAP value…", "Feature
    # value", High/Low) e não oferece como trocar: numa figura cujo resto está
    # em português, isso é remendo visível. Reescritos aqui, com guarda — se
    # uma versão futura mudar a estrutura dos eixos, a figura sai com os
    # rótulos originais em vez de quebrar.
    try:
        eixos = fig.get_axes()
        eixos[0].set_xlabel("Valor SHAP (efeito na predição)")
        if len(eixos) > 1:                      # o segundo eixo é a barra de cor
            barra = eixos[-1]
            barra.set_ylabel("Valor do parâmetro")
            rotulos = [t.get_text() for t in barra.get_yticklabels()]
            barra.set_yticklabels(["Alto" if t == "High" else
                                   "Baixo" if t == "Low" else t for t in rotulos])
    except Exception:  # noqa: BLE001
        pass
    fig.suptitle("Direção da contribuição de cada parâmetro (SHAP)"
                 + (f" — {nome_modelo}" if nome_modelo else ""),
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    _rodape(fig, "Cada ponto é uma molécula. À direita do zero, o parâmetro empurra a predição "
                 "para ATIVA; à esquerda, para inativa. A cor é o valor do próprio parâmetro "
                 "(vermelho alto, azul baixo). Lundberg & Lee, 2017.")
    salvar(fig, pasta, "fig10_shap_direcao", registrar)
    return True


def figura_calibracao(y: np.ndarray, p: np.ndarray, nome_modelo: str,
                      pasta: Path, registrar=print) -> None:
    """
    A probabilidade que o modelo informa corresponde à frequência observada?

    Importa para o uso prático: se o modelo diz 0,8 e na prática 0,8 das
    moléculas naquela faixa são ativas, dá para usar o número como prioridade.
    Se não, o número só serve para ordenar.
    """
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.5))
    frac, media = calibration_curve(y, p, n_bins=15, strategy="quantile")
    ax1.plot([0, 1], [0, 1], color=COR_NEUTRA, lw=1.1, ls=(0, (4, 3)),
             label="Calibração perfeita")
    ax1.plot(media, frac, color=COR_ATIVA, marker="o", label=nome_modelo)
    ax1.set_xlabel("Probabilidade predita (média do decil)")
    ax1.set_ylabel("Fração observada de ativas")
    ax1.set_title("Calibração", loc="left", pad=10)
    ax1.legend(loc="upper left")

    faixas = np.linspace(0, 1, 41)
    ax2.hist(p[y == 0], bins=faixas, color=COR_INATIVA, alpha=0.82, label="Inativas")
    ax2.hist(p[y == 1], bins=faixas, color=COR_ATIVA, alpha=0.82, label="Ativas")
    ax2.set_yscale("log")
    ax2.set_xlabel("Probabilidade predita de ser ativa")
    ax2.set_ylabel("Moléculas (escala log)")
    ax2.set_title("Separação dos escores", loc="left", pad=10)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    _rodape(fig, "Escores fora-da-dobra. Eixo vertical em log à direita: sem isso as 178 mil "
                 "inativas achatam a distribuição das ativas até sumir.")
    salvar(fig, pasta, "fig11_calibracao", registrar)


# ---------------------------------------------------------------------------
# 7. Descritores estruturais (para predizer um SMILES sem rodar ADMET-AI)
# ---------------------------------------------------------------------------
DESCRITORES_RDKIT = [
    "MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
    "NumRotatableBonds", "RingCount", "NumAromaticRings", "FractionCSP3",
    "HeavyAtomCount", "NHOHCount", "NOCount", "NumHeteroatoms",
    "NumSaturatedRings", "NumAliphaticRings", "BalabanJ", "BertzCT",
    "Chi0v", "Chi1v", "Chi2v", "HallKierAlpha", "Kappa1", "Kappa2", "Kappa3",
    "LabuteASA", "MaxPartialCharge", "MinPartialCharge", "MolMR", "qed",
]


def _descritores_de_um_bloco(smiles_bloco: Sequence[str]) -> List[List[float]]:
    """
    Calcula os descritores de um BLOCO de moléculas, num processo trabalhador.

    É função de módulo, e não uma função aninhada, porque o joblib precisa
    serializar o alvo para mandá-lo aos processos — uma função definida dentro
    de outra não é serializável e a paralelização morria com
    ``PicklingError: Could not pickle the task``. Trabalhar por bloco, e não
    por molécula, também corta o custo de ida e volta entre processos.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")

    calc = [(n, f) for n, f in Descriptors.descList if n in DESCRITORES_RDKIT]
    saida = []
    for smi in smiles_bloco:
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            saida.append([np.nan] * len(calc))
            continue
        linha = []
        for _, f in calc:
            try:
                v = float(f(mol))
                linha.append(v if np.isfinite(v) else np.nan)
            except Exception:  # noqa: BLE001  (um descritor pode falhar numa molécula)
                linha.append(np.nan)
        saida.append(linha)
    return saida


def nomes_descritores() -> List[str]:
    """Nomes, na mesma ordem em que `_descritores_de_um_bloco` os devolve."""
    from rdkit.Chem import Descriptors
    return [n for n, _ in Descriptors.descList if n in DESCRITORES_RDKIT]


def descritores_estruturais(smiles_lista: Sequence[str], n_jobs: int = -1,
                            registrar=print) -> Tuple[np.ndarray, List[str]]:
    """
    Descritores do RDKit para cada SMILES. É o conjunto de atributos que
    funciona em QUALQUER molécula digitada, sem depender de ter rodado o
    ADMET-AI antes — e é o que permite ao modo de predição responder na hora,
    e ao RL pontuar milhares de moléculas por época.
    """
    nomes = nomes_descritores()
    lista = list(smiles_lista)
    if len(lista) <= 64 or n_jobs in (0, 1):
        return np.asarray(_descritores_de_um_bloco(lista), dtype=np.float32), nomes

    from joblib import Parallel, delayed
    nucleos = n_jobs if n_jobs and n_jobs > 0 else n_nucleos()
    tam = max(256, int(np.ceil(len(lista) / (nucleos * 4))))
    blocos = [lista[k:k + tam] for k in range(0, len(lista), tam)]
    registrar(f"Calculando {len(nomes)} descritores estruturais para "
              f"{len(lista):,} moléculas em {len(blocos)} blocos…")
    partes = Parallel(n_jobs=nucleos)(delayed(_descritores_de_um_bloco)(b) for b in blocos)
    return np.asarray([lin for parte in partes for lin in parte], dtype=np.float32), nomes


# ---------------------------------------------------------------------------
# 8. Predição de um SMILES
# ---------------------------------------------------------------------------
def _admet_linha_em_cpu(smiles: str) -> Dict[str, float]:
    """
    Roda o ADMET-AI num processo NOVO, com a GPU escondida desde o início.

    Por que processo novo: ``CUDA_VISIBLE_DEVICES=""`` só vale se for
    definido ANTES de o PyTorch criar o contexto CUDA. Neste processo o
    contexto já nasceu (a sonda de GPU e a primeira tentativa do ADMET-AI o
    criaram, e a falha "no kernel image is available" deixa o contexto
    inutilizável), então esconder a placa aqui dentro não muda nada, e a
    "segunda tentativa na CPU" falhava com o MESMO erro de CUDA. Visto na
    prática numa GPU de arquitetura mais nova que a do PyTorch instalado.
    Um filho limpo não tem esse estado.
    """
    import subprocess
    codigo = (
        "import json, sys\n"
        "from admet_ai import ADMETModel\n"
        "pred = ADMETModel().predict(smiles=[sys.argv[1]])\n"
        "linha = pred.iloc[0] if hasattr(pred, 'iloc') else pred\n"
        "print('@@JSON@@' + json.dumps({k: float(v) for k, v in dict(linha).items()\n"
        "      if isinstance(v, (int, float))}))\n"
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", codigo, smiles],
                       capture_output=True, text=True, env=env, timeout=1800)
    for linha in r.stdout.splitlines():
        if linha.startswith("@@JSON@@"):
            return json.loads(linha[len("@@JSON@@"):])
    cauda = (r.stderr or r.stdout or "sem saída").strip().splitlines()[-1:]
    raise RuntimeError(f"o ADMET-AI não respondeu na CPU: {' '.join(cauda)[:200]}")


def prever_smiles(smiles: str, caminho_modelo: Path, registrar=print) -> Dict[str, Any]:
    """
    Probabilidade de a molécula digitada ser ativa contra *Leishmania*.

    O arquivo guarda DOIS modelos: um sobre o painel ADMET e outro sobre os
    descritores estruturais. O segundo é o que atende um SMILES qualquer sem
    ADMET-AI instalado; quando o ADMET-AI existir, o primeiro também roda e as
    duas leituras são devolvidas.
    """
    import joblib
    pacote = joblib.load(caminho_modelo)
    saida: Dict[str, Any] = {"smiles": smiles}

    def _escolher(chave: str):
        """
        Comitê ou modelo individual: quem tiver sido melhor na validação
        cruzada, pelo critério com que o pacote foi treinado. A escolha é pelo
        número medido, não pela suposição de que juntar algoritmos sempre ajuda
        — quando um membro do comitê é bem pior que o primeiro colocado, ele
        puxa a média para baixo, e isso acontece.
        """
        individual = pacote.get(chave)
        comite = pacote.get(f"{chave}_comite")
        if comite and (comite.get("metricas") or {}).get("supera_melhor_individual"):
            return comite
        return individual or comite

    estrutural = _escolher("estrutural")
    if estrutural:
        X, _ = descritores_estruturais([smiles], n_jobs=1, registrar=lambda *_: None)
        if not np.isfinite(X).any():
            raise SystemExit(f"SMILES inválido: {smiles}")
        p = float(estrutural["modelo"].predict_proba(X)[:, 1][0])
        saida["probabilidade_estrutural"] = p
        saida["modelo_estrutural"] = estrutural["nome"]

    admet = _escolher("admet")
    if admet:
        try:
            # Se a GPU não executa de verdade, esconde-a ANTES de o ADMET-AI
            # construir o modelo: depois que o contexto CUDA nasce já não
            # adianta. Sem isto, a leitura farmacocinética simplesmente
            # falhava com "no kernel image is available for execution on the
            # device" numa máquina cuja GPU é incompatível com a versão do
            # PyTorch instalada — e o programa só relatava o erro.
            if not detectar_gpu()["disponivel"]:
                linha = _admet_linha_em_cpu(smiles)
            else:
                from admet_ai import ADMETModel
                pred = ADMETModel().predict(smiles=[smiles])
                linha = pred.iloc[0] if hasattr(pred, "iloc") else pred
            X = np.array([[float(linha.get(c, np.nan)) for c in admet["colunas"]]])
            saida["probabilidade_admet"] = float(admet["modelo"].predict_proba(X)[:, 1][0])
            saida["modelo_admet"] = admet["nome"]
        except ImportError:
            saida["aviso_admet"] = ("admet-ai não instalado: só o modelo estrutural "
                                    "respondeu. Instale com `pip install admet-ai` para a "
                                    "leitura farmacocinética completa.")
        except Exception as exc:  # noqa: BLE001
            texto = f"{type(exc).__name__}: {exc}".lower()
            if "cuda" in texto or "no kernel image" in texto:
                # Segunda tentativa, na CPU: a sonda cobre o caso comum, mas
                # não cobre falta de memória na placa nem uma operação que ela
                # não exercita. Lento é melhor que indisponível.
                try:
                    linha = _admet_linha_em_cpu(smiles)
                    X = np.array([[float(linha.get(c, np.nan))
                                   for c in admet["colunas"]]])
                    saida["probabilidade_admet"] = float(
                        admet["modelo"].predict_proba(X)[:, 1][0])
                    saida["modelo_admet"] = admet["nome"]
                    saida["aviso_admet"] = (
                        "A GPU desta máquina não executou (a versão do PyTorch "
                        "instalada não tem kernels para a arquitetura dela); a "
                        "predição ADMET foi feita na CPU.")
                except Exception as exc2:  # noqa: BLE001
                    saida["aviso_admet"] = (
                        f"ADMET-AI falhou por erro de CUDA e também na CPU: "
                        f"{type(exc2).__name__}: {exc2}"[:260])
            else:
                saida["aviso_admet"] = f"ADMET-AI falhou: {type(exc).__name__}: {exc}"[:200]

    ps = [v for k, v in saida.items() if k.startswith("probabilidade_")]
    saida["probabilidade_media"] = float(np.mean(ps)) if ps else None
    saida["limiar_referencia"] = pacote.get("limiar_ef1", 0.5)
    saida["nota"] = ("Predição, não medida. O modelo prioriza candidatos a ensaio; "
                     "os rótulos de treino vêm de HTS de ponto único e carregam o viés "
                     "de triagem fenotípica descrito no cabeçalho do programa.")
    return saida


# ---------------------------------------------------------------------------
# 9. Programa
# ---------------------------------------------------------------------------
def ler_argumentos() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="QSAR farmacocinético para atividade contra Leishmania.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--admet", type=Path, help="CSV com as predições ADMET-AI.")
    p.add_argument("--hts", type=Path, help="CSV do HTS com SMILES e coluna 'ativo'.")
    p.add_argument("--saida", type=Path, default=Path("resultados_qsar"),
                   help="Pasta de saída (padrão: resultados_qsar).")
    p.add_argument("--dobras", type=int, default=5, help="Dobras da validação cruzada.")
    p.add_argument("--semente", type=int, default=42)
    p.add_argument("--max-moleculas", type=int, default=0,
                   help="Amostra estratificada deste tamanho, para uma passada rápida. "
                        "0 = usar tudo.")
    p.add_argument("--bootstrap", type=int, default=200,
                   help="Repetições do IC do delta de Cliff.")
    p.add_argument("--sem-estrutural", action="store_true",
                   help="Não calcular descritores do RDKit (mais rápido, mas o modelo "
                        "não responderá a um SMILES novo sem ADMET-AI).")
    p.add_argument("--sem-shap", action="store_true", help="Pular a figura SHAP.")
    p.add_argument("--criterio-selecao", default="pr_auc",
                   choices=["pr_auc", "roc_auc", "mcc", "acuracia_equilibrada", "ef_1pct"],
                   help="Métrica que escolhe o melhor modelo e os membros do comitê. "
                        "Padrão pr_auc: com 9%% de ativas é a que reflete o uso real. "
                        "roc_auc e acuracia_equilibrada disponíveis para quem preferir.")
    p.add_argument("--tamanho-comite", type=int, default=3,
                   help="Quantos algoritmos entram no comitê de voto suave. "
                        "0 ou 1 desliga o comitê. Padrão 3.")
    p.add_argument("--amostra-shap", type=int, default=1500,
                   help="Moléculas no diagrama SHAP. O TreeSHAP exato é caro; 1500 "
                        "já dão o diagrama estável. Padrão 1500.")
    p.add_argument("--repeticoes-permutacao", type=int, default=3,
                   help="Repetições da importância por permutação. Cada repetição "
                        "re-prediz o conjunto uma vez por parâmetro: é a etapa mais cara "
                        "da rodada em máquina com poucos núcleos. Padrão 3.")
    p.add_argument("--amostra-permutacao", type=int, default=15000,
                   help="Teto de moléculas na importância por permutação. Padrão 15000.")
    nucleos.adicionar_argumentos(p)
    p.add_argument("--dispositivo", default="auto", choices=["auto", "cpu", "cuda"],
                   help="auto (padrão): usa a GPU quando ela executa e a CPU quando não; "
                        "cpu: nunca usa a placa; cuda: pede a GPU e avisa se cair para a CPU. "
                        "A GPU é opcional (a obrigatoriedade da 3.42.0 foi revertida).")
    p.add_argument("--lightgbm-gpu", action="store_true",
                   help="Forçar a tentativa de GPU no LightGBM. Sem esta opção, uma "
                        "sonda testa se o seu LightGBM (compilado com OpenCL) usa a GPU "
                        "e a liga sozinha; a versão do pip não é. XGBoost e CatBoost "
                        "usam a GPU sozinhos quando ela existir.")
    p.add_argument("--afinidade", type=Path, default=None,
                   help="Tabela de afinidade de docking (tools/preparar_afinidades.py; alvo "
                        "TyrRS de L. donovani, 5USF). Liga o painel 'ADMET + afinidade' e a "
                        "ablação contra o painel só-ADMET.")
    p.add_argument("--afinidade-oof", type=Path, default=None,
                   help="afinidade_oof.csv.gz do tools/treinar_afinidade.py: afinidade PREVISTA "
                        "fora-da-dobra, usada como característica em moléculas sem docking "
                        "(e para medir o ganho quando o docking não existe).")
    p.add_argument("--prever", type=str, default="",
                   help="SMILES a prever com um modelo já treinado.")
    p.add_argument("--modelo", type=Path, default=None,
                   help="Arquivo .joblib do modelo, para --prever.")
    return p.parse_args()


def registrar(msg: str = "") -> None:
    print(msg, flush=True)


def conferir_ambiente_numerico() -> None:
    """
    Aborta ANTES do treino se o RDKit não importa com o NumPy instalado.

    O RDKit anterior à 2024.09 é compilado contra o NumPy 1.x e quebra com
    "A module that was compiled using NumPy 1.x cannot be run in NumPy
    2.x". O erro só aparecia no painel de descritores estruturais, depois
    de toda a etapa de ADMET, ou seja, depois de minutos de treino jogados
    fora. O requirements.txt fixa numpy<2 por isso (o admet-ai também
    exige), mas um pip instalando outro pacote por cima, em ~/.local, pode
    subir o NumPy sem aviso. Importar o RDKit aqui custa um segundo.
    """
    try:
        from rdkit import Chem  # noqa: F401
        from rdkit.Chem import Descriptors  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        major = int(np.__version__.split(".")[0])
        try:
            import rdkit
            v_rdkit = rdkit.__version__
        except Exception:  # noqa: BLE001
            v_rdkit = "não importa"
        print("\nERRO DE AMBIENTE: o RDKit não funciona com este NumPy.\n"
              f"  numpy {np.__version__} · rdkit {v_rdkit} · {type(exc).__name__}\n",
              file=sys.stderr)
        if major >= 2:
            print("  O NumPy 2 foi instalado por cima do que o projeto exige "
                  "(numpy<2). Corrija com UM dos comandos:\n"
                  f'    {sys.executable} -m pip install --user "numpy>=1.26,<2.0"\n'
                  "  ou, para manter o NumPy 2, atualize o RDKit:\n"
                  f'    {sys.executable} -m pip install --user -U "rdkit>=2024.9"\n'
                  "  (o admet-ai exige numpy<2; a primeira opção é a segura.)\n"
                  "  Nada foi treinado ainda, então nada se perde.",
                  file=sys.stderr)
        sys.exit(2)


def main() -> None:
    args = ler_argumentos()
    conferir_ambiente_numerico()

    # --- modo predição -----------------------------------------------------
    if args.prever:
        caminho = args.modelo or (args.saida / "modelo_qsar.joblib")
        if not Path(caminho).exists():
            raise SystemExit(f"Modelo não encontrado: {caminho}. Treine primeiro.")
        r = prever_smiles(args.prever, Path(caminho), registrar)
        registrar("")
        registrar(f"SMILES: {r['smiles']}")
        for chave, rot in (("probabilidade_estrutural", "Modelo estrutural (RDKit)"),
                           ("probabilidade_admet", "Modelo farmacocinético (ADMET-AI)")):
            if chave in r:
                registrar(f"  {rot:<34s} P(ativa) = {r[chave]:.3f}")
        if r.get("probabilidade_media") is not None:
            registrar(f"  {'Média das leituras':<34s} P(ativa) = {r['probabilidade_media']:.3f}")
        if r.get("aviso_admet"):
            registrar(f"  aviso: {r['aviso_admet']}")
        registrar("")
        registrar(f"  {r['nota']}")
        return

    if not args.admet or not args.hts:
        raise SystemExit("Informe --admet e --hts (ou --prever com --modelo).")

    import joblib
    t_inicio = time.time()
    preparar_estilo()
    pasta = args.saida
    pasta.mkdir(parents=True, exist_ok=True)
    figuras = pasta / "figuras"

    nucleos.aplicar(args.nucleos or nucleos.da_configuracao(),
                    prioridade_baixa=args.prioridade_baixa, registrar=registrar)
    nj = n_nucleos()
    gpu = detectar_gpu()
    if args.dispositivo == "cpu" and gpu["disponivel"]:
        # Pedido explícito: não usar a placa mesmo havendo uma.
        gpu["disponivel"] = False
        gpu["nome"] = "ignorada (--dispositivo cpu)"
    elif args.dispositivo == "cuda" and not gpu["disponivel"]:
        print(f"AVISO: GPU pedida, mas não utilizável ({gpu.get('motivo') or 'não encontrada'}); "
              "seguindo na CPU.", flush=True)
    # --lightgbm-gpu força a tentativa; sem ela, a sonda decide sozinha.
    gpu["lightgbm_gpu"] = bool(gpu["disponivel"] and (args.lightgbm_gpu or lightgbm_executa_na_gpu()))
    registrar("=" * 74)
    registrar(f"QSAR farmacocinético — Leishmania   (versão {VERSAO})")
    registrar("=" * 74)
    registrar(f"Núcleos em uso: {nj}")
    registrar(f"GPU: {gpu['nome']} (via {gpu['fonte']})" if gpu["disponivel"]
              else "GPU: nenhuma compatível encontrada — tudo em CPU"
                   + (f"\n  Motivo: {gpu['motivo']}" if gpu.get("motivo") else ""))
    registrar("")

    # --- dados -------------------------------------------------------------
    df, parametros = carregar_e_juntar(args.admet, args.hts, registrar)
    if args.max_moleculas and args.max_moleculas < len(df):
        from sklearn.model_selection import train_test_split
        _, df = train_test_split(df, test_size=args.max_moleculas,
                                 stratify=df["ativo"], random_state=args.semente)
        df = df.reset_index(drop=True)
        registrar(f"Amostra estratificada de {len(df):,} moléculas "
                  f"(--max-moleculas), ativas {int(df['ativo'].sum()):,}")
    y = df["ativo"].to_numpy(dtype=int)
    # Peso da classe positiva para o random forest do XGBoost (sem class_weight).
    gpu["peso_positiva"] = float((len(y) - y.sum()) / max(1, y.sum()))

    # --- separação ativo/inativo ------------------------------------------
    registrar("")
    registrar("── Separação entre ativas e inativas, parâmetro a parâmetro ──")
    R = analisar_separacao(df, parametros, args.bootstrap, args.semente, registrar)
    R.to_csv(pasta / "separacao_parametros.csv", index=False)
    registrar(f"   planilha: separacao_parametros.csv")

    registrar("")
    registrar("── Figuras da análise ──")
    figura_medias(R, figuras, registrar=registrar)
    figura_tamanho_efeito(R, figuras, registrar=registrar)
    figura_auc_univariada(R, figuras, registrar=registrar)
    figura_distribuicoes(df, R, figuras, registrar=registrar)
    figura_correlacao(df, R, figuras, registrar=registrar)

    # float32: metade da memória de float64 sem perda que importe aqui — as
    # predições ADMET-AI têm três ou quatro casas significativas.
    X_admet = df[parametros].to_numpy(dtype=np.float32)
    figura_espaco_pk(X_admet, y, figuras, args.semente, registrar)

    # --- painel de modelos, sobre os parâmetros farmacocinéticos ----------
    registrar("")
    registrar("── Painel de classificadores (parâmetros farmacocinéticos) ──")
    modelos = construir_modelos(args.semente, gpu, nj, registrar)
    registrar(f"   {len(modelos)} famílias: {', '.join(modelos)}")
    tabela, guardado = avaliar_modelos(X_admet, y, modelos, args.dobras,
                                       args.semente, registrar)
    tabela.to_csv(pasta / "desempenho_modelos_admet.csv", index=False)

    figura_curvas(y, guardado, tabela, figuras, registrar)
    figura_metricas(tabela, figuras, registrar)

    crit = args.criterio_selecao
    melhor_nome = tabela.sort_values(crit, ascending=False).iloc[0]["modelo"]
    registrar(f"   melhor por {crit}: {melhor_nome}")
    melhor = modelos[melhor_nome]
    melhor.fit(X_admet, y)

    comite, nomes_comite, metricas_comite = montar_comite(
        X_admet, y, modelos, tabela, guardado, crit, args.tamanho_comite, registrar)

    # --- painel com a afinidade de docking (ablação pareada) --------------
    ablacao = []
    pacote_afinidade: Dict[str, Any] = {}
    if args.afinidade or args.afinidade_oof:
        registrar("")
        registrar("── Afinidade de docking (TyrRS de L. donovani, 5USF) como característica ──")
        blocos = anexar_afinidade(df, args.afinidade, args.afinidade_oof, registrar)
        base = tabela.sort_values(crit, ascending=False).iloc[0]
        ablacao.append({"conjunto": "ADMET (referência)", "n_caracteristicas": len(parametros),
                        "melhor_modelo": melhor_nome, "roc_auc": base["roc_auc"],
                        "pr_auc": base["pr_auc"], "ef_1pct": base["ef_1pct"],
                        "ganho_pr_auc": 0.0})
        for rot_bloco, nome_bloco in (("docking_medido", "ADMET + docking medido"),
                                      ("docking_previsto", "ADMET + docking previsto (fora-da-dobra)")):
            if rot_bloco not in blocos:
                continue
            cols_x = parametros + blocos[rot_bloco]
            Xa = df[cols_x].to_numpy(dtype=np.float32)
            registrar(f"   {nome_bloco}: {Xa.shape[1]} características")
            ma = construir_modelos(args.semente, gpu, nj, lambda *_: None)
            ta, ga = avaliar_modelos(Xa, y, ma, args.dobras, args.semente, registrar)
            ta.to_csv(pasta / f"desempenho_modelos_{rot_bloco}.csv", index=False)
            top = ta.sort_values(crit, ascending=False).iloc[0]
            ablacao.append({"conjunto": nome_bloco, "n_caracteristicas": len(cols_x),
                            "melhor_modelo": top["modelo"], "roc_auc": top["roc_auc"],
                            "pr_auc": top["pr_auc"], "ef_1pct": top["ef_1pct"],
                            "ganho_pr_auc": float(top["pr_auc"] - base["pr_auc"])})
            mm = ma[top["modelo"]]
            mm.fit(Xa, y)
            pacote_afinidade[rot_bloco] = {"modelo": mm, "nome": top["modelo"], "colunas": cols_x,
                                           "metricas": top.to_dict()}
        pd.DataFrame(ablacao).to_csv(pasta / "ablacao_afinidade.csv", index=False)
        registrar("   Ablação (mesmas dobras; PR-AUC mais alta = melhor):")
        for r in ablacao:
            registrar(f"     {r['conjunto']:<46s} PR-AUC {r['pr_auc']:.4f}  "
                      f"EF1% {r['ef_1pct']:.2f}×  Δ {r['ganho_pr_auc']:+.4f}")
        registrar("   Leitura: se o ganho for pequeno, o docking não acrescenta ao que o ADMET já diz.")
        registrar("   A afinidade do Vina correlaciona com tamanho e lipofilia; ganho NÃO prova que o "
                  "encaixe no sítio explica a atividade fenotípica.")

    imp = figura_importancia(melhor, X_admet, y, parametros, figuras,
                             melhor_nome, semente=args.semente, n_jobs=nj,
                             repeticoes=args.repeticoes_permutacao,
                             teto_amostra=args.amostra_permutacao,
                             registrar=registrar)
    imp.to_csv(pasta / "importancia_parametros.csv", index=False)

    if not args.sem_shap:
        # Qual modelo explicar: entre os que a validação cruzada aprovou,
        # prefere-se um de boosting. Não é preferência estética — o TreeSHAP
        # tem caminho rápido para XGBoost e LightGBM, e no ensemble de
        # 600 árveres do random/extra trees o cálculo exato leva horas para
        # o mesmo diagrama. Se não houver boosting, explica-se o melhor.
        preferidos = [n for n in ("XGBoost", "LightGBM", "Gradient boosting (hist)",
                                  "CatBoost") if n in tabela["modelo"].values]
        nome_shap = preferidos[0] if preferidos else melhor_nome
        if nome_shap != melhor_nome:
            registrar(f"   SHAP calculado sobre {nome_shap} (TreeSHAP rápido); "
                      f"o melhor modelo é {melhor_nome}")
            alvo_shap = modelos[nome_shap]
            alvo_shap.fit(X_admet, y)
        else:
            alvo_shap = melhor
        # O SHAP de árvores precisa do estimador, não do cano inteiro.
        if hasattr(alvo_shap, "named_steps"):
            alvo_shap = alvo_shap.named_steps.get("est", alvo_shap)
        figura_shap(alvo_shap, X_admet, parametros, figuras, args.semente,
                    args.amostra_shap, nome_shap, registrar)

    figura_calibracao(y, guardado[melhor_nome]["p_oof"], melhor_nome, figuras, registrar)

    pacote: Dict[str, Any] = {
        "versao": VERSAO,
        "criterio_selecao": crit,
        "admet": {"modelo": melhor, "nome": melhor_nome, "colunas": parametros,
                  "metricas": tabela.set_index("modelo").loc[melhor_nome].to_dict()},
        "limiar_ef1": float(np.quantile(guardado[melhor_nome]["p_oof"], 0.99)),
        "desempenho_admet": tabela.to_dict("records"),
    }
    if pacote_afinidade:
        pacote["admet_afinidade"] = pacote_afinidade
    if comite is not None:
        pacote["admet_comite"] = {"modelo": comite, "nome": " + ".join(nomes_comite),
                                  "membros": nomes_comite, "colunas": parametros,
                                  "metricas": metricas_comite}

    # --- painel de modelos, sobre descritores estruturais ------------------
    if not args.sem_estrutural:
        registrar("")
        registrar("── Painel de classificadores (descritores estruturais) ──")
        col_smi = "smiles" if "smiles" in df.columns else "smiles_canonico"
        X_est, nomes_est = descritores_estruturais(df[col_smi].tolist(), nj, registrar)
        modelos_e = construir_modelos(args.semente, gpu, nj, lambda *_: None)
        tabela_e, guardado_e = avaliar_modelos(X_est, y, modelos_e, args.dobras,
                                               args.semente, registrar)
        tabela_e.to_csv(pasta / "desempenho_modelos_estrutural.csv", index=False)
        melhor_e_nome = tabela_e.sort_values(crit, ascending=False).iloc[0]["modelo"]
        registrar(f"   melhor por {crit}: {melhor_e_nome}")
        melhor_e = modelos_e[melhor_e_nome]
        melhor_e.fit(X_est, y)
        pacote["estrutural"] = {
            "modelo": melhor_e, "nome": melhor_e_nome, "colunas": nomes_est,
            "metricas": tabela_e.set_index("modelo").loc[melhor_e_nome].to_dict()}
        pacote["desempenho_estrutural"] = tabela_e.to_dict("records")

        comite_e, nomes_comite_e, metricas_comite_e = montar_comite(
            X_est, y, modelos_e, tabela_e, guardado_e, crit, args.tamanho_comite,
            registrar)
        if comite_e is not None:
            pacote["estrutural_comite"] = {
                "modelo": comite_e, "nome": " + ".join(nomes_comite_e),
                "membros": nomes_comite_e, "colunas": nomes_est,
                "metricas": metricas_comite_e}

    joblib.dump(pacote, pasta / "modelo_qsar.joblib", compress=3)
    registrar("")
    registrar(f"Modelo gravado: {pasta / 'modelo_qsar.joblib'}")

    # --- relatório ---------------------------------------------------------
    relatorio = {
        "versao": VERSAO,
        "moleculas": int(len(df)),
        "ativas": int(y.sum()),
        "inativas": int(len(y) - y.sum()),
        "proporcao_ativas": float(y.mean()),
        "parametros": parametros,
        "nucleos": nj,
        "gpu": gpu,
        "dobras": args.dobras,
        "maiores_efeitos": R.head(15)[
            ["parametro", "rotulo", "media_ativas", "media_inativas",
             "cliffs_delta", "ic95_inf", "ic95_sup", "auc_univariada", "p_bh"]
        ].to_dict("records"),
        "desempenho_admet": tabela.to_dict("records"),
        "desempenho_estrutural": pacote.get("desempenho_estrutural"),
        "ablacao_afinidade": ablacao or None,
        "alvo_docking": "tyrosyl-tRNA synthetase (Leishmania donovani), 5USF" if ablacao else None,
        "criterio_selecao": crit,
        "comite_admet": (pacote.get("admet_comite") or {}).get("membros"),
        "metricas_comite_admet": (pacote.get("admet_comite") or {}).get("metricas"),
        "comite_estrutural": (pacote.get("estrutural_comite") or {}).get("membros"),
        "metricas_comite_estrutural": (pacote.get("estrutural_comite") or {}).get("metricas"),
        "importancia_top15": imp.head(15).to_dict("records"),
        "segundos": round(time.time() - t_inicio, 1),
        "ressalva": (
            "Rótulos de HTS de ponto único, sem confirmação dose-resposta e sem "
            "estereoquímica. Em ensaio fenotípico celular as ativas tendem a ser mais "
            "lipofílicas e promíscuas, e parte do sinal aprendido é esse viés de "
            "triagem, não mecanismo antiparasitário. O modelo prioriza candidatos; "
            "não afirma atividade."
        ),
    }
    (pasta / "relatorio.json").write_text(
        json.dumps(relatorio, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")

    registrar("")
    registrar("=" * 74)
    registrar(f"Concluído em {relatorio['segundos'] / 60:.1f} min.")
    registrar(f"Figuras em {figuras}")
    registrar(f"Relatório em {pasta / 'relatorio.json'}")
    registrar("")
    registrar("Para prever um SMILES:")
    registrar(f'  python3 {Path(sys.argv[0]).name} --prever "CC(=O)Oc1ccccc1C(=O)O" '
              f'--modelo {pasta / "modelo_qsar.joblib"}')
    registrar("=" * 74)


if __name__ == "__main__":
    main()
