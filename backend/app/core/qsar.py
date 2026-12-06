"""
backend/app/core/qsar.py
========================

Módulo 3, QSAR: relação entre estrutura, parâmetros farmacocinéticos e
atividade biológica.

O que este módulo faz
---------------------

Recebe um conjunto de moléculas com desfecho conhecido (ativo/inativo),
calcula descritores e responde a pergunta que vem depois do ADMET: **quais
propriedades separam o que funciona do que não funciona?**

O ADMET prediz o perfil de uma molécula. Isso não diz nada sobre o que
importa para *este* alvo. Um logP alto é ruim para absorção e pode ser
exatamente o que o sítio hidrofóbico da tripanotiona redutase exige. Só
comparando ativos e inativos do mesmo ensaio é que essa diferença aparece.

O que ele NÃO faz, e por que está dito
--------------------------------------

Não é QSAR preditivo no sentido regulatório. Não há validação externa com
conjunto de teste temporalmente separado, não há domínio de aplicabilidade
formal, e o modelo que ele treina serve para **ordenar descritores por
importância**, não para prever atividade de molécula nova. Um HTS de
195 mil compostos com 9% de ativos tem ruído de ensaio, frequent hitters e
agregadores; tratá-lo como verdade rotulada limpa produziria um modelo que
prevê artefato de ensaio.

O que ele entrega é análise exploratória honesta: distribuição por classe,
teste estatístico com correção para múltiplas comparações, tamanho de
efeito, AUC univariada e correlação entre descritores.

Escolhas estatísticas, e o motivo de cada uma
---------------------------------------------

**Mann-Whitney U, não teste t.** Massa molecular, logP e TPSA não são
normais nestes conjuntos: são assimétricos e com cauda longa. O teste t
compara médias assumindo normalidade; o Mann-Whitney compara distribuições
por postos e não assume nada disso.

**Delta de Cliff, não d de Cohen.** Com 195 mil moléculas, qualquer
diferença ínfima sai com p < 0,001. O p-valor responde "existe
diferença?", que com esse n é quase sempre sim, e não "a diferença
importa?". O delta de Cliff é a probabilidade de uma molécula ativa
sorteada ter valor maior que uma inativa sorteada, menos o contrário: vai
de -1 a +1, não depende de escala e não infla com o tamanho da amostra.

**Correção de Benjamini-Hochberg.** São dezenas de descritores testados de
uma vez. Sem correção, a 5% de significância, um em cada vinte sai
"significativo" por acaso.

**Spearman, não Pearson**, na matriz de correlação: pelo mesmo motivo do
Mann-Whitney, e porque a relação entre descritores costuma ser monotônica
sem ser linear.

Módulo da arquitetura: Módulo 3 – QSAR
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.core import ambiente

RAIZ_QSAR = ambiente.pasta("QSAR_DIR", "data/qsar")
CACHE_DESCRITORES = RAIZ_QSAR / "cache"

# Teto de moléculas por análise. O cálculo de descritores é de milissegundos
# por molécula, mas 195 mil delas são minutos e algumas centenas de MB de
# memória. A amostragem é estratificada, então um recorte de 8 000 preserva
# a proporção de ativos e é mais do que suficiente para as estatísticas
# aqui: com n=4 000 por classe, o erro padrão de uma média já é desprezível.
AMOSTRA_PADRAO = 8000
AMOSTRA_MAXIMA = 60000

_trava = threading.Lock()


def _n_jobs() -> int:
    """``n_jobs`` das contas paralelas: o limite de núcleos escolhido
    (``--nucleos``, ``GAIA_NUCLEOS`` ou a tela de Configurações), ou -1
    (todos) se ninguém limitou. Ver ``core/nucleos.py``."""
    from app.core import nucleos
    return nucleos.n_jobs()


class QsarFalhou(RuntimeError):
    """A análise não pôde ser feita. A mensagem explica o quê."""


# ---------------------------------------------------------------------
# Descritores
# ---------------------------------------------------------------------
#
# A seleção é deliberada e curta. Não são "todos os descritores que o
# RDKit calcula" (são mais de 200): a maioria é redundante, e uma matriz
# de correlação com 200 linhas não é legível nem informativa. Estes são
# os que aparecem nas regras de drug-likeness e nos modelos de ADMET, ou
# seja, aqueles sobre os quais a literatura farmacocinética de fato fala.

DESCRITORES: List[Dict[str, str]] = [
    {"id": "massa", "rot": "Massa molecular", "un": "g/mol", "g": "Físico-química",
     "papel": "Regra de Lipinski: ≤ 500. Acima disso a absorção oral cai."},
    {"id": "logp", "rot": "logP", "un": "", "g": "Físico-química",
     "papel": "Lipofilia. Lipinski: ≤ 5. Alto demais traz promiscuidade e baixa solubilidade."},
    {"id": "tpsa", "rot": "TPSA", "un": "Å²", "g": "Físico-química",
     "papel": "Área polar. Veber: ≤ 140 Å² para absorção oral; < 90 Å² para o SNC."},
    {"id": "hbd", "rot": "Doadores de H", "un": "", "g": "Ligação de hidrogênio",
     "papel": "Lipinski: ≤ 5."},
    {"id": "hba", "rot": "Aceptores de H", "un": "", "g": "Ligação de hidrogênio",
     "papel": "Lipinski: ≤ 10."},
    {"id": "rotb", "rot": "Ligações rotacionáveis", "un": "", "g": "Flexibilidade",
     "papel": "Veber: ≤ 10. Prevê também o custo do docking."},
    {"id": "aneis", "rot": "Anéis", "un": "", "g": "Estrutura",
     "papel": "Rigidez e complexidade do esqueleto."},
    {"id": "aneis_arom", "rot": "Anéis aromáticos", "un": "", "g": "Estrutura",
     "papel": "Acima de 3 associa-se a pior solubilidade e mais promiscuidade."},
    {"id": "fcsp3", "rot": "Fração Csp³", "un": "", "g": "Estrutura",
     "papel": "Saturação. Valores maiores associam-se a melhor sucesso clínico."},
    {"id": "heteroatomos", "rot": "Heteroátomos", "un": "", "g": "Estrutura",
     "papel": "Átomos que não são C nem H."},
    {"id": "atomos_pesados", "rot": "Átomos pesados", "un": "", "g": "Estrutura",
     "papel": "Tamanho, sem contar hidrogênio."},
    {"id": "refratividade", "rot": "Refratividade molar", "un": "", "g": "Físico-química",
     "papel": "Volume e polarizabilidade. Entra na regra de Ghose (40–130)."},
    {"id": "qed", "rot": "QED", "un": "0–1", "g": "Drug-likeness",
     "papel": "Desejabilidade combinada. Mais alto é melhor."},
    {"id": "carga_formal", "rot": "Carga formal", "un": "", "g": "Físico-química",
     "papel": "Espécie carregada atravessa membrana com mais dificuldade."},
    {"id": "estereocentros", "rot": "Estereocentros", "un": "", "g": "Estrutura",
     "papel": "Complexidade sintética e possibilidade de enantiômeros."},
]
IDS_DESCRITORES = [d["id"] for d in DESCRITORES]


def calcular_descritores(smiles: str) -> Optional[Dict[str, float]]:
    """
    Descritores de uma molécula. ``None`` quando o SMILES não é lido.

    Devolver ``None`` em vez de levantar é deliberado: num conjunto de
    HTS com centenas de milhares de linhas sempre há SMILES quebrado, e
    interromper a análise inteira por causa de um seria o comportamento
    errado. Quem chama conta quantos caíram e reporta.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors
    except ImportError as exc:  # pragma: no cover
        raise QsarFalhou(f"O RDKit não está instalado ({exc}).")

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        return {
            "massa": float(Descriptors.MolWt(mol)),
            "logp": float(Crippen.MolLogP(mol)),
            "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
            "hbd": float(rdMolDescriptors.CalcNumHBD(mol)),
            "hba": float(rdMolDescriptors.CalcNumHBA(mol)),
            "rotb": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            "aneis": float(rdMolDescriptors.CalcNumRings(mol)),
            "aneis_arom": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
            "fcsp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
            "heteroatomos": float(rdMolDescriptors.CalcNumHeteroatoms(mol)),
            "atomos_pesados": float(mol.GetNumHeavyAtoms()),
            "refratividade": float(Crippen.MolMR(mol)),
            "qed": float(QED.qed(mol)),
            "carga_formal": float(Chem.GetFormalCharge(mol)),
            "estereocentros": float(
                len(Chem.FindMolChiralCenters(mol, includeUnassigned=True,
                                              useLegacyImplementation=False))),
        }
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------
# Estatística, sem depender de scipy para o essencial
# ---------------------------------------------------------------------

def _mann_whitney(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """
    U de Mann-Whitney e p bilateral pela aproximação normal.

    Devolve ``(U, p)``. A aproximação normal com correção de empates é
    válida para n > 20 em cada grupo, condição folgadamente satisfeita
    aqui, e evita trazer scipy para o caminho crítico.
    """
    import numpy as np

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return float("nan"), float("nan")

    juntos = np.concatenate([a, b])
    ordem = juntos.argsort()
    postos = np.empty(len(juntos), dtype=float)
    postos[ordem] = np.arange(1, len(juntos) + 1)

    # Empates ganham o posto médio, e a variância é corrigida por eles.
    _, inverso, contagens = np.unique(juntos, return_inverse=True,
                                      return_counts=True)
    soma_postos = np.zeros(len(contagens))
    np.add.at(soma_postos, inverso, postos)
    postos = (soma_postos / contagens)[inverso]

    r1 = postos[:na].sum()
    u1 = r1 - na * (na + 1) / 2
    mu = na * nb / 2

    n = na + nb
    correcao = ((contagens ** 3 - contagens).sum()) / (n * (n - 1))
    sigma2 = (na * nb / 12) * ((n + 1) - correcao)
    if sigma2 <= 0:
        return float(u1), 1.0

    z = (u1 - mu) / math.sqrt(sigma2)
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return float(u1), float(min(1.0, max(0.0, p)))


def _cliff_delta(u1: float, na: int, nb: int) -> float:
    """
    Delta de Cliff a partir do U, que é onde ele é barato de obter.

    δ = 2U/(na·nb) − 1. Interpretação usual (Romano et al., 2006):
    |δ| < 0,147 desprezível; < 0,33 pequeno; < 0,474 médio; acima, grande.
    """
    if na == 0 or nb == 0 or math.isnan(u1):
        return float("nan")
    return float(2 * u1 / (na * nb) - 1)


def _auc(valores: Sequence[float], rotulos: Sequence[int]) -> float:
    """
    AUC da ROC de um descritor usado sozinho como classificador.

    Calculada pela relação com o U de Mann-Whitney (AUC = U/(na·nb)), que
    é exata e não exige varrer limiares. 0,5 é o acaso; abaixo disso o
    descritor separa ao contrário, e o valor é informativo assim mesmo.
    """
    import numpy as np
    v = np.asarray(valores, dtype=float)
    y = np.asarray(rotulos, dtype=int)
    pos, neg = v[y == 1], v[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u1, _ = _mann_whitney(pos, neg)
    return float(u1 / (len(pos) * len(neg)))


def _benjamini_hochberg(ps: Sequence[float]) -> List[float]:
    """
    Correção de Benjamini-Hochberg para múltiplas comparações.

    Com quinze descritores testados ao mesmo tempo, a 5%, a chance de ao
    menos um falso positivo é de 1 − 0,95¹⁵ ≈ 54%. A correção controla a
    taxa de falsas descobertas em vez da taxa por teste.
    """
    import numpy as np
    p = np.asarray(ps, dtype=float)
    n = len(p)
    if n == 0:
        return []
    ordem = np.argsort(p)
    ajustado = np.empty(n, dtype=float)
    anterior = 1.0
    for i in range(n - 1, -1, -1):
        idx = ordem[i]
        valor = p[idx] * n / (i + 1)
        anterior = min(anterior, valor)
        ajustado[idx] = min(1.0, anterior)
    return [float(x) for x in ajustado]


def _quartis(v: Sequence[float]) -> Dict[str, float]:
    import numpy as np
    a = np.asarray(v, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {}
    q = np.percentile(a, [5, 25, 50, 75, 95])
    return {
        "n": int(len(a)),
        "media": float(a.mean()),
        "dp": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "min": float(a.min()),
        "p5": float(q[0]), "q1": float(q[1]), "mediana": float(q[2]),
        "q3": float(q[3]), "p95": float(q[4]),
        "max": float(a.max()),
    }


def _histograma(v: Sequence[float], faixas: int = 24,
                limites: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
    import numpy as np
    a = np.asarray(v, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"bordas": [], "contagens": []}
    lo, hi = limites if limites else (float(a.min()), float(a.max()))
    if hi <= lo:
        hi = lo + 1.0
    contagens, bordas = np.histogram(a, bins=faixas, range=(lo, hi))
    return {
        "bordas": [float(x) for x in bordas],
        "contagens": [int(x) for x in contagens],
        # Densidade, e não contagem bruta: as classes têm tamanhos muito
        # diferentes (9% de ativos), e sobrepor contagens faria a curva
        # dos ativos sumir sob a dos inativos.
        "densidade": [float(x) / len(a) for x in contagens],
    }


# ---------------------------------------------------------------------
# Conjuntos disponíveis
# ---------------------------------------------------------------------

def _arquivo_conjunto(nome: str) -> Optional[Path]:
    for ext in (".csv.gz", ".csv"):
        p = RAIZ_QSAR / f"{nome}{ext}"
        if p.is_file():
            return p
    return None


def conjuntos() -> List[Dict[str, Any]]:
    """
    Conjuntos com desfecho que estão nesta instalação.

    O que vem junto com a plataforma é um só, o HTS de *Leishmania
    major*; o resto entra por importação do usuário.
    """
    achados = []
    embutido = _arquivo_conjunto("leishmania_major_hts")
    if embutido:
        achados.append({
            "id": "leishmania_major_hts",
            "nome": "Leishmania major, promastigota, HTS",
            "fonte": "PubChem BioAssay AID 1063",
            "arquivo": embutido.name,
            "bytes": embutido.stat().st_size,
            "descricao": (
                "Triagem de alto rendimento contra promastigotas de "
                "Leishmania major. Desfecho binário do próprio ensaio: "
                "ativo ou inativo. É o conjunto que dá sentido à pergunta "
                "do módulo, porque ativos e inativos vêm do MESMO ensaio, "
                "na mesma concentração e no mesmo laboratório."
            ),
            "ressalvas": [
                "HTS de ponto único tem falso-positivo por agregação, "
                "interferência óptica e frequent hitters. Um 'ativo' aqui "
                "é um acerto de triagem, não um composto validado.",
                "A proporção é de cerca de 9% de ativos. Toda estatística "
                "deste módulo leva isso em conta, mas qualquer modelo "
                "treinado nestes dados precisa de balanceamento.",
                "Promastigota é a forma do inseto vetor. A forma relevante "
                "para a doença humana é a amastigota intracelular, e "
                "atividade numa não garante atividade na outra.",
            ],
            "embutido": True,
        })
    for a in achados:
        a["receptores"] = receptores_do_conjunto(a["id"])
    for p in sorted(RAIZ_QSAR.glob("*.csv*")):
        if p.name.startswith("leishmania_major_hts") or _e_planilha_de_docking(p):
            continue
        achados.append({
            "id": p.name.split(".")[0],
            "nome": p.stem,
            "fonte": "importado",
            "arquivo": p.name,
            "bytes": p.stat().st_size,
            "descricao": "Conjunto importado nesta instalação.",
            "ressalvas": [],
            "embutido": False,
            "receptores": receptores_do_conjunto(p.name.split(".")[0]),
        })
    return achados


# ---------------------------------------------------------------------
# Docking integrado à planilha principal
# ---------------------------------------------------------------------
#
# Os resultados de docking (um arquivo por receptor, ``afinidade_<REC>.csv.gz``
# ou, para um conjunto importado, ``<conjunto>.afinidade_<REC>.csv.gz``) NÃO
# são conjuntos de análise: são colunas da planilha principal. Cada receptor
# vira uma coluna ``afinidade_<REC>`` (kcal/mol, mais negativa = melhor
# encaixe) e cada linha é a molécula. Molécula sem docking válido fica vazia.

PREFIXO_AFINIDADE = "afinidade_"
CACHE_PLANILHA = RAIZ_QSAR / "cache"


def _e_planilha_de_docking(caminho: Path) -> bool:
    n = caminho.name
    return n.startswith(PREFIXO_AFINIDADE) or ".afinidade_" in n


def _arquivos_afinidade(nome: str) -> Dict[str, Path]:
    """receptor -> arquivo de docking que pertence a este conjunto."""
    import re

    achados: Dict[str, Path] = {}
    if nome == "leishmania_major_hts":
        padrao = f"{PREFIXO_AFINIDADE}*.csv*"
    else:
        padrao = f"{nome}.{PREFIXO_AFINIDADE}*.csv*"
    for p in sorted(RAIZ_QSAR.glob(padrao)):
        m = re.search(r"afinidade_([A-Za-z0-9_-]+?)(?:\.csv(?:\.gz)?)$", p.name)
        if m and "relatorio" not in m.group(1).lower():
            achados[m.group(1).upper()] = p
    return achados


def receptores_do_conjunto(nome: str) -> List[Dict[str, Any]]:
    """Receptores com docking integrado a este conjunto, com a cobertura."""
    import pandas as pd

    saida = []
    for rec, p in _arquivos_afinidade(nome).items():
        try:
            d = pd.read_csv(p, usecols=lambda c: c in (
                "afinidade_kcal_mol", "afinidade_valida", "tem_docking"))
        except Exception:  # noqa: BLE001
            continue
        valido = _afinidade_valida(d)
        saida.append({
            "receptor": rec, "coluna": f"{PREFIXO_AFINIDADE}{rec}",
            "arquivo": p.name, "linhas": int(len(d)),
            "com_docking": int(valido.notna().sum()),
        })
    return saida


def _afinidade_valida(d):
    """Série de afinidades com NaN onde o docking não existe ou é suspeito."""
    import numpy as np

    v = d["afinidade_kcal_mol"].astype(float)
    if "tem_docking" in d.columns:
        v = v.where(d["tem_docking"].astype(float) > 0)
    if "afinidade_valida" in d.columns:
        v = v.where(d["afinidade_valida"].astype(float) > 0)
    return v.replace([np.inf, -np.inf], np.nan)


def _coluna_de_docking(principal, caminho: Path):
    """Afinidade alinhada às linhas de ``principal`` (por posição se os SMILES
    coincidem linha a linha, senão por SMILES)."""
    import pandas as pd

    d = pd.read_csv(caminho)
    col_smi = next((c for c in d.columns if c.lower() in ("smiles", "smile")), None)
    valores = _afinidade_valida(d)
    if col_smi is not None and len(d) == len(principal) \
            and (d[col_smi].values == principal["SMILES"].values).all():
        return pd.Series(valores.values, index=principal.index)
    if col_smi is None:
        raise QsarFalhou(f"{caminho.name} não tem coluna de SMILES.")
    ponte = (pd.DataFrame({"SMILES": d[col_smi].astype(str), "v": valores})
             .dropna(subset=["v"]).drop_duplicates("SMILES").set_index("SMILES")["v"])
    return principal["SMILES"].astype(str).map(ponte)


def integrar_docking(principal, nome: str, receptores: Optional[Sequence[str]] = None):
    """Acrescenta uma coluna ``afinidade_<REC>`` por receptor à planilha."""
    achados = _arquivos_afinidade(nome)
    escolha = [r.upper() for r in receptores] if receptores is not None else list(achados)
    for rec in escolha:
        if rec not in achados:
            raise QsarFalhou(
                f"Não há docking do receptor {rec} integrado a este conjunto. "
                f"Disponíveis: {', '.join(achados) or 'nenhum'}.")
        principal[f"{PREFIXO_AFINIDADE}{rec}"] = _coluna_de_docking(principal, achados[rec])
    return principal


def planilha_integrada(nome: str) -> Path:
    """
    Planilha principal com uma coluna de afinidade por receptor, em disco.

    Regerada só quando a planilha ou algum arquivo de docking mudou.
    """
    import pandas as pd

    origem = _arquivo_conjunto(nome)
    if origem is None:
        raise QsarFalhou(f"Conjunto não encontrado: {nome}")
    fontes = [origem, *_arquivos_afinidade(nome).values()]
    destino = CACHE_PLANILHA / f"{nome}_integrada.csv.gz"
    if destino.is_file() and destino.stat().st_mtime >= max(f.stat().st_mtime for f in fontes):
        return destino
    d = pd.read_csv(origem)
    if "SMILES" not in d.columns:
        col = next((c for c in d.columns if c.lower() in ("smiles", "smile")), None)
        if col is None:
            raise QsarFalhou(f"O arquivo {origem.name} não tem coluna de SMILES.")
        d = d.rename(columns={col: "SMILES"})
    integrar_docking(d, nome)
    CACHE_PLANILHA.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_suffix(".tmp")
    d.round(4).to_csv(tmp, index=False, compression="gzip")
    tmp.replace(destino)
    return destino


def adicionar_docking(nome: str, receptor: str, tabela) -> Dict[str, Any]:
    """
    Grava uma planilha de docking (DataFrame com SMILES e afinidade) como a
    coluna de um receptor da planilha principal do conjunto.
    """
    import re
    import pandas as pd

    rec = re.sub(r"[^A-Za-z0-9_-]+", "", receptor or "").upper()[:24]
    if not rec:
        raise QsarFalhou("Informe o nome do receptor (por exemplo, o código PDB).")
    col_smi = next((c for c in tabela.columns if str(c).lower() in
                    ("smiles", "smile", "smiles_canonico")), None)
    col_aff = next((c for c in tabela.columns if str(c).lower() in
                    ("afinidade_kcal_mol", "afinidade", "affinity", "score",
                     "best_affinity", "melhor_afinidade")), None)
    if col_smi is None or col_aff is None:
        raise QsarFalhou(
            "A planilha precisa de uma coluna de SMILES e uma de afinidade "
            "(afinidade_kcal_mol, afinidade, affinity ou score).")
    base = _arquivo_conjunto(nome)
    if base is None:
        raise QsarFalhou(f"Conjunto não encontrado: {nome}")
    principal = pd.read_csv(base)
    if "SMILES" not in principal.columns:
        raise QsarFalhou("A planilha principal não tem coluna SMILES.")
    out = pd.DataFrame({"SMILES": tabela[col_smi].astype(str),
                        "afinidade_kcal_mol": pd.to_numeric(tabela[col_aff], errors="coerce")})
    out = out.dropna(subset=["afinidade_kcal_mol"])
    if out.empty:
        raise QsarFalhou("Nenhuma linha da planilha tem afinidade numérica.")
    out["afinidade_valida"] = 1.0
    out["tem_docking"] = 1
    casadas = int(out["SMILES"].isin(set(principal["SMILES"].astype(str))).sum())
    if casadas == 0:
        raise QsarFalhou(
            "Nenhum SMILES da planilha coincide com a planilha principal. "
            "Use os mesmos SMILES do conjunto (a comparação é pelo texto).")
    RAIZ_QSAR.mkdir(parents=True, exist_ok=True)
    prefixo = "" if nome == "leishmania_major_hts" else f"{nome}."
    destino = RAIZ_QSAR / f"{prefixo}{PREFIXO_AFINIDADE}{rec}.csv.gz"
    out.to_csv(destino, index=False, compression="gzip")
    return {"receptor": rec, "arquivo": destino.name, "linhas": int(len(out)),
            "casadas_com_a_planilha": casadas,
            "sem_correspondencia": int(len(out) - casadas)}


# ---------------------------------------------------------------------
# Farmacocinética (ADMET-AI) como grupo de características
# ---------------------------------------------------------------------

# Propriedades farmacocinéticas e de segurança do ADMET-AI usadas quando
# existem na saída do modelo instalado. As que não existirem são ignoradas e
# a resposta diz quais entraram.
PROPRIEDADES_PK: List[Tuple[str, str, str]] = [
    ("Caco2_Wang", "Permeabilidade Caco-2", "log cm/s"),
    ("HIA_Hou", "Absorção intestinal humana (prob.)", "0–1"),
    ("Bioavailability_Ma", "Biodisponibilidade oral (prob.)", "0–1"),
    ("PAMPA_NCATS", "Permeabilidade PAMPA (prob.)", "0–1"),
    ("Solubility_AqSolDB", "Solubilidade aquosa", "log mol/L"),
    ("Lipophilicity_AstraZeneca", "Lipofilia (logD)", ""),
    ("BBB_Martins", "Barreira hematoencefálica (prob.)", "0–1"),
    ("PPBR_AZ", "Ligação a proteínas plasmáticas", "%"),
    ("VDss_Lombardo", "Volume de distribuição", "L/kg"),
    ("Half_Life_Obach", "Meia-vida", "h"),
    ("Clearance_Hepatocyte_AZ", "Depuração em hepatócitos", ""),
    ("Clearance_Microsome_AZ", "Depuração em microssomos", ""),
    ("CYP3A4_Veith", "Inibição de CYP3A4 (prob.)", "0–1"),
    ("CYP2D6_Veith", "Inibição de CYP2D6 (prob.)", "0–1"),
    ("hERG", "Bloqueio de hERG (prob.)", "0–1"),
    ("AMES", "Mutagenicidade Ames (prob.)", "0–1"),
    ("DILI", "Lesão hepática (prob.)", "0–1"),
]
PK_MAXIMO = 20000


def _predicoes_pk(smiles: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """ADMET-AI em lote, com cache em disco por SMILES (a predição é a parte
    cara; repetir a análise com a mesma semente não a refaz)."""
    import gzip
    import json

    cache_arq = CACHE_PLANILHA / "farmacocinetica.json.gz"
    cache: Dict[str, Dict[str, float]] = {}
    if cache_arq.is_file():
        try:
            with gzip.open(cache_arq, "rt", encoding="utf-8") as f:
                cache = json.load(f)
        except Exception:  # noqa: BLE001
            cache = {}
    faltam = [x for x in dict.fromkeys(smiles) if x not in cache]
    if faltam:
        from app.core import modelo_admet
        try:
            for i in range(0, len(faltam), 500):
                lote = faltam[i:i + 500]
                for smi, linha in zip(lote, modelo_admet.prever_lote(lote)):
                    cache[smi] = {k: float(v) for k, v in linha.items()
                                  if isinstance(v, (int, float))}
        except modelo_admet.AdmetIndisponivel as exc:
            raise QsarFalhou(
                "A farmacocinética precisa do ADMET-AI, que não está disponível "
                f"neste servidor: {exc}") from exc
        CACHE_PLANILHA.mkdir(parents=True, exist_ok=True)
        with gzip.open(cache_arq, "wt", encoding="utf-8") as f:
            json.dump(cache, f)
    return {x: cache.get(x, {}) for x in smiles}



def carregar_conjunto(nome: str, amostra: int = AMOSTRA_PADRAO,
                      semente: int = 42) -> Tuple[List[str], List[int], Dict]:
    """Lê o conjunto e devolve ``(smiles, rotulos, meta)`` (sem docking)."""
    d, meta = carregar_tabela(nome, amostra, semente)
    return d["SMILES"].tolist(), d["_y"].tolist(), meta


def carregar_tabela(nome: str, amostra: int = AMOSTRA_PADRAO,
                    semente: int = 42,
                    receptores: Optional[Sequence[str]] = None):
    """
    Lê o conjunto e devolve ``(tabela, meta)``; a tabela tem ``SMILES``,
    ``_y`` (0/1) e, se pedido, uma coluna ``afinidade_<REC>`` por receptor.

    A amostragem é **estratificada**: preserva a proporção de ativos do
    conjunto inteiro. Uma amostra simples de 8 000 num conjunto com 9% de
    ativos traria cerca de 720 ativos por acaso, e a variação entre
    execuções mudaria as estatísticas; estratificar fixa isso.
    """
    import pandas as pd

    caminho = _arquivo_conjunto(nome)
    if caminho is None:
        raise QsarFalhou(f"Conjunto não encontrado: {nome}")

    d = pd.read_csv(caminho)
    col_smiles = next((c for c in d.columns if c.lower() in ("smiles", "smile")), None)
    col_ativo = next((c for c in d.columns
                      if c.lower() in ("ativo", "active", "activity outcome",
                                       "outcome", "label")), None)
    if col_smiles is None or col_ativo is None:
        raise QsarFalhou(
            f"O arquivo {caminho.name} precisa de uma coluna de SMILES e uma "
            "de desfecho (ativo/active/label)."
        )

    d = d.dropna(subset=[col_smiles])
    if col_smiles != "SMILES":
        d = d.rename(columns={col_smiles: "SMILES"})
    if receptores:
        integrar_docking(d, nome, receptores)   # antes de amostrar: alinha por linha
    bruto = d[col_ativo]
    if bruto.dtype == object:
        rotulos = (bruto.astype(str).str.strip().str.lower()
                   .isin(("active", "ativo", "1", "true", "sim")).astype(int))
    else:
        rotulos = (bruto.astype(float) > 0).astype(int)
    d = d.assign(_y=rotulos)

    total = len(d)
    n_ativos = int(d["_y"].sum())

    if amostra and total > amostra:
        fracao = amostra / total
        partes = []
        for classe, grupo in d.groupby("_y"):
            n = max(1, int(round(len(grupo) * fracao)))
            partes.append(grupo.sample(n=min(n, len(grupo)),
                                       random_state=semente))
        d = pd.concat(partes).sample(frac=1.0, random_state=semente)
        amostrado = True
    else:
        amostrado = False

    meta = {
        "conjunto": nome,
        "total_no_arquivo": total,
        "ativos_no_arquivo": n_ativos,
        "proporcao_ativos": round(n_ativos / total, 4) if total else 0.0,
        "amostrado": amostrado,
        "n_analisado": len(d),
        "semente": semente,
    }
    return d, meta


# ---------------------------------------------------------------------
# Análise
# ---------------------------------------------------------------------

def analisar(nome_conjunto: str,
             amostra: int = AMOSTRA_PADRAO,
             semente: int = 42,
             treinar_modelo: bool = True,
             receptores: Optional[Sequence[str]] = None,
             farmacocinetica: bool = False) -> Dict[str, Any]:
    """
    Análise completa: descritores, testes, correlação e importância.

    Devolve tudo o que a tela desenha. Os gráficos são montados no
    navegador a partir destes números, e não como imagem aqui: assim a
    figura é vetorial, acompanha o tema da interface e o dado que a
    originou pode ser conferido na resposta.
    """
    import numpy as np

    inicio = time.time()
    receptores = [r.upper() for r in (receptores or [])]
    if farmacocinetica and amostra > PK_MAXIMO:
        raise QsarFalhou(
            f"Com farmacocinética a amostra vai até {PK_MAXIMO} moléculas "
            "(o ADMET-AI é o trecho caro). Reduza a amostra.")
    tabela, meta = carregar_tabela(nome_conjunto, amostra, semente, receptores)
    smiles, rotulos = tabela["SMILES"].tolist(), tabela["_y"].tolist()

    # ---- descritores -------------------------------------------------
    linhas, ys, falhas, mantidas = [], [], 0, []
    for pos, (smi, y) in enumerate(zip(smiles, rotulos)):
        d = calcular_descritores(smi)
        if d is None:
            falhas += 1
            continue
        linhas.append([d[k] for k in IDS_DESCRITORES])
        ys.append(int(y))
        mantidas.append(pos)

    if len(linhas) < 50:
        raise QsarFalhou(
            f"Só {len(linhas)} moléculas puderam ser lidas neste conjunto. "
            "Estatística com tão poucas não diz nada."
        )

    X_desc = np.asarray(linhas, dtype=float)
    y = np.asarray(ys, dtype=int)

    # ---- grupos extras: docking e farmacocinética ---------------------
    # Entram na MESMA matriz que os descritores: a pergunta é o que separa
    # ativos de inativos olhando tudo ao mesmo tempo. Molécula sem o valor
    # fica NaN naquela coluna; os testes univariados usam os valores que
    # existem e o modelo conjunto usa só as linhas completas.
    metas = list(DESCRITORES)
    extras, extras_ids, sem_dados = [], [], []
    for rec in receptores:
        col = f"{PREFIXO_AFINIDADE}{rec}"
        extras.append(tabela[col].iloc[mantidas].astype(float).to_numpy())
        extras_ids.append(col)
        metas.append({
            "id": col, "rot": f"Afinidade de docking, {rec}", "un": "kcal/mol",
            "g": "Docking (AutoDock Vina)",
            "papel": ("Mais negativa = encaixe melhor segundo o Vina. É a "
                      "estimativa de uma função de escore, não afinidade medida; "
                      "acompanha o tamanho da molécula.")})
    pk_usadas = []
    if farmacocinetica:
        pred = _predicoes_pk([smiles[i] for i in mantidas])
        for chave, rot, un in PROPRIEDADES_PK:
            v = np.array([pred[smiles[i]].get(chave, np.nan) for i in mantidas],
                         dtype=float)
            if np.isfinite(v).sum() < 50:
                continue
            extras.append(v)
            extras_ids.append(f"pk_{chave}")
            pk_usadas.append(chave)
            metas.append({"id": f"pk_{chave}", "rot": rot, "un": un,
                          "g": "Farmacocinética e segurança (ADMET-AI)",
                          "papel": f"Predição do ADMET-AI ({chave}); é um modelo "
                                   "estatístico, não ensaio."})
        if not pk_usadas:
            raise QsarFalhou(
                "O ADMET-AI respondeu, mas nenhuma das propriedades "
                "farmacocinéticas esperadas veio na saída.")
    X = np.column_stack([X_desc, *extras]) if extras else X_desc
    n_ativos = int(y.sum())
    n_inativos = int(len(y) - n_ativos)

    if n_ativos < 20 or n_inativos < 20:
        raise QsarFalhou(
            f"O conjunto tem {n_ativos} ativos e {n_inativos} inativos. "
            "São necessários pelo menos 20 de cada para comparar as "
            "distribuições."
        )

    # ---- teste por descritor ----------------------------------------
    brutos, resultados = [], []
    for i, meta_d in enumerate(metas):
        col = X[:, i]
        a, b = col[(y == 1) & np.isfinite(col)], col[(y == 0) & np.isfinite(col)]
        if len(a) < 20 or len(b) < 20:
            sem_dados.append({"id": meta_d["id"], "rot": meta_d["rot"],
                              "ativos_com_valor": int(len(a)),
                              "inativos_com_valor": int(len(b))})
            continue
        u1, p = _mann_whitney(a, b)
        delta = _cliff_delta(u1, len(a), len(b))
        auc = float(u1 / (len(a) * len(b))) if len(a) and len(b) else float("nan")
        brutos.append(p)
        resultados.append({
            **meta_d,
            "ativos": _quartis(a),
            "inativos": _quartis(b),
            "p": p,
            "delta_cliff": delta,
            "magnitude": _magnitude(delta),
            "auc": auc,
            "direcao": ("maior nos ativos" if delta > 0
                        else "menor nos ativos" if delta < 0 else "sem direção"),
            "n_ativos_com_valor": int(len(a)),
            "n_inativos_com_valor": int(len(b)),
            "hist_ativos": _histograma(a, limites=(float(np.nanmin(col)),
                                                   float(np.nanpercentile(col, 99)))),
            "hist_inativos": _histograma(b, limites=(float(np.nanmin(col)),
                                                     float(np.nanpercentile(col, 99)))),
        })

    for r, q in zip(resultados, _benjamini_hochberg(brutos)):
        r["q"] = q
        # O critério de "relevante" exige as duas coisas: significância
        # depois da correção E efeito que não seja desprezível. Só p, com
        # este n, marcaria quase tudo.
        r["relevante"] = bool(q < 0.05 and abs(r["delta_cliff"]) >= 0.147)

    resultados.sort(key=lambda r: abs(r["delta_cliff"]), reverse=True)

    # ---- correlação entre descritores (Spearman) ---------------------
    if extras:
        import pandas as pd
        corr = pd.DataFrame(X).corr(method="spearman").to_numpy()   # pares completos
    else:
        postos = np.apply_along_axis(
            lambda c: np.argsort(np.argsort(c)).astype(float), 0, X)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(postos, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)

    # ---- regras de drug-likeness por classe (só descritores) ----------
    regras = _regras_por_classe(X_desc, y)

    # ---- modelo, só para ordenar importância -------------------------
    modelo, conjunta = None, None
    if treinar_modelo:
        completas = np.isfinite(X).all(axis=1)
        Xm, ym = X[completas], y[completas]
        if (ym.sum() >= 20 and (len(ym) - ym.sum()) >= 20 and len(ym) >= 200):
            modelo = _modelo(Xm, ym, semente, metas)
            if modelo is not None:
                modelo["n_linhas_completas"] = int(len(ym))
                modelo["n_linhas_total"] = int(len(y))
            if extras:
                conjunta = _comparar_grupos(
                    Xm, ym, semente, X_desc.shape[1], metas, receptores,
                    bool(pk_usadas))
        elif extras:
            conjunta = {"erro": (
                f"Só {int(len(ym))} moléculas têm TODOS os valores (descritores, "
                "docking e farmacocinética); é pouco para o modelo conjunto.")}

    return {
        "meta": {
            **meta,
            "n_com_descritores": len(y),
            "n_ativos": n_ativos,
            "n_inativos": n_inativos,
            "smiles_ilegiveis": falhas,
            "segundos": round(time.time() - inicio, 1),
            "receptores_docking": receptores,
            "farmacocinetica": bool(pk_usadas),
            "propriedades_pk": pk_usadas,
            "colunas_sem_dados": sem_dados,
        },
        "descritores": resultados,
        "correlacao": {
            "ids": [d["id"] for d in metas],
            "rotulos": [d["rot"] for d in metas],
            "matriz": [[round(float(v), 3) for v in linha] for linha in corr],
            "metodo": "Spearman (correlação de postos)",
        },
        "regras": regras,
        "modelo": modelo,
        "conjunta": conjunta,
        "nota_metodo": (
            "Mann-Whitney U com correção de Benjamini-Hochberg, delta de "
            "Cliff como tamanho de efeito e AUC univariada. Com dezenas de "
            "milhares de moléculas o p-valor perde utilidade: quase tudo dá "
            "significativo. O que separa o que importa do que não importa é "
            "o tamanho de efeito, e é por ele que a tabela é ordenada."
        ),
    }


def _magnitude(delta: float) -> str:
    """Escala de Romano et al. (2006) para o delta de Cliff."""
    if delta is None or math.isnan(delta):
        return "indefinida"
    d = abs(delta)
    if d < 0.147:
        return "desprezível"
    if d < 0.33:
        return "pequena"
    if d < 0.474:
        return "média"
    return "grande"


def _regras_por_classe(X, y) -> Dict[str, Any]:
    """
    Quanto de cada classe passa em Lipinski, Veber e Ghose.

    Serve para responder de forma direta a pergunta que o pesquisador faz
    primeiro: "as moléculas ativas deste ensaio se parecem com fármacos
    orais, ou o que funciona aqui está fora do espaço drug-like?"
    """
    idx = {d: i for i, d in enumerate(IDS_DESCRITORES)}

    def conta(mascara, criterio):
        sub = X[mascara]
        if len(sub) == 0:
            return {"n": 0, "passam": 0, "fracao": 0.0}
        passam = int(criterio(sub).sum())
        return {"n": int(len(sub)), "passam": passam,
                "fracao": round(passam / len(sub), 4)}

    criterios = {
        "lipinski": (
            "Regra dos cinco de Lipinski",
            "massa ≤ 500, logP ≤ 5, doadores ≤ 5, aceptores ≤ 10",
            lambda s: ((s[:, idx["massa"]] <= 500) & (s[:, idx["logp"]] <= 5)
                       & (s[:, idx["hbd"]] <= 5) & (s[:, idx["hba"]] <= 10)),
        ),
        "veber": (
            "Regra de Veber",
            "rotacionáveis ≤ 10 e TPSA ≤ 140 Å²",
            lambda s: ((s[:, idx["rotb"]] <= 10) & (s[:, idx["tpsa"]] <= 140)),
        ),
        "ghose": (
            "Filtro de Ghose",
            "massa 160–480, logP −0,4 a 5,6, átomos 20–70, refratividade 40–130",
            lambda s: ((s[:, idx["massa"]] >= 160) & (s[:, idx["massa"]] <= 480)
                       & (s[:, idx["logp"]] >= -0.4) & (s[:, idx["logp"]] <= 5.6)
                       & (s[:, idx["atomos_pesados"]] >= 20)
                       & (s[:, idx["atomos_pesados"]] <= 70)
                       & (s[:, idx["refratividade"]] >= 40)
                       & (s[:, idx["refratividade"]] <= 130)),
        ),
    }

    saida = {}
    for chave, (rot, desc, fn) in criterios.items():
        saida[chave] = {
            "rot": rot, "criterio": desc,
            "ativos": conta(y == 1, fn),
            "inativos": conta(y == 0, fn),
        }
    return saida


def _auc_cv(X, y, semente: int, n_arvores: int = 150) -> Optional[float]:
    """AUC por validação cruzada estratificada (5 dobras), só o número."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.metrics import roc_auc_score
        clf = RandomForestClassifier(
            n_estimators=n_arvores, min_samples_leaf=3, class_weight="balanced",
            random_state=semente, n_jobs=_n_jobs())
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=semente)
        prob = cross_val_predict(clf, X, y, cv=cv, method="predict_proba",
                                 n_jobs=_n_jobs())[:, 1]
        return round(float(roc_auc_score(y, prob)), 4)
    except Exception:  # noqa: BLE001
        return None


def _comparar_grupos(X, y, semente: int, n_desc: int, metas, receptores,
                     tem_pk: bool) -> Dict[str, Any]:
    """
    Responde "docking e farmacocinética ajudam juntos?" com número: o mesmo
    modelo, nas MESMAS moléculas, com cada combinação de grupos. O ganho de
    AUC sobre só os descritores é o que cada grupo acrescenta; se for ~0, ele
    não traz informação além do que a estrutura já diz.
    """
    import numpy as np

    colunas_dock = [i for i, m in enumerate(metas) if m["g"].startswith("Docking")]
    colunas_pk = [i for i, m in enumerate(metas) if m["g"].startswith("Farmacocin")]
    base = list(range(n_desc))
    combinacoes = [("Só descritores", base)]
    if colunas_dock:
        combinacoes.append(("Descritores + docking", base + colunas_dock))
    if colunas_pk:
        combinacoes.append(("Descritores + farmacocinética", base + colunas_pk))
    if colunas_dock and colunas_pk:
        combinacoes.append(("Descritores + docking + farmacocinética",
                            base + colunas_dock + colunas_pk))
    if colunas_dock:
        combinacoes.append(("Só docking", colunas_dock))
    if colunas_pk:
        combinacoes.append(("Só farmacocinética", colunas_pk))
    linhas = []
    for rot, cols in combinacoes:
        linhas.append({"combinacao": rot, "n_caracteristicas": len(cols),
                       "auc": _auc_cv(X[:, cols], y, semente)})
    ref = linhas[0]["auc"]
    for l in linhas:
        l["ganho_sobre_descritores"] = (
            None if ref is None or l["auc"] is None else round(l["auc"] - ref, 4))
    return {
        "linhas": linhas, "n_moleculas": int(len(y)),
        "ativos": int(np.sum(y)), "receptores": list(receptores),
        "com_farmacocinetica": tem_pk,
        "leitura": (
            "AUC por validação cruzada estratificada, mesmo modelo e mesmas "
            "moléculas em todas as linhas. Ganho perto de zero (menos de ~0,01) "
            "quer dizer que o grupo não acrescenta informação além dos "
            "descritores. O docking acompanha o tamanho da molécula, então "
            "parte do que ele 'explica' já estava nos descritores."),
    }


def _modelo(X, y, semente: int, metas=None) -> Optional[Dict[str, Any]]:
    """
    Floresta aleatória com validação cruzada estratificada.

    **Para que serve, e para que não serve.** Serve para ordenar
    descritores por poder discriminativo conjunto, que é algo que a
    análise univariada não dá: dois descritores fracos sozinhos podem ser
    fortes juntos. Não serve para prever atividade de molécula nova, e a
    resposta diz isso: não há conjunto de teste externo, não há domínio
    de aplicabilidade e os rótulos vêm de HTS de ponto único.

    ``class_weight="balanced"`` porque a proporção é de cerca de 9% de
    ativos: sem isso o modelo aprende a responder "inativo" sempre, acerta
    91% e não aprendeu nada. Pelo mesmo motivo a métrica reportada é AUC
    e não acurácia.
    """
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.metrics import roc_auc_score, average_precision_score
    except ImportError:
        return None

    import numpy as np
    try:
        clf = RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=3,
            class_weight="balanced", random_state=semente, n_jobs=_n_jobs(),
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=semente)
        prob = cross_val_predict(clf, X, y, cv=cv, method="predict_proba",
                                 n_jobs=_n_jobs())[:, 1]
        auc = float(roc_auc_score(y, prob))
        ap = float(average_precision_score(y, prob))

        clf.fit(X, y)
        importancias = [
            {"id": d["id"], "rot": d["rot"],
             "importancia": round(float(v), 4)}
            for d, v in zip(metas or DESCRITORES, clf.feature_importances_)
        ]
        importancias.sort(key=lambda x: x["importancia"], reverse=True)

        # Curva ROC em poucos pontos: o suficiente para desenhar e sem
        # mandar dezenas de milhares de pares pela rede.
        ordem = np.argsort(-prob)
        y_ord = np.asarray(y)[ordem]
        tp = np.cumsum(y_ord)
        fp = np.cumsum(1 - y_ord)
        tpr = tp / max(1, tp[-1])
        fpr = fp / max(1, fp[-1])
        passo = max(1, len(tpr) // 200)
        roc = [[round(float(fpr[i]), 4), round(float(tpr[i]), 4)]
               for i in range(0, len(tpr), passo)]
        roc.append([1.0, 1.0])

        return {
            "algoritmo": "Floresta aleatória, 300 árvores, class_weight=balanced",
            "validacao": "validação cruzada estratificada, 5 dobras",
            "auc": round(auc, 4),
            "average_precision": round(ap, 4),
            "linha_de_base_ap": round(float(np.mean(y)), 4),
            "importancias": importancias,
            "roc": roc,
            "ressalva": (
                "Este modelo ordena descritores por poder discriminativo "
                "conjunto. NÃO é um QSAR preditivo validado: não há conjunto "
                "de teste externo nem domínio de aplicabilidade, e os rótulos "
                "vêm de HTS de ponto único, com falso-positivo por agregação "
                "e interferência. A AUC acima descreve a separabilidade "
                "DESTE conjunto, não o acerto esperado em molécula nova."
            ),
        }
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------
# Análise de moléculas avulsas contra um conjunto
# ---------------------------------------------------------------------

def posicionar(smiles_lista: Sequence[str],
               nome_conjunto: str,
               amostra: int = AMOSTRA_PADRAO,
               semente: int = 42) -> Dict[str, Any]:
    """
    Onde as moléculas do usuário caem em relação ao conjunto de referência.

    É o que liga este módulo ao resto da plataforma: depois de gerar
    derivados ou rodar uma triagem, a pergunta é se aquelas moléculas se
    parecem com o que funciona contra *Leishmania* ou com o que não
    funciona. O percentil responde isso descritor a descritor.
    """
    import numpy as np

    smi_ref, y_ref, meta = carregar_conjunto(nome_conjunto, amostra, semente)
    ref_ativos, ref_inativos = [], []
    for smi, y in zip(smi_ref, y_ref):
        d = calcular_descritores(smi)
        if d is None:
            continue
        (ref_ativos if y == 1 else ref_inativos).append(
            [d[k] for k in IDS_DESCRITORES])

    if len(ref_ativos) < 20:
        raise QsarFalhou("O conjunto de referência tem ativos demais de menos.")

    A = np.asarray(ref_ativos, dtype=float)
    I = np.asarray(ref_inativos, dtype=float)

    saida = []
    for smi in smiles_lista:
        d = calcular_descritores(smi)
        if d is None:
            saida.append({"smiles": smi, "erro": "SMILES não pôde ser lido."})
            continue
        campos = []
        for i, meta_d in enumerate(DESCRITORES):
            v = d[meta_d["id"]]
            campos.append({
                "id": meta_d["id"], "rot": meta_d["rot"], "valor": round(v, 3),
                "percentil_ativos": round(float((A[:, i] < v).mean() * 100), 1),
                "percentil_inativos": round(float((I[:, i] < v).mean() * 100), 1),
                "mediana_ativos": round(float(np.median(A[:, i])), 3),
                "mediana_inativos": round(float(np.median(I[:, i])), 3),
            })
        saida.append({"smiles": smi, "descritores": campos})

    return {"meta": meta, "moleculas": saida,
            "n_referencia_ativos": len(ref_ativos),
            "n_referencia_inativos": len(ref_inativos)}
