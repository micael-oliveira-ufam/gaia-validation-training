"""
tools/gerar_derivados_rl_farmacocinetica.py
=============================================

Gerador de derivados em LINHA DE COMANDO — a contrapartida de geração do
treinador único ``tools/treinar_gerador_derivados.py``. Carrega o modelo que
ele gravou em ``data/generative_rl/`` (a MESMA pasta que a plataforma lê;
antes este script lia ``data/generative_rl_pk_dev/``, do treinador
experimental fundido ao de produção) e gera derivados de uma molécula que o
usuário digita, SMILES na mão, na hora.

A ideia central do pedido que originou este script: **não gerar nada
aleatório**. Duas fontes de candidatos, as duas amarradas à molécula de
partida, nunca soltas no espaço químico:

1. **Enumeração clássica de substituintes.** Em cada átomo de carbono com
   hidrogênio disponível, tenta-se anexar cada fragmento de uma biblioteca
   pequena e comum (metil, hidroxila, flúor, metóxi, ...). É o método mais
   velho e mais previsível de decoração de molécula-mãe — sempre preserva
   o esqueleto, porque só acrescenta, nunca reescreve.

2. **Geração guiada pelo modelo treinado (RL).** O MESMO modelo de
   linguagem ajustado por reinforcement learning no script de treino
   (recompensa de farmacocinética, sem docking) é usado aqui não para
   escrever uma molécula do zero, mas para COMPLETAR um ramo a partir de
   um ponto de inserção do SMILES da própria molécula de partida — o
   SMILES do usuário é cortado, o modelo escreve o que vem depois dentro
   de um parêntese, e o resto do SMILES original é colado em seguida. Por
   construção, o texto da molécula de partida continua inteiro lá dentro;
   e cada candidato ainda passa por uma verificação dura depois (contém a
   molécula de partida como subestrutura E tem o mesmo esqueleto de
   Murcko), para o que escapar dessa garantia nunca sair daqui.

As duas listas são unidas, de-duplicadas, e cada sobrevivente recebe uma
pontuação combinando até QUATRO sinais (pesos ajustáveis por linha de
comando, e normalizados para a pontuação ficar sempre em [0, 1]):

  - a PROBABILIDADE DE SER ATIVO contra *Leishmania*, pelo modelo QSAR de
    ``tools/qsar_leishmania.py`` (``--qsar-modelo``), que é o termo que
    antes não existia: a pontuação era farmacocinética e semelhança, e
    nada nela dizia respeito ao parasito. O modelo usado é o ESTRUTURAL,
    e dentro dele o COMITÊ dos melhores algoritmos (média das
    probabilidades de XGBoost, extra trees, LightGBM… conforme o que a
    validação cruzada aprovou) — o farmacocinético exigiria uma passada do
    ADMET-AI por candidato, o que a centenas de candidatos não fecha. O
    relatório traz também o DELTA em relação à molécula de partida, que é
    o número que decide se a decoração valeu a pena: P(ativa) alto num
    derivado de uma partida que já era alta não ganhou nada;

  - o ÍNDICE FARMACOCINÉTICO (o mesmo do script de treino: QED, Lipinski,
    TPSA, rotacionáveis, logP — sem nenhum dado de docking);
  - a SEMELHANÇA DE TANIMOTO com a molécula de partida (um derivado que
    mudou radicalmente não é mais "um derivado" no sentido que se espera
    aqui);
  - opcionalmente (peso 0 por padrão), a semelhança máxima de Tanimoto
    com as moléculas ATIVAS do mesmo conjunto de treino usado no script
    anterior — "os dados de treinamento obtidos no algoritmo anterior",
    reaproveitados aqui como referência, não como filtro: entra no
    relatório sempre, e só entra na pontuação se o peso for ligado
    explicitamente, porque puxar a geração para perto de uma lista fixa
    de moléculas conhecidas é uma escolha com consequência (menos
    novidade), que cabe a quem roda decidir, não ao script decidir sozinho.

A molécula de MAIOR pontuação, dentro dessas regras — que preserva a
estrutura, é a mais semelhante à de partida dentre as candidatas e tem o
melhor índice farmacocinético —, é destacada em primeiro lugar no
relatório e na imagem gerada.

Uso:

    # pede o SMILES interativamente
    python tools/gerar_derivados_rl_farmacocinetica.py

    # direto por linha de comando
    python tools/gerar_derivados_rl_farmacocinetica.py --smiles "CC(=O)Nc1ccc(O)cc1"

    # só enumeração, sem o modelo (não precisa ter treinado nada)
    python tools/gerar_derivados_rl_farmacocinetica.py --smiles "..." --sem-rl

    # ligando a semelhança com o conjunto de treino na pontuação final
    python tools/gerar_derivados_rl_farmacocinetica.py --smiles "..." --peso-semelhanca-treino 0.2

Depende do que já foi treinado por ``treinar_gerador_derivados.py`` (para
a parte de RL; sem isso, roda só a enumeração, com aviso). PyTorch, RDKit
e scikit-learn já são dependências do projeto.

Módulo da arquitetura: Ferramentas
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

RAIZ_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(RAIZ_REPO / "backend"))
# Antes importava o treinador experimental (classes de modelo próprias, em
# formato que a plataforma não lê). Agora usa os módulos de core/, os mesmos
# do treinador único e da API: um modelo treinado serve aos três.
from app.core import dispositivo as disp, gerador_lm, gerador_rl, qsar as qsar_core  # noqa: E402

TOKEN_PAD, TOKEN_BOS, TOKEN_EOS = gerador_lm.TOKEN_PAD, gerador_lm.TOKEN_BOS, gerador_lm.TOKEN_EOS


class ModeloCarregado:
    """Modelo do ``core/gerador_lm`` + o que a geração por prefixo precisa
    dele (vocabulário e dispositivo), num objeto só."""

    def __init__(self, rede, vocab, arquitetura: str, dispositivo: str):
        self.rede, self.vocab = rede, vocab
        self.arquitetura, self.dispositivo = arquitetura, dispositivo


# =============================================================================
# Biblioteca de substituintes — a parte de enumeração
# =============================================================================

SUBSTITUINTES: Dict[str, str] = {
    # --- os 16 originais ---------------------------------------------------
    "metil": "C", "etil": "CC", "hidroxila": "O", "amino": "N",
    "fluor": "F", "cloro": "Cl", "bromo": "Br", "metoxi": "OC",
    "etoxi": "OCC", "trifluormetil": "C(F)(F)F", "nitrila": "C#N",
    "carboxila": "C(=O)O", "acetamido": "NC(C)=O", "dimetilamino": "N(C)C",
    "sulfonamida": "S(=O)(=O)N", "ciclopropil": "C1CC1",
    # --- ampliação ---------------------------------------------------------
    # Grupos de decoração comuns em química medicinal, e bioisósteros dos que
    # já estavam. Não é lista aleatória: cada entrada cobre uma direção que a
    # biblioteca anterior não alcançava — e a cobertura importa porque a
    # enumeração só encontra o que está aqui dentro.
    "isopropil": "C(C)C", "terc-butil": "C(C)(C)C",      # volume
    "ciclobutil": "C1CCC1", "ciclopentil": "C1CCCC1",
    "fenil": "c1ccccc1", "benzil": "Cc1ccccc1",          # aromático
    "piridin-4-ila": "c1ccncc1", "imidazol-1-ila": "n1ccnc1",
    "morfolino": "N1CCOCC1", "piperazin-1-ila": "N1CCNCC1",
    "piperidin-1-ila": "N1CCCCC1", "pirrolidin-1-ila": "N1CCCC1",
    "iodo": "I", "difluormetil": "C(F)F",
    "trifluormetoxi": "OC(F)(F)F", "metiltio": "SC",
    "metilsulfonil": "S(=O)(=O)C", "acetila": "C(C)=O",
    "formila": "C=O", "carboxamida": "C(N)=O",
    "N-metilamida": "C(=O)NC", "ester-metilico": "C(=O)OC",
    "ureia": "NC(N)=O", "guanidina": "NC(N)=N",
    "nitro": "[N+](=O)[O-]", "azida": "N=[N+]=[N-]",
    "hidroximetil": "CO", "aminometil": "CN",
    "carboxietil": "CCC(=O)O", "hidroxietil": "CCO",
    "tetrazol-5-ila": "c1nnn[nH]1",                      # bioisóstero de carboxila
    "vinila": "C=C", "etinila": "C#C",
}


def pontos_substituiveis(mol: Chem.Mol) -> List[int]:
    """Átomos de carbono com pelo menos um hidrogênio disponível — os
    únicos pontos onde um substituinte entra sem reescrever o resto da
    molécula. Deliberadamente não mexe em heteroátomos (N-H, O-H): são
    posições mais sensíveis (podem mudar basicidade, ligação de
    hidrogênio) para decidir com uma regra tão simples quanto esta."""
    return [a.GetIdx() for a in mol.GetAtoms()
            if a.GetSymbol() == "C" and a.GetTotalNumHs() > 0]


def anexar_substituinte(mol: Chem.Mol, atom_idx: int, frag_smiles: str) -> Optional[Chem.Mol]:
    frag = Chem.MolFromSmiles(frag_smiles)
    if frag is None:
        return None
    combinado = Chem.RWMol(Chem.CombineMols(mol, frag))
    deslocamento = mol.GetNumAtoms()
    atomo = combinado.GetAtomWithIdx(atom_idx)
    hs_atual = atomo.GetTotalNumHs()
    if hs_atual <= 0:
        return None
    atomo.SetNoImplicit(True)
    atomo.SetNumExplicitHs(hs_atual - 1)
    combinado.AddBond(atom_idx, deslocamento, Chem.BondType.SINGLE)
    try:
        novo = combinado.GetMol()
        Chem.SanitizeMol(novo)
        return novo
    except Exception:  # noqa: BLE001
        return None


def gerar_por_enumeracao(parent_mol: Chem.Mol, max_candidatos: int = 300,
                         profundidade: int = 1, semente: int = 42,
                         registrar=print) -> Dict[str, Chem.Mol]:
    """
    Decora a molécula de partida com os fragmentos da biblioteca.

    `profundidade=1` é o produto cartesiano de posições × substituintes, uma
    substituição por molécula. `profundidade=2` aplica um segundo substituinte
    sobre os produtos da primeira rodada.

    O segundo nível não é o produto cartesiano inteiro — seriam
    (posições × fragmentos)², dezenas de milhares de moléculas para uma
    biblioteca de 49 fragmentos, a maioria absurda. A segunda rodada parte de
    uma AMOSTRA dos produtos do primeiro nível, sorteada com semente fixa para
    a rodada ser reproduzível, e respeita o mesmo teto de candidatos.
    """
    def uma_rodada(base: Chem.Mol, teto: int,
                   onde: Dict[str, Chem.Mol]) -> None:
        for idx in pontos_substituiveis(base):
            for frag in SUBSTITUINTES.values():
                novo = anexar_substituinte(base, idx, frag)
                if novo is None:
                    continue
                try:
                    smi = Chem.MolToSmiles(novo)
                except Exception:  # noqa: BLE001
                    continue
                onde.setdefault(smi, novo)
                if len(onde) >= teto:
                    return

    candidatos: Dict[str, Chem.Mol] = {}
    uma_rodada(parent_mol, max_candidatos, candidatos)
    n1 = len(candidatos)

    if profundidade >= 2 and len(candidatos) < max_candidatos:
        rng = random.Random(semente)
        base = list(candidatos.values())
        rng.shuffle(base)
        # Teto de 40 pontos de partida: além disso o segundo nível domina o
        # tempo da rodada sem acrescentar diversidade que a pontuação aproveite.
        for mol in base[:40]:
            if len(candidatos) >= max_candidatos:
                break
            uma_rodada(mol, max_candidatos, candidatos)
        registrar(f"  profundidade 2: {len(candidatos) - n1} candidatos com duas "
                  f"substituições, a partir de {min(len(base), 40)} produtos do "
                  "primeiro nível.")
    return candidatos


# =============================================================================
# Geração guiada pelo modelo treinado — a parte de RL
# =============================================================================

_TOKEN_ATOMO = re.compile(r"\[[^\]]+\]|Br|Cl|[BCNOPSFI]|[bcnops]")


def pontos_de_insercao(smiles: str) -> List[int]:
    """Posições do SMILES logo depois de cada átomo (e dos dígitos de
    fechamento de anel que o seguem), onde a gramática permite abrir um
    ramo ``(...)`` sem quebrar a sintaxe."""
    pontos: List[int] = []
    i = 0
    while i < len(smiles):
        m = _TOKEN_ATOMO.match(smiles, i)
        if not m:
            i += 1
            continue
        j = m.end()
        while j < len(smiles):
            if smiles[j].isdigit():
                j += 1
            elif smiles[j] == "%" and j + 2 < len(smiles):
                j += 3
            else:
                break
        pontos.append(j)
        i = j
    return pontos


def preserva_estrutura(parent_mol: Chem.Mol, child_mol: Chem.Mol) -> bool:
    """A molécula de partida INTEIRA como subestrutura do candidato, e o
    mesmo esqueleto de Murcko — a garantia dura de que "derivado" aqui
    quer dizer mesmo "a molécula de partida, mais alguma coisa", não
    "algo parecido". Um modelo pouco treinado pode fechar um ramo cedo
    demais e deixar sobrar um átomo solto, unido só por "." no SMILES
    (ex.: um boro desgarrado): isso ainda bate "contém a partida como
    subestrutura", então a exigência de um ÚNICO componente conectado
    entra aqui para barrar esse caso — um derivado de verdade é uma
    molécula só, não a de partida mais um fragmento desconexo."""
    try:
        if len(Chem.GetMolFrags(child_mol)) != 1:
            return False
        if child_mol.GetNumHeavyAtoms() <= parent_mol.GetNumHeavyAtoms():
            return False
        if not child_mol.HasSubstructMatch(parent_mol, useChirality=True):
            return False
        e_pai = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(parent_mol))
        e_filho = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(child_mol))
        return e_pai == e_filho
    except Exception:  # noqa: BLE001
        return False


def smiles_no_estilo_do_modelo(parent_mol: Chem.Mol, vocab: "gerador_lm.Vocabulario") -> str:
    """O banco de treino traz SMILES em Kekulé (maiúsculas, sem
    aromáticos minúsculos); um modelo treinado nesse estilo às vezes nem
    tem as letras minúsculas no vocabulário. Tenta as duas formas e usa a
    que couber inteira no vocabulário; "" se nenhuma couber."""
    # Primeiro com estereoquímica; se o vocabulário não a tem (o HTS não traz
    # @, / nem \), cai para a forma plana. O derivado sai sem estereoquímica.
    variantes = [Chem.MolToSmiles(parent_mol)]
    try:
        k = Chem.Mol(parent_mol)
        Chem.Kekulize(k, clearAromaticFlags=True)
        variantes.append(Chem.MolToSmiles(k, kekuleSmiles=True))
        variantes.append(Chem.MolToSmiles(parent_mol, isomericSmiles=False))
        variantes.append(Chem.MolToSmiles(k, kekuleSmiles=True, isomericSmiles=False))
    except Exception:  # noqa: BLE001
        pass
    for v in variantes:
        if all(c in vocab.stoi for c in v):
            return v
    return ""


def continuar_com_modelo(modelo: ModeloCarregado, prefixo: str, n: int, max_novos: int = 30,
                         temperatura: float = 1.0,
                         ate_fechar_ramo: bool = False) -> List[Optional[str]]:
    """
    Continua um PREFIXO de SMILES em vez de começar do zero — o que permite
    ao modelo decorar uma molécula que já existe sem reescrevê-la. Delega a
    ``gerador_lm.amostrar_continuacoes``, a mesma função que a API usa.

    Com ``ate_fechar_ramo=True``, o prefixo termina num ``(`` recém-aberto e
    a geração para quando esse parêntese fecha, devolvendo o ramo já com o
    ``)`` final; sem ela, para em ``<eos>``. Continuação que não fechou o
    ramo a tempo, ou prefixo com caractere fora do vocabulário, vira ``None``.
    """
    return gerador_lm.amostrar_continuacoes(
        modelo.rede, modelo.vocab, prefixo, n, max_novos=max_novos,
        temperatura=temperatura, ate_fechar_ramo=ate_fechar_ramo,
        dispositivo=modelo.dispositivo,
    )


def gerar_por_rl(modelo, parent_mol: Chem.Mol, max_candidatos: int = 300,
                 tamanho_ramo: int = 30, registrar=print) -> Dict[str, Chem.Mol]:
    psmi = smiles_no_estilo_do_modelo(parent_mol, modelo.vocab)
    if not psmi:
        registrar("  a molécula de partida tem caracteres fora do vocabulário do "
                 "modelo treinado; pulando a geração por RL.")
        return {}

    pontos = pontos_de_insercao(psmi)
    candidatos: Dict[str, Chem.Mol] = {}
    tentativas, limite_tentativas = 0, max_candidatos * 8
    rodadas = 0

    while len(candidatos) < max_candidatos and tentativas < limite_tentativas and rodadas < 60:
        rodadas += 1
        for p in random.sample(pontos, min(len(pontos), 5)):
            for c in continuar_com_modelo(modelo, psmi[:p] + "(", n=4,
                                          max_novos=tamanho_ramo, ate_fechar_ramo=True):
                tentativas += 1
                if not c:
                    continue
                _tentar_candidato(psmi[:p] + "(" + c + psmi[p:], parent_mol, candidatos)
                if len(candidatos) >= max_candidatos:
                    return candidatos
        for c in continuar_com_modelo(modelo, psmi, n=4, max_novos=tamanho_ramo):
            tentativas += 1
            if not c:
                continue
            _tentar_candidato(psmi + c, parent_mol, candidatos)
            if len(candidatos) >= max_candidatos:
                return candidatos

    return candidatos


def _tentar_candidato(smiles: str, parent_mol: Chem.Mol, candidatos: Dict[str, Chem.Mol]) -> None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return
    try:
        Chem.SanitizeMol(mol)
    except Exception:  # noqa: BLE001
        return
    if not preserva_estrutura(parent_mol, mol):
        return
    candidatos.setdefault(Chem.MolToSmiles(mol), mol)


# =============================================================================
# Pontuação
# =============================================================================

def carregar_qsar(caminho: Optional[str], registrar=print) -> Optional[Dict[str, Any]]:
    """
    Carrega o pacote gravado por ``tools/qsar_leishmania.py``.

    Usa o modelo ESTRUTURAL (descritores do RDKit), e dentro dele o COMITÊ
    quando houver — a média das probabilidades dos melhores algoritmos, que
    no topo da lista ordenada supera qualquer um sozinho. O modelo
    farmacocinético do mesmo pacote exigiria uma passada do ADMET-AI por
    candidato; a centenas de candidatos por rodada, isso não fecha.
    """
    if not caminho:
        return None
    caminho_p = Path(caminho)
    if not caminho_p.is_file():
        registrar(f"  modelo QSAR não encontrado em {caminho_p}; a pontuação fica "
                  "sem o termo de atividade (ver --qsar-modelo).")
        return None
    try:
        import joblib
        pacote = joblib.load(caminho_p)
        # Comitê só quando ele de fato superou o melhor individual na
        # validação cruzada — o pacote grava esse veredito.
        comite = pacote.get("estrutural_comite")
        individual = pacote.get("estrutural")
        if comite and (comite.get("metricas") or {}).get("supera_melhor_individual"):
            alvo = comite
        else:
            alvo = individual or comite
        if not alvo:
            registrar("  o pacote QSAR não traz modelo estrutural "
                      "(treinado com --sem-estrutural?); termo de atividade desligado.")
            return None
        from qsar_leishmania import descritores_estruturais
        m = alvo.get("metricas") or {}
        detalhe = ""
        if m:
            detalhe = (f" — ROC-AUC {m.get('roc_auc', float('nan')):.3f}, "
                       f"PR-AUC {m.get('pr_auc', float('nan')):.3f}, "
                       f"EF 1% {m.get('ef_1pct', float('nan')):.1f}×")
        registrar(f"Oráculo QSAR: {alvo['nome']}{detalhe}")
        return {"modelo": alvo["modelo"], "nome": alvo["nome"],
                "descritores": descritores_estruturais, "metricas": m}
    except Exception as exc:  # noqa: BLE001
        registrar(f"  não foi possível carregar o modelo QSAR "
                  f"({type(exc).__name__}: {exc}); termo de atividade desligado.")
        return None


def probabilidades_ativas(qsar: Optional[Dict[str, Any]], smiles: List[str],
                          n_jobs: int = -1) -> List[Optional[float]]:
    """
    P(ativa contra Leishmania) para uma LISTA de SMILES, de uma vez.

    Em lote de propósito: predizer um por um custa uma chamada de descritores
    e uma de `predict_proba` por molécula, e numa rodada de centenas de
    candidatos o custo da repetição passa o do cálculo em si.
    """
    if qsar is None or not smiles:
        return [None] * len(smiles)
    try:
        X, _ = qsar["descritores"](smiles, n_jobs=n_jobs, registrar=lambda *_: None)
        import numpy as np
        ok = np.isfinite(X).any(axis=1)
        saida: List[Optional[float]] = [None] * len(smiles)
        if ok.any():
            ps = qsar["modelo"].predict_proba(np.nan_to_num(X[ok]))[:, 1]
            for destino, valor in zip(np.where(ok)[0], ps):
                saida[int(destino)] = float(valor)
        return saida
    except Exception:  # noqa: BLE001  (sem o termo, a rodada continua)
        return [None] * len(smiles)


# Marcador (não é um arquivo): "use o conjunto embutido da plataforma".
CONJUNTO_EMBUTIDO = Path("<conjunto-embutido>")


def _ativos_do_csv(caminho: Path) -> List[str]:
    """SMILES das moléculas ativas de um CSV(.gz) com colunas de SMILES e de
    desfecho. Sem caminho próprio, o conjunto embutido da plataforma é lido
    pelo mesmo ``core/qsar`` que o treinador usa."""
    if caminho == CONJUNTO_EMBUTIDO:
        smiles, rotulos, _meta = qsar_core.carregar_conjunto("leishmania_major_hts", amostra=0)
        return [smi for smi, y in zip(smiles, rotulos) if y == 1]
    import pandas as pd
    d = pd.read_csv(caminho)  # .gz é reconhecido pela extensão
    col_smiles = next(c for c in d.columns if c.lower() in ("smiles", "smile"))
    col_ativo = next(c for c in d.columns if c.lower() in
                     ("ativo", "active", "activity outcome", "outcome", "label"))
    ativo = d[col_ativo]
    if ativo.dtype == object:
        ativo = ativo.astype(str).str.lower().isin(("1", "ativo", "active", "true"))
    else:
        ativo = ativo == 1
    return d.loc[ativo, col_smiles].astype(str).tolist()


def carregar_fp_treino(caminho_dataset: Optional[Path], limite: int,
                       registrar=print) -> List:
    """Impressões digitais de Morgan das moléculas ativas do MESMO
    conjunto usado no treino — "os dados de treinamento obtidos no
    algoritmo anterior", reaproveitados aqui como referência de
    semelhança (ver docstring do módulo sobre o papel disto)."""
    if caminho_dataset is None:
        return []
    try:
        ativos = _ativos_do_csv(caminho_dataset)
    except Exception as exc:  # noqa: BLE001
        registrar(f"  não foi possível carregar o conjunto de treino para "
                 f"referência de semelhança: {exc}")
        return []
    if limite and len(ativos) > limite:
        random.Random(0).shuffle(ativos)
        ativos = ativos[:limite]
    fps = []
    for smi in ativos:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024))
    return fps


def semelhanca_maxima(mol: Chem.Mol, fps_referencia: List) -> float:
    if not fps_referencia:
        return 0.0
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
    return max(DataStructs.TanimotoSimilarity(fp, ref) for ref in fps_referencia)


def postos_de_atividade(ps: List[Optional[float]]) -> List[Optional[float]]:
    """
    Converte P(ativa) em posto percentil (0 a 1) DENTRO desta rodada.

    Por que não usar a probabilidade crua na pontuação
    --------------------------------------------------
    O modelo foi treinado num conjunto com 9% de ativas, então para a maioria
    das moléculas ele devolve algo entre 0,00 e 0,05. Somado a um índice
    farmacocinético que vive entre 0,3 e 0,9 e a uma semelhança de Tanimoto
    entre 0,4 e 0,9, esse termo não competia: dois candidatos separados por um
    fator de DEZ em probabilidade (0,004 contra 0,04) diferiam em 0,036 na
    pontuação, menos do que o ruído dos outros termos. O resultado era uma
    lista ordenada que ignorava a atividade na prática — foi o que apareceu no
    primeiro teste com paracetamol, em que o primeiro colocado tinha P(ativa)
    ABAIXO da molécula de partida e 57 candidatos melhores em atividade
    ficaram para trás.

    O posto percentil resolve isso sem distorcer o que o modelo diz: a ordem
    das probabilidades é preservada inteira, e só a escala muda, para a faixa
    que os outros termos ocupam. A probabilidade crua e o delta continuam no
    relatório, que é onde se lê o valor absoluto.

    Candidatos sem predição (SMILES que o RDKit não leu) ficam com None e não
    recebem o termo.
    """
    validos = [(i, v) for i, v in enumerate(ps) if v is not None]
    saida: List[Optional[float]] = [None] * len(ps)
    if not validos:
        return saida
    if len(validos) == 1:
        saida[validos[0][0]] = 1.0
        return saida
    ordenados = sorted(validos, key=lambda t: t[1])
    # Empates recebem o mesmo posto: moléculas com a mesma probabilidade não
    # podem ser desempatadas pela ordem em que saíram da enumeração.
    n = len(ordenados) - 1
    k = 0
    while k < len(ordenados):
        j = k
        while j + 1 < len(ordenados) and ordenados[j + 1][1] == ordenados[k][1]:
            j += 1
        posto = ((k + j) / 2) / n
        for t in range(k, j + 1):
            saida[ordenados[t][0]] = posto
        k = j + 1
    return saida


def avaliar_candidato(mol: Chem.Mol, parent_mol: Chem.Mol, parent_fp,
                      fps_treino: List, pesos: Dict[str, float],
                      p_ativa: Optional[float] = None,
                      p_ativa_partida: Optional[float] = None,
                      atividade_relativa: Optional[float] = None) -> Dict[str, Any]:
    """
    Pontua um candidato. A pontuação é uma soma ponderada em [0, 1] de até
    quatro sinais, e os pesos são normalizados por quem chama:

      - **atividade**: P(ativa contra *Leishmania*) pelo modelo QSAR. É o
        termo que faltava: até aqui a pontuação era farmacocinética e
        semelhança, e nada nela dizia respeito ao parasito.
      - **farmacocinético**: o índice de regras (QED, Lipinski, TPSA,
        rotacionáveis, logP) do script de treino.
      - **semelhança à partida**: um derivado que mudou demais deixou de ser
        derivado no sentido que se espera aqui.
      - **semelhança ao conjunto de treino**: referência, opcional.

    `delta_p_ativa` é o que mais importa na leitura: a probabilidade do
    candidato MENOS a da molécula de partida. Um derivado com P(ativa) alto
    numa molécula de partida que já era alta não ganhou nada — o que decide
    se a decoração valeu a pena é a diferença, não o valor absoluto.
    """
    indice_pk, detalhes_pk = gerador_rl.indice_farmacocinetico(mol)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
    similaridade_partida = DataStructs.TanimotoSimilarity(fp, parent_fp)
    semelhanca_treino = semelhanca_maxima(mol, fps_treino) if fps_treino else None

    # Na pontuação entra a atividade RELATIVA (posto percentil entre os
    # candidatos desta rodada), não o P(ativa) cru — ver `postos_de_atividade`.
    termo_atividade = (atividade_relativa if atividade_relativa is not None
                       else (p_ativa if p_ativa is not None else 0.0))
    pontuacao = (pesos["farmacocinetico"] * indice_pk
                + pesos["similaridade_partida"] * similaridade_partida
                + pesos["semelhanca_treino"] * (semelhanca_treino or 0.0)
                + pesos["atividade"] * termo_atividade)

    delta = (None if (p_ativa is None or p_ativa_partida is None)
             else round(p_ativa - p_ativa_partida, 4))

    return {
        "smiles": Chem.MolToSmiles(mol),
        "pontuacao_final": round(pontuacao, 4),
        "p_ativa": round(p_ativa, 4) if p_ativa is not None else None,
        "delta_p_ativa": delta,
        "atividade_relativa": (round(atividade_relativa, 4)
                               if atividade_relativa is not None else None),
        "indice_farmacocinetico": round(indice_pk, 4),
        "similaridade_partida": round(similaridade_partida, 4),
        "semelhanca_treino": round(semelhanca_treino, 4) if semelhanca_treino is not None else None,
        **detalhes_pk,
    }


# =============================================================================
# Prancha com TODOS os derivados gerados
# =============================================================================

def _desenhar_molecula(mol: Chem.Mol, largura: int, altura: int) -> "Image.Image":
    """
    Desenha uma molécula em PNG, no tamanho pedido.

    Usa ``MolDraw2DCairo`` em vez de ``Draw.MolToImage`` porque o Cairo desenha
    na resolução que se pede, sem reamostrar: uma prancha para impressão precisa
    de traço nítido em 600 px de lado, e a imagem ampliada depois sai borrada.
    """
    from io import BytesIO
    from PIL import Image
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    m = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(m)
    rdDepictor.StraightenDepiction(m)
    desenhista = rdMolDraw2D.MolDraw2DCairo(largura, altura)
    opcoes = desenhista.drawOptions()
    opcoes.addStereoAnnotation = True      # a estereoquímica do derivado importa
    opcoes.bondLineWidth = 2
    opcoes.padding = 0.06
    rdMolDraw2D.PrepareAndDrawMolecule(desenhista, m)
    desenhista.FinishDrawing()
    return Image.open(BytesIO(desenhista.GetDrawingText())).convert("RGB")


def prancha_de_todos(avaliados: List[Dict[str, Any]], parent_mol: Chem.Mol,
                     parent_smiles: str, p_partida: Optional[float],
                     pasta: Path, por_linha: int = 5, por_pagina: int = 25,
                     lado: int = 560, registrar=print) -> List[Path]:
    """
    Uma prancha em alta resolução com a estrutura de TODOS os derivados
    gerados, não só dos melhores.

    Por que não usar ``Draw.MolsToGridImage`` para isto
    ---------------------------------------------------
    Aquela função serve a uma grade pequena: ela compõe tudo numa imagem só,
    sem paginar, e a legenda vai numa linha curta por molécula. Com 250 ou 500
    derivados sai uma imagem de dezenas de milhares de pixels de altura, que
    nenhum visualizador abre direito e nenhuma revista aceita. Aqui cada
    molécula é desenhada no seu tamanho final e as páginas são montadas à mão,
    o que também abre espaço para a ficha de três linhas embaixo de cada
    estrutura — pontuação, P(ativa) com o delta, e logP, que é o número que
    denuncia a deriva para lipofilia.

    A molécula de partida abre a primeira página, com moldura, para a
    comparação ser direta.

    Devolve a lista de arquivos PNG gravados; grava também um PDF único com
    todas as páginas.
    """
    from PIL import Image, ImageDraw, ImageFont

    pasta.mkdir(parents=True, exist_ok=True)
    altura_ficha = 86
    margem, espaco = 44, 18
    titulo_alt = 96

    def fonte(tamanho: int, negrito: bool = False):
        # Pilha de fontes do sistema; nenhuma é baixada. Se nenhuma existir,
        # a bitmap embutida do PIL ainda desenha — pequena, mas legível.
        caminhos = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if negrito else ""),
            "/usr/share/fonts/truetype/liberation/LiberationSans-%s.ttf"
            % ("Bold" if negrito else "Regular"),
        ]
        for c in caminhos:
            try:
                return ImageFont.truetype(c, tamanho)
            except Exception:  # noqa: BLE001
                continue
        return ImageFont.load_default()

    f_titulo, f_sub = fonte(34, True), fonte(20)
    f_rot, f_val = fonte(21, True), fonte(19)

    # A partida entra como primeiro item, marcada.
    itens: List[Dict[str, Any]] = [{
        "smiles": parent_smiles, "mol": parent_mol, "partida": True,
        "p_ativa": p_partida,
    }]
    for d in avaliados:
        m = Chem.MolFromSmiles(d["smiles"])
        if m is not None:
            itens.append({**d, "mol": m, "partida": False})

    n_derivados = len(itens) - 1
    paginas: List[Path] = []
    imagens_pdf: List["Image.Image"] = []
    total_paginas = max(1, (len(itens) + por_pagina - 1) // por_pagina)

    for n_pagina in range(total_paginas):
        fatia = itens[n_pagina * por_pagina:(n_pagina + 1) * por_pagina]
        if not fatia:
            break
        colunas = min(por_linha, len(fatia))
        linhas = (len(fatia) + por_linha - 1) // por_linha
        largura = margem * 2 + colunas * lado + (colunas - 1) * espaco
        altura = (titulo_alt + margem + linhas * (lado + altura_ficha)
                  + (linhas - 1) * espaco + margem)
        pagina = Image.new("RGB", (largura, altura), "white")
        pintor = ImageDraw.Draw(pagina)

        pintor.text((margem, 30), "Derivados gerados — estrutura química",
                    fill="#16161a", font=f_titulo)
        pintor.text((margem, 72),
                    f"Molécula de partida: {parent_smiles}   ·   "
                    f"{n_derivados} derivados   ·   "
                    f"página {n_pagina + 1} de {total_paginas}",
                    fill="#52514e", font=f_sub)

        for k, item in enumerate(fatia):
            col, lin = k % por_linha, k // por_linha
            x = margem + col * (lado + espaco)
            y = titulo_alt + margem + lin * (lado + altura_ficha + espaco)

            try:
                img = _desenhar_molecula(item["mol"], lado, lado)
            except Exception:  # noqa: BLE001  (uma molécula ruim não derruba a prancha)
                img = Image.new("RGB", (lado, lado), "white")
                ImageDraw.Draw(img).text((lado // 2 - 70, lado // 2),
                                         "nao foi possivel desenhar",
                                         fill="#b3382c", font=f_val)
            pagina.paste(img, (x, y))

            indice_global = n_pagina * por_pagina + k
            if item["partida"]:
                pintor.rectangle([x - 6, y - 6, x + lado + 6, y + lado + altura_ficha],
                                 outline="#2a78d6", width=5)
                pintor.text((x + 6, y + lado + 8), "MOLÉCULA DE PARTIDA",
                            fill="#2a78d6", font=f_rot)
                linha2 = (f"P(ativa) = {item['p_ativa']:.4f}"
                          if item["p_ativa"] is not None else "P(ativa) nao calculada")
                pintor.text((x + 6, y + lado + 34), linha2, fill="#16161a", font=f_val)
            else:
                pintor.text((x + 6, y + lado + 8),
                            f"#{indice_global}   pontuação {item['pontuacao_final']:.3f}",
                            fill="#16161a", font=f_rot)
                if item.get("p_ativa") is not None:
                    delta = item.get("delta_p_ativa")
                    texto = f"P(ativa) = {item['p_ativa']:.4f}"
                    if delta is not None:
                        texto += f"   ({delta:+.4f} vs partida)"
                    # Laranja quando melhorou, azul quando piorou: a mesma
                    # convenção das figuras do QSAR, e nunca só a cor — o sinal
                    # do número está escrito ao lado.
                    cor = "#eb6834" if (delta or 0) > 0 else "#2a78d6"
                    pintor.text((x + 6, y + lado + 34), texto, fill=cor, font=f_val)
                pintor.text((x + 6, y + lado + 58),
                            f"logP {item.get('logp', float('nan')):.2f}   ·   "
                            f"QED {item.get('qed', float('nan')):.2f}   ·   "
                            f"{item.get('origem', '')}",
                            fill="#52514e", font=f_val)

        caminho = pasta / f"derivados_todos_pagina{n_pagina + 1:02d}.png"
        pagina.save(caminho, dpi=(300, 300))
        paginas.append(caminho)
        imagens_pdf.append(pagina)

    if imagens_pdf:
        caminho_pdf = pasta / "derivados_todos.pdf"
        imagens_pdf[0].save(caminho_pdf, save_all=True,
                            append_images=imagens_pdf[1:], resolution=300.0)
        registrar(f"Prancha com TODOS os {n_derivados} derivados: "
                  f"{len(paginas)} página(s) PNG em {pasta} e o PDF "
                  f"{caminho_pdf.name}")
    return paginas


# =============================================================================
# Carregamento do modelo treinado
# =============================================================================

def carregar_modelo_treinado(pasta: Path, nome_arquivo: str, dispositivo: str,
                             registrar=print) -> Optional[ModeloCarregado]:
    if not (pasta / f"{nome_arquivo}.pt").is_file() or not (pasta / f"{nome_arquivo}.vocab.json").is_file():
        return None
    rede, vocab, arquitetura = gerador_lm.carregar_modelo(pasta, nome_arquivo, dispositivo)
    registrar(f"Modelo '{nome_arquivo}' carregado de {pasta} (arquitetura: {arquitetura})")
    return ModeloCarregado(rede, vocab, arquitetura, dispositivo)


# =============================================================================
# Linha de comando
# =============================================================================

def ler_argumentos() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gera derivados de uma molécula digitada pelo usuário, unindo "
                   "geração guiada pelo modelo de RL treinado (farmacocinética) "
                   "com enumeração clássica de substituintes.",
    )
    p.add_argument("--smiles", default=None,
                  help="SMILES da molécula de partida. Sem isto, pede interativamente.")
    p.add_argument("--pasta-treino", default=str(gerador_lm.PASTA_MODELOS),
                  help="Pasta de saída de treinar_gerador_derivados.py "
                       "(padrão: a mesma que a plataforma lê).")
    p.add_argument("--modelo", choices=["rl", "prior"], default="rl",
                  help="Qual checkpoint usar: 'rl' (ajustado por RL, padrão) ou "
                       "'prior' (só o pré-treino de linguagem, sem RL).")
    p.add_argument("--sem-rl", action="store_true",
                  help="Não tenta carregar nem usar o modelo; só enumeração.")
    p.add_argument("--max-enumeracao", type=int, default=300)
    p.add_argument("--max-rl", type=int, default=300)
    p.add_argument("--tamanho-ramo", type=int, default=30,
                  help="Comprimento máximo, em tokens, de cada ramo gerado pelo RL.")
    p.add_argument("--temperatura", type=float, default=1.0)
    p.add_argument("--n-finais", type=int, default=20,
                  help="Quantos derivados entram no relatório e na imagem final.")
    p.add_argument("--qsar-modelo", default="",
                   help="modelo_qsar.joblib gerado por tools/qsar_leishmania.py. Com "
                        "ele, a pontuação passa a incluir a probabilidade de o derivado "
                        "ser ativo contra Leishmania — o termo que antes não existia.")
    p.add_argument("--peso-atividade", type=float, default=0.45,
                   help="Peso de P(ativa) na pontuação. Só tem efeito com "
                        "--qsar-modelo; sem ele, os demais pesos são renormalizados.")
    p.add_argument("--peso-farmacocinetico", type=float, default=0.30)
    p.add_argument("--peso-similaridade-partida", type=float, default=0.25)
    p.add_argument("--profundidade-enumeracao", type=int, default=1, choices=[1, 2],
                   help="1 (padrão): uma substituição por derivado. 2: aplica um "
                        "segundo substituinte sobre parte dos produtos do primeiro "
                        "nível.")
    p.add_argument("--min-delta-ativa", type=float, default=None,
                   help="Descarta derivados cuja P(ativa) não supere a da molécula de "
                        "partida em pelo menos este valor. Ex.: 0.0 mantém só os que "
                        "melhoraram. Sem isto, nada é descartado e o delta fica só no "
                        "relatório.")
    p.add_argument("--max-logp", type=float, default=None,
                   help="Descarta derivados acima deste logP. Existe porque, no "
                        "conjunto de Leishmania, as ativas são em média mais "
                        "lipofílicas que as inativas: maximizar P(ativa) empurra a "
                        "decoração para logP alto, e um candidato com logP 9 não é "
                        "candidato a nada. 5,0 é o limite de Lipinski; desligado por "
                        "padrão, para não filtrar a molécula de partida de quem está "
                        "trabalhando com terpenos.")
    p.add_argument("--sem-prancha-completa", action="store_true",
                   help="Não desenhar a prancha com TODOS os derivados (só a grade "
                        "dos melhores). Útil quando a rodada gera milhares de "
                        "candidatos e só interessa o topo.")
    p.add_argument("--por-linha", type=int, default=5,
                   help="Estruturas por linha na prancha completa.")
    p.add_argument("--por-pagina", type=int, default=25,
                   help="Estruturas por página na prancha completa.")
    p.add_argument("--lado-estrutura", type=int, default=560,
                   help="Lado, em pixels, de cada estrutura na prancha completa. "
                        "560 dá ~4,7 cm a 300 dpi, legível impresso.")
    p.add_argument("--prioridade-baixa", action="store_true",
                   help="Roda com prioridade baixa: cede a vez a outros programas.")
    p.add_argument("--nucleos", type=int, default=-1,
                   help="Núcleos no cálculo de descritores. -1 (padrão) = todos.")
    p.add_argument("--peso-semelhanca-treino", type=float, default=0.0,
                  help="0 por padrão: a semelhança com o conjunto de treino entra "
                       "no relatório sempre, mas só entra na pontuação se este peso "
                       "for maior que zero (ver docstring do módulo).")
    p.add_argument("--dataset", default=None,
                  help="Caminho do CSV(.gz) de treino, para a referência de "
                       "semelhança; padrão: data/qsar/leishmania_major_hts.csv.gz")
    p.add_argument("--limite-referencia-treino", type=int, default=3000,
                  help="Amostra do conjunto de treino usada como referência de "
                       "semelhança (0 = todas).")
    p.add_argument("--semente", type=int, default=42)
    p.add_argument("--dispositivo", default="auto",
                   help="cpu, cuda, ou auto (padrão): usa a GPU quando ela de fato "
                        "executar, e cai para CPU quando não. Antes era 'cpu' fixo, "
                        "então quem tinha placa gerava na CPU sem saber.")
    p.add_argument("--saida", default=str(RAIZ_REPO / "data" / "derivados_rl"))
    return p.parse_args()


def registrar(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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


def main() -> None:
    args = ler_argumentos()
    # --nucleos: -1 ou 0 = todos; N = só N (afinidade, BLAS, torch e n_jobs).
    nucleos.aplicar(args.nucleos if args.nucleos > 0 else nucleos.da_configuracao(),
                    prioridade_baixa=args.prioridade_baixa,
                    registrar=lambda m: print(m, flush=True))
    nucleos.aplicar_torch()
    random.seed(args.semente)
    torch.manual_seed(args.semente)

    smiles_entrada = args.smiles or input("SMILES da molécula de partida: ").strip()
    parent_mol = Chem.MolFromSmiles(smiles_entrada)
    if parent_mol is None:
        registrar(f"SMILES inválido: {smiles_entrada!r}")
        sys.exit(1)
    try:
        Chem.SanitizeMol(parent_mol)
    except Exception as exc:  # noqa: BLE001
        registrar(f"Molécula inválida após sanitização: {exc}")
        sys.exit(1)

    parent_smiles_canon = Chem.MolToSmiles(parent_mol)
    pasta_saida = Path(args.saida)
    pasta_saida.mkdir(parents=True, exist_ok=True)
    registrar(f"Molécula de partida: {parent_smiles_canon}")
    registrar(f"Pasta de saída: {pasta_saida}")

    # -----------------------------------------------------------------
    # 1) Enumeração de substituintes
    # -----------------------------------------------------------------
    registrar(f"Enumerando substituintes ({len(SUBSTITUINTES)} fragmentos, "
              f"profundidade {args.profundidade_enumeracao}, até "
              f"{args.max_enumeracao} candidatos) ...")
    candidatos_enum = gerar_por_enumeracao(parent_mol, args.max_enumeracao,
                                           args.profundidade_enumeracao,
                                           args.semente, registrar)
    registrar(f"  {len(candidatos_enum)} candidatos por enumeração.")

    # -----------------------------------------------------------------
    # 2) Geração guiada pelo modelo treinado (RL)
    # -----------------------------------------------------------------
    candidatos_rl: Dict[str, Chem.Mol] = {}
    if not args.sem_rl:
        # A prova de execução mora em core/dispositivo.py e é a mesma do treino:
        # `torch.cuda.is_available()` devolve True numa placa cujos kernels não
        # existem na roda do PyTorch instalada, e o erro só apareceria no meio
        # da geração.
        args.dispositivo = disp.resolver_dispositivo(args.dispositivo, registrar)
        modelo = carregar_modelo_treinado(Path(args.pasta_treino), args.modelo,
                                          args.dispositivo, registrar)
        if modelo is None:
            registrar(
                f"Não há modelo treinado em {args.pasta_treino} (arquivo "
                f"'{args.modelo}.pt'). Rode primeiro:\n"
                "  python tools/treinar_gerador_derivados.py\n"
                "Seguindo só com a enumeração (--sem-rl para tirar este aviso)."
            )
        else:
            registrar(f"Gerando por RL (até {args.max_rl} candidatos) ...")
            try:
                candidatos_rl = gerar_por_rl(modelo, parent_mol, args.max_rl,
                                            args.tamanho_ramo, registrar)
            except Exception as exc:  # noqa: BLE001
                if not disp.e_erro_de_cuda(exc) or args.dispositivo == "cpu":
                    raise
                # Recarregar na CPU custa segundos (o modelo é pequeno) e salva
                # a rodada inteira. Diferente do treino, aqui não se perde nada.
                registrar(f"Erro de CUDA na geração ({type(exc).__name__}); "
                          "recarregando o modelo na CPU e refazendo esta etapa.")
                modelo = carregar_modelo_treinado(Path(args.pasta_treino),
                                                  args.modelo, "cpu", registrar)
                args.dispositivo = "cpu"
                candidatos_rl = gerar_por_rl(modelo, parent_mol, args.max_rl,
                                            args.tamanho_ramo, registrar)
            registrar(f"  {len(candidatos_rl)} candidatos por RL (preservando a "
                     "estrutura de partida).")
    else:
        registrar("--sem-rl: pulando a geração guiada pelo modelo.")

    # -----------------------------------------------------------------
    # 3) Une, de-duplica e pontua
    # -----------------------------------------------------------------
    origem: Dict[str, str] = {}
    candidatos: Dict[str, Chem.Mol] = {}
    for smi, mol in candidatos_enum.items():
        candidatos[smi] = mol
        origem[smi] = "enumeração"
    for smi, mol in candidatos_rl.items():
        if smi in candidatos:
            origem[smi] = "enumeração + RL"
        else:
            candidatos[smi] = mol
            origem[smi] = "RL"

    if not candidatos:
        registrar("Nenhum derivado foi gerado (nem por enumeração, nem por RL). "
                 "Confira o SMILES de entrada.")
        sys.exit(1)

    registrar(f"Total de candidatos únicos (enumeração + RL): {len(candidatos)}")

    # ----- oráculo QSAR: o termo de atividade --------------------------
    qsar = carregar_qsar(args.qsar_modelo, registrar)
    if qsar is None and args.qsar_modelo:
        registrar("  seguindo sem o termo de atividade.")
    elif qsar is None:
        registrar("Sem --qsar-modelo: a pontuação é farmacocinética e semelhança, e "
                  "nada nela diz respeito à atividade contra Leishmania. Treine o "
                  "modelo com tools/qsar_leishmania.py para mudar isso.")

    pesos = {
        "atividade": args.peso_atividade if qsar is not None else 0.0,
        "farmacocinetico": args.peso_farmacocinetico,
        "similaridade_partida": args.peso_similaridade_partida,
        "semelhanca_treino": args.peso_semelhanca_treino,
    }
    # Normalização: sem o oráculo, o peso da atividade iria para o vácuo e a
    # pontuação cairia de escala, deixando rodadas com e sem modelo
    # incomparáveis entre si. Normalizados, os dois casos vivem em [0, 1].
    soma_pesos = sum(pesos.values())
    if soma_pesos > 0:
        pesos = {k: v / soma_pesos for k, v in pesos.items()}
    precisa_referencia_treino = args.peso_semelhanca_treino > 0
    fps_treino = carregar_fp_treino(
        Path(args.dataset) if args.dataset else (CONJUNTO_EMBUTIDO if precisa_referencia_treino else None),
        args.limite_referencia_treino, registrar,
    ) if (precisa_referencia_treino or args.dataset) else []
    if fps_treino:
        registrar(f"Referência de semelhança: {len(fps_treino)} moléculas de treino.")

    parent_fp = AllChem.GetMorganFingerprintAsBitVect(parent_mol, 2, nBits=1024)

    # P(ativa) de todos os candidatos E da molécula de partida, numa chamada
    # só. A da partida é a referência que transforma a probabilidade do
    # candidato em "melhorou ou não".
    lista_smi = list(candidatos.keys())
    p_partida = probabilidades_ativas(qsar, [parent_smiles_canon], args.nucleos)[0]
    if p_partida is not None:
        registrar(f"P(ativa) da molécula de partida: {p_partida:.4f}")
    if qsar is not None:
        registrar(f"Predizendo atividade de {len(lista_smi)} candidatos ...")
    ps = probabilidades_ativas(qsar, lista_smi, args.nucleos)
    p_por_smi = dict(zip(lista_smi, ps))
    rel_por_smi = dict(zip(lista_smi, postos_de_atividade(ps)))

    avaliados = [
        {"origem": origem[smi],
         **avaliar_candidato(mol, parent_mol, parent_fp, fps_treino, pesos,
                             p_por_smi.get(smi), p_partida,
                             rel_por_smi.get(smi))}
        for smi, mol in candidatos.items()
    ]

    if args.max_logp is not None:
        antes = len(avaliados)
        avaliados = [d for d in avaliados if d.get("logp") is not None
                     and d["logp"] <= args.max_logp]
        logp_partida = gerador_rl.indice_farmacocinetico(parent_mol)[1]["logp"]
        registrar(f"--max-logp {args.max_logp}: {len(avaliados)} de {antes} "
                  f"candidatos sobraram (a molécula de partida tem logP "
                  f"{logp_partida}).")
        if not avaliados:
            registrar("Nenhum candidato abaixo desse logP. Se a molécula de partida "
                      "já passa do limite, qualquer decoração passa também: suba o "
                      "limite ou tire o filtro.")
            sys.exit(1)

    if args.min_delta_ativa is not None:
        antes = len(avaliados)
        avaliados = [d for d in avaliados
                     if d["delta_p_ativa"] is not None
                     and d["delta_p_ativa"] >= args.min_delta_ativa]
        registrar(f"--min-delta-ativa {args.min_delta_ativa}: {len(avaliados)} de "
                  f"{antes} candidatos sobraram.")
        if not avaliados:
            registrar("Nenhum derivado superou a molécula de partida nesse limiar. "
                      "Baixe o limiar, amplie a enumeração (--profundidade-enumeracao 2) "
                      "ou aceite que esta molécula de partida já está no topo do que o "
                      "modelo enxerga.")
            sys.exit(1)

    avaliados.sort(key=lambda d: d["pontuacao_final"], reverse=True)
    finais = avaliados[:args.n_finais]

    # -----------------------------------------------------------------
    # 4) Relatório: CSV completo, destaque do melhor, imagem dos top N
    # -----------------------------------------------------------------
    caminho_csv = pasta_saida / "derivados_gerados.csv"
    campos = ["origem", "smiles", "pontuacao_final", "p_ativa", "delta_p_ativa",
             "atividade_relativa",
             "indice_farmacocinetico", "similaridade_partida", "semelhanca_treino",
             "qed", "violacoes_lipinski", "tpsa", "rotacionaveis", "logp",
             "massa_molecular"]
    with open(caminho_csv, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(avaliados)
    registrar(f"CSV com os {len(avaliados)} candidatos avaliados: {caminho_csv}")

    melhor = finais[0]
    linha_ativa = ""
    if melhor.get("p_ativa") is not None:
        linha_ativa = (f"\n  P(ativa)={melhor['p_ativa']}"
                       + (f" (partida={p_partida:.4f}, "
                          f"delta={melhor['delta_p_ativa']:+.4f})"
                          if p_partida is not None else ""))
    registrar(
        f"Melhor derivado: {melhor['smiles']}"
        f"{linha_ativa}\n"
        f"  pontuação final={melhor['pontuacao_final']} "
        f"(farmacocinética={melhor['indice_farmacocinetico']}, "
        f"semelhança à partida={melhor['similaridade_partida']}, "
        f"origem={melhor['origem']})"
    )

    if qsar is not None:
        n_melhoraram = sum(1 for d in avaliados
                           if d["delta_p_ativa"] is not None and d["delta_p_ativa"] > 0)
        registrar(f"{n_melhoraram} de {len(avaliados)} candidatos têm P(ativa) acima "
                  "da molécula de partida.")
        registrar(
            "Leitura obrigatória deste número: P(ativa) vem de um modelo treinado em "
            "HTS de ponto único, e no conjunto de Leishmania as ativas são, em média, "
            "mais lipofílicas e mais promíscuas (hERG, CYP2D6, P-gp) que as inativas. "
            "Empurrar a decoração para P(ativa) alto empurra junto nessa direção — por "
            "isso o índice farmacocinético continua na pontuação, e por isso a coluna "
            "logp do CSV merece ser olhada antes de escolher o que sintetizar."
        )

    try:
        from rdkit.Chem import Draw
        # Legendas sem acento: a fonte padrão do desenhador do RDKit não
        # renderiza "ã"/"ç" direito (saem como espaço em branco), e isto é
        # só o rótulo da imagem — o relatório em si (CSV, console) continua
        # em português correto.
        rotulo_origem = {"enumeração": "enumeracao", "RL": "RL", "enumeração + RL": "enumeracao+RL"}
        mols_imagem = [parent_mol] + [Chem.MolFromSmiles(d["smiles"]) for d in finais]
        legenda_partida = "molecula de partida"
        if p_partida is not None:
            legenda_partida += f" P(ativa)={p_partida:.2f}"
        legendas = [legenda_partida] + [
            f"#{i+1} pont.={d['pontuacao_final']:.2f}"
            + (f" P(ativa)={d['p_ativa']:.2f}" if d.get("p_ativa") is not None else "")
            + f" ({rotulo_origem.get(d['origem'], d['origem'])})"
            for i, d in enumerate(finais)
        ]
        img = Draw.MolsToGridImage(
            mols_imagem, molsPerRow=4, subImgSize=(260, 220),
            legends=legendas, returnPNG=False,
        )
        caminho_img = pasta_saida / "derivados_top.png"
        img.save(caminho_img)
        registrar(f"Imagem com a molécula de partida e os {len(finais)} melhores: {caminho_img}")
    except Exception as exc:  # noqa: BLE001
        registrar(f"Não foi possível desenhar a grade de imagens: {exc}")

    # ----- prancha com TODOS os derivados -------------------------------
    paginas_prancha: List[Path] = []
    if not args.sem_prancha_completa:
        registrar(f"Desenhando a prancha com todos os {len(avaliados)} derivados ...")
        try:
            paginas_prancha = prancha_de_todos(
                avaliados, parent_mol, parent_smiles_canon, p_partida,
                pasta_saida / "prancha_completa", args.por_linha, args.por_pagina,
                args.lado_estrutura, registrar)
        except Exception as exc:  # noqa: BLE001
            registrar(f"Não foi possível montar a prancha completa: "
                      f"{type(exc).__name__}: {exc}")

    manifesto = {
        "criado_em": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "prancha_completa": [str(c) for c in paginas_prancha],
        "experimental": True,
        "molecula_de_partida": parent_smiles_canon,
        "pesos_pontuacao": pesos,
        "n_candidatos_enumeracao": len(candidatos_enum),
        "n_candidatos_rl": len(candidatos_rl),
        "n_candidatos_unicos": len(candidatos),
        "qsar_modelo": (qsar or {}).get("nome"),
        "qsar_metricas": (qsar or {}).get("metricas"),
        "p_ativa_molecula_de_partida": p_partida,
        "n_candidatos_acima_da_partida": (
            sum(1 for d in avaliados if d["delta_p_ativa"] is not None
                and d["delta_p_ativa"] > 0) if qsar is not None else None),
        "n_substituintes_na_biblioteca": len(SUBSTITUINTES),
        "max_logp": args.max_logp,
        "min_delta_ativa": args.min_delta_ativa,
        "profundidade_enumeracao": args.profundidade_enumeracao,
        "referencia_treino_usada": bool(fps_treino),
        "n_moleculas_referencia_treino": len(fps_treino),
        "top": finais,
    }
    (pasta_saida / "manifesto.json").write_text(
        json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8")
    registrar(f"Manifesto gravado em {pasta_saida / 'manifesto.json'}")
    registrar("Pronto.")


if __name__ == "__main__":
    main()
