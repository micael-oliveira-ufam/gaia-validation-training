#!/usr/bin/env python3
"""
Minera a biblioteca de fragmentos da terceira abordagem de geração.

O que faz: decompõe por BRICS cada molécula do HTS de Leishmania major
(``data/qsar/leishmania_major_hts.csv.gz``, o MESMO conjunto usado pelo
Módulo 2 e pelo treino do gerador), separa os fragmentos de UM ponto de
ancoragem e conta em quantas moléculas ativas e em quantas inativas cada
fragmento aparece. O ranking final é por **enriquecimento**: a razão entre a
frequência nas ativas e a frequência nas inativas.

Por que enriquecimento e não frequência: benzeno aparece em 4259 ativas, e
também em dezenas de milhares de inativas — frequência alta sozinha só diz
que o fragmento é comum em química medicinal, não que ele tem a ver com
atividade. A razão entre as duas frequências é o que separa um fragmento
associado às ativas de um fragmento associado a "ser uma molécula".

O estimador é a razão de frequências com correção de Laplace (+1 no
numerador de cada lado), que evita divisão por zero e impede que um
fragmento visto em 1 ativa e 0 inativas apareça no topo. O corte mínimo de
ocorrências (``--minimo``) é o que de fato controla isso.

Limitação: o enriquecimento é associação, não causalidade, e é medido num
único ensaio (AID 1063). Um fragmento enriquecido pode estar enriquecido por
viés da quimioteca testada, não por farmacologia.

Saída: ``data/generative/fragmentos_ativos.json``, lido por
``backend/app/core/fragmentos_ativos.py``. O cálculo é feito aqui, uma vez,
e não durante uma requisição: a varredura leva dezenas de minutos.

Uso:
    python tools/minerar_fragmentos_ativos.py
    python tools/minerar_fragmentos_ativos.py --minimo 20 --maximo-fragmentos 400
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

RAIZ = Path(__file__).resolve().parents[1]
ENTRADA = RAIZ / "data" / "qsar" / "leishmania_major_hts.csv.gz"
SAIDA = RAIZ / "data" / "generative" / "fragmentos_ativos.json"

VERSAO_MINERACAO = "1.0.0"

# Tamanho do fragmento em átomos pesados. Abaixo de 2 é um metil ou um
# halogênio solto (já coberto pela biblioteca de substituintes da enumeração);
# acima de 12 o "substituinte" pesa mais que boa parte das moléculas-mãe e o
# derivado deixa de ser um derivado.
MIN_ATOMOS = 2
MAX_ATOMOS = 12


def _fragmentos_de_um_smiles(smiles: str) -> List[str]:
    """Fragmentos BRICS de uma molécula, só os de um ponto de ancoragem.

    Função de módulo (não aninhada) porque ProcessPoolExecutor precisa
    picklá-la.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import BRICS

    RDLogger.DisableLog("rdApp.*")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    try:
        pedacos = BRICS.BRICSDecompose(mol, returnMols=True)
    except Exception:  # noqa: BLE001
        return []

    saida = set()
    for frag in pedacos:
        ancoras = [a for a in frag.GetAtoms() if a.GetAtomicNum() == 0]
        if len(ancoras) != 1:
            continue           # dois pontos de corte = fragmento de miolo
        pesados = sum(1 for a in frag.GetAtoms() if a.GetAtomicNum() > 1)
        if not (MIN_ATOMOS <= pesados <= MAX_ATOMOS):
            continue
        try:
            saida.add(Chem.MolToSmiles(frag))
        except Exception:  # noqa: BLE001
            continue
    return sorted(saida)


def _processar_bloco(bloco: List[Tuple[str, bool]]) -> Tuple[Counter, Counter, int, int]:
    """Conta fragmentos de um bloco de moléculas, separando ativas de inativas."""
    cont_ativas: Counter = Counter()
    cont_inativas: Counter = Counter()
    n_ativas = n_inativas = 0
    for smiles, ativo in bloco:
        frags = _fragmentos_de_um_smiles(smiles)
        if not frags and smiles:
            # Molécula ilegível pelo RDKit não entra no denominador: contá-la
            # inflaria artificialmente o enriquecimento de todo mundo.
            from rdkit import Chem
            if Chem.MolFromSmiles(smiles) is None:
                continue
        if ativo:
            n_ativas += 1
            cont_ativas.update(frags)
        else:
            n_inativas += 1
            cont_inativas.update(frags)
    return cont_ativas, cont_inativas, n_ativas, n_inativas


def _ler_conjunto() -> List[Tuple[str, bool]]:
    if not ENTRADA.is_file():
        sys.exit(f"Conjunto não encontrado: {ENTRADA}")
    linhas: List[Tuple[str, bool]] = []
    with gzip.open(ENTRADA, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            smi = (row.get("SMILES") or "").strip()
            if smi:
                linhas.append((smi, (row.get("ativo") or "") == "1"))
    return linhas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minimo", type=int, default=25,
                    help="ocorrências mínimas entre as ativas (padrão: 25)")
    ap.add_argument("--maximo-fragmentos", type=int, default=300,
                    help="quantos fragmentos guardar, do mais enriquecido para "
                         "o menos (padrão: 300)")
    ap.add_argument("--processos", type=int, default=max(1, (os.cpu_count() or 2)),
                    help="processos paralelos (padrão: todos os núcleos)")
    ap.add_argument("--bloco", type=int, default=500,
                    help="moléculas por bloco enviado a cada processo")
    args = ap.parse_args()

    t0 = time.time()
    linhas = _ler_conjunto()
    print(f"Moléculas no conjunto: {len(linhas)}", flush=True)

    blocos = [linhas[i:i + args.bloco] for i in range(0, len(linhas), args.bloco)]
    cont_ativas: Counter = Counter()
    cont_inativas: Counter = Counter()
    n_ativas = n_inativas = 0

    with ProcessPoolExecutor(max_workers=args.processos) as pool:
        for i, (ca, ci, na, ni) in enumerate(pool.map(_processar_bloco, blocos), 1):
            cont_ativas.update(ca)
            cont_inativas.update(ci)
            n_ativas += na
            n_inativas += ni
            if i % 20 == 0 or i == len(blocos):
                print(f"  bloco {i}/{len(blocos)} "
                      f"({time.time() - t0:.0f} s, {len(cont_ativas)} fragmentos)",
                      flush=True)

    print(f"Ativas: {n_ativas} · Inativas: {n_inativas}", flush=True)

    def enriquecimento(frag: str) -> float:
        a = cont_ativas[frag]
        i = cont_inativas.get(frag, 0)
        return ((a + 1) / (n_ativas + 2)) / ((i + 1) / (n_inativas + 2))

    elegiveis = [f for f, c in cont_ativas.items() if c >= args.minimo]
    elegiveis.sort(key=enriquecimento, reverse=True)
    escolhidos = elegiveis[:args.maximo_fragmentos]

    biblioteca = [
        {
            "fragmento": f,
            "ocorrencias_ativas": cont_ativas[f],
            "ocorrencias_inativas": cont_inativas.get(f, 0),
            "enriquecimento": round(enriquecimento(f), 3),
        }
        for f in escolhidos
    ]

    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps({
        "versao_mineracao": VERSAO_MINERACAO,
        "conjunto": ENTRADA.name,
        "ensaio": "PubChem AID 1063 (Leishmania major)",
        "metodo": "Decomposição BRICS; ranking por razão de frequências "
                  "(ativas/inativas) com correção de Laplace",
        "referencia_brics": "Degen et al., ChemMedChem 3:1503, 2008",
        "moleculas_ativas": n_ativas,
        "moleculas_inativas": n_inativas,
        "ocorrencias_minimas": args.minimo,
        "atomos_pesados": [MIN_ATOMOS, MAX_ATOMOS],
        "fragmentos_distintos_avaliados": len(cont_ativas),
        "fragmentos": biblioteca,
        "ressalva": "Enriquecimento é associação estatística num único "
                    "ensaio, não causalidade nem farmacóforo validado.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nGravado: {SAIDA}  ({len(biblioteca)} fragmentos, "
          f"{time.time() - t0:.0f} s)")
    print("\nDez mais enriquecidos:")
    for item in biblioteca[:10]:
        print(f"  {item['enriquecimento']:>8.2f}  "
              f"ativas={item['ocorrencias_ativas']:<5} "
              f"inativas={item['ocorrencias_inativas']:<6} {item['fragmento']}")


if __name__ == "__main__":
    main()
