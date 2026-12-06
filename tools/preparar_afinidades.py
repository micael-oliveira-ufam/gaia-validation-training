#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/preparar_afinidades.py
============================

Consolida as planilhas de afinidade do docking molecular (AutoDock Vina) numa
única tabela, casada molécula a molécula com a base do HTS de *Leishmania*,
para que os treinadores da GAIA usem a afinidade como dado.

Alvo de docking atual: **tyrosyl-tRNA synthetase de *Leishmania donovani***
(PDB 5USF). É uma enzima só, por enquanto; a tabela de saída leva o código do
receptor em cada linha para o dia em que houver outras.

O que entra
-----------
Os arquivos ``afinidades_triagem_*.xlsx`` exportados pela plataforma, que
chegam em DOIS layouts:

* **Triagem** (uma aba, linha de cabeçalho + uma linha de comentário
  ``# triagem <id>`` com modo, proteína, sítio e caixa): colunas ``smiles``,
  ``smiles_canonico``, ``afinidade_kcal_mol``, ``n_poses``, ``estado``, e nas
  versões novas ``afinidade_valida``, ``atomos_pesados`` e eficiência do
  ligante.
* **Melhor pose** (aba ``Melhor pose`` e, ao lado, ``Todas as poses``): uma
  linha por ligante com ``Melhor afinidade (kcal/mol)``, número de poses e
  média das poses. A aba de poses NÃO é lida (cada ligante já vem resumido).

O que se decide, e por quê
--------------------------
* **Energia positiva é inválida.** No Vina, ΔG ≥ 0 significa que o ligante não
  encaixou; não é uma afinidade fraca. Essas linhas ficam na tabela com
  ``afinidade_valida = 0`` e NÃO entram como valor de treino.
* **A chave é o SMILES canônico do RDKit, neutralizado**, dos dois lados. O
  SMILES do HTS e o das planilhas diferem na forma (aromaticidade, ordem) e,
  nas planilhas "Melhor pose", no estado de protonação (o docking usa pH 7,4:
  [NH+], [O-]) e **sem sais/contraíons** (o HTS traz HCl, HBr como fragmentos;
  o docking usa só o maior fragmento), mas são a mesma molécula.
* **Duplicata** (mesma molécula docada mais de uma vez): fica o melhor
  resultado e o número de registros é guardado. Quantas houve é impresso.
* **Receptor ausente** (a planilha 20k–40k não traz o código): assume-se 5USF
  por ser o único alvo desta etapa, e a coluna ``receptor_assumido`` marca
  isso. Se não for verdade, a coluna permite separar essas linhas.
* O que não casa com o HTS é contado e listado no relatório; nada é inventado
  nem preenchido.

Como rodar
----------
    python tools/preparar_afinidades.py \\
        --hts data/qsar/leishmania_major_hts.csv.gz \\
        --xlsx afinidades_triagem_*.xlsx \\
        --saida data/qsar/afinidade_5USF.csv.gz

Ambiente: ``envs/dados`` (ver ``tools/criar_ambientes.py``).
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

RECEPTOR_PADRAO = "5USF"
ALVO_NOME = "tyrosyl-tRNA synthetase (Leishmania donovani)"
# Nome do alvo por código de receptor. 2WUU = N-miristoiltransferase (NMT) de
# L. donovani (ver backend/app/core/redocking.py, mesmo PDB).
ALVO_POR_RECEPTOR = {
    "5USF": ALVO_NOME,
    "2WUU": "N-miristoiltransferase (Leishmania donovani)",
    "9N67": "dihidroorotato desidrogenase (DHODH) de Leishmania braziliensis, em complexo com orotato",   # 3.93.0: faltava, o relatório usava só o código
    "4JZX": "farnesyl pyrophosphate synthase, FPPS (Leishmania major)",   # 3.91.0
}


# ---------------------------------------------------------------------
# Química
# ---------------------------------------------------------------------

def _canonico(smi: str) -> Tuple[Optional[str], Optional[int]]:
    """(SMILES canônico do maior fragmento, NEUTRALIZADO, e átomos pesados) ou (None, None).

    A neutralização é necessária porque o docking é feito com o ligante
    protonado em pH 7,4 e algumas planilhas ("Melhor pose") trazem o SMILES
    desse estado ([NH+], [O-]), enquanto o HTS traz a forma de entrada. É o
    MESMO composto; sem neutralizar, a junção perdia 7 % das moléculas.
    O Uncharger só move prótons (não muda esqueleto nem átomos pesados).
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None, None
        try:
            # Sal/contraíon fora: o docking usa o maior fragmento (o HTS traz
            # HCl, HBr etc. como fragmentos separados).
            m = rdMolStandardize.LargestFragmentChooser().choose(m)
            m = rdMolStandardize.Uncharger().uncharge(m)
        except Exception:  # noqa: BLE001
            pass
        return Chem.MolToSmiles(m), m.GetNumHeavyAtoms()
    except Exception:  # noqa: BLE001
        return None, None


def canonizar(lista: List[str], nucleos: int) -> List[Tuple[Optional[str], Optional[int]]]:
    if nucleos > 1 and len(lista) > 2000:
        with Pool(nucleos) as p:
            return p.map(_canonico, lista, chunksize=2000)
    return [_canonico(s) for s in lista]


# ---------------------------------------------------------------------
# Leitura das planilhas
# ---------------------------------------------------------------------

def _num(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def ler_csv(caminho: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Lê UM CSV de triagem exportado pela plataforma (layout "triagem", em CSV).

    Por que existe: a triagem do 2WUU saiu em CSV, com o mesmo cabeçalho do
    layout "triagem" das planilhas. A linha ``# triagem <id>`` (a 2ª do arquivo)
    é pulada e guardada como proveniência. Linhas com ``estado`` diferente de
    ``pronto`` NÃO são afinidade: ``esperando`` = o docking não terminou (a
    célula de afinidade está vazia) e ``erro`` = a entrada foi recusada. Elas
    são contadas por tipo e nunca viram valor de treino.
    """
    from collections import Counter
    with open(caminho, encoding="utf-8-sig") as f:
        f.readline()
        segunda = f.readline()
    tem_comentario = segunda.startswith("#")
    t = pd.read_csv(caminho, dtype=str, keep_default_na=False, encoding="utf-8-sig",
                    skiprows=[1] if tem_comentario else None, low_memory=False)
    linhas = t.to_dict("records")
    info: Dict[str, Any] = {"arquivo": caminho.name, "abas": None, "layout": "triagem_csv",
                            "comentario": [segunda.strip()] if tem_comentario else None}
    info["estados"] = dict(Counter((r.get("estado") or "pronto").strip() for r in linhas))
    out: List[Dict[str, Any]] = []
    descartadas = {"sem_smiles": 0, "sem_afinidade": 0, "estado_nao_pronto": 0}
    for r in linhas:
        smi = (r.get("smiles") or "").strip()
        if not smi:
            descartadas["sem_smiles"] += 1
            continue
        estado = (r.get("estado") or "pronto").strip()
        if estado != "pronto":
            descartadas["estado_nao_pronto"] += 1
            continue
        aff = _num(r.get("afinidade_kcal_mol"))
        if aff is None:
            descartadas["sem_afinidade"] += 1
            continue
        alvo = (r.get("alvo_docking") or "").strip()
        rec = alvo.split("_")[0] if alvo else None
        out.append({
            "smiles_planilha": smi, "afinidade": aff,
            "n_poses": _num(r.get("n_poses")), "media_poses": None,
            "receptor": rec or RECEPTOR_PADRAO,
            "receptor_assumido": 0 if rec else 1,
            "ligante_id": alvo or str(r.get("indice") or ""),
        })
    info["linhas_lidas"] = len(out)
    info["descartadas"] = descartadas
    df = pd.DataFrame(out)
    df["arquivo_origem"] = caminho.name
    return df, info


def ler_planilha(caminho: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Lê UMA planilha (qualquer dos dois layouts) e devolve linhas padronizadas.

    Colunas: smiles_planilha, afinidade, n_poses, media_poses, receptor,
    receptor_assumido, ligante_id. Mais um dicionário de proveniência.
    """
    import openpyxl

    wb = openpyxl.load_workbook(caminho, read_only=True, data_only=True)
    info: Dict[str, Any] = {"arquivo": caminho.name, "abas": wb.sheetnames}
    nome_aba = "Melhor pose" if "Melhor pose" in wb.sheetnames else wb.sheetnames[0]
    ws = wb[nome_aba]
    linhas = ws.iter_rows(values_only=True)
    cab = [str(c).strip() if c is not None else "" for c in next(linhas)]
    idx = {c: i for i, c in enumerate(cab)}
    out: List[Dict[str, Any]] = []
    descartadas = {"sem_smiles": 0, "sem_afinidade": 0, "estado_nao_pronto": 0}
    comentario = None

    if "Melhor afinidade (kcal/mol)" in idx:  # layout "Melhor pose"
        info["layout"] = "melhor_pose"
        for r in linhas:
            smi = r[idx["SMILES"]]
            aff = _num(r[idx["Melhor afinidade (kcal/mol)"]])
            if not smi:
                descartadas["sem_smiles"] += 1
                continue
            if aff is None:
                descartadas["sem_afinidade"] += 1
                continue
            rec = r[idx["Receptor"]] if "Receptor" in idx else None
            out.append({
                "smiles_planilha": str(smi), "afinidade": aff,
                "n_poses": _num(r[idx["Nº de poses"]]) if "Nº de poses" in idx else None,
                "media_poses": _num(r[idx["Média das poses (kcal/mol)"]]) if "Média das poses (kcal/mol)" in idx else None,
                "receptor": str(rec) if rec else RECEPTOR_PADRAO,
                "receptor_assumido": 0 if rec else 1,
                "ligante_id": str(r[idx["ID"]]),
            })
    elif "afinidade_kcal_mol" in idx:  # layout "triagem"
        info["layout"] = "triagem"
        for r in linhas:
            primeiro = r[0]
            if isinstance(primeiro, str) and primeiro.startswith("#"):
                comentario = [str(c) for c in r if c is not None]
                continue
            smi = r[idx["smiles"]]
            if not smi:
                descartadas["sem_smiles"] += 1
                continue
            estado = r[idx["estado"]] if "estado" in idx else "pronto"
            if estado not in (None, "pronto"):
                descartadas["estado_nao_pronto"] += 1
                continue
            aff = _num(r[idx["afinidade_kcal_mol"]])
            if aff is None:
                descartadas["sem_afinidade"] += 1
                continue
            alvo = r[idx["alvo_docking"]] if "alvo_docking" in idx else None
            rec = str(alvo).split("_")[0] if alvo else None
            out.append({
                "smiles_planilha": str(smi), "afinidade": aff,
                "n_poses": _num(r[idx["n_poses"]]) if "n_poses" in idx else None,
                "media_poses": None,
                "receptor": rec or RECEPTOR_PADRAO,
                "receptor_assumido": 0 if rec else 1,
                "ligante_id": str(alvo) if alvo else str(r[idx["indice"]]),
            })
    else:
        raise SystemExit(f"{caminho.name}: layout não reconhecido (colunas: {cab})")

    wb.close()
    info["comentario"] = comentario
    info["linhas_lidas"] = len(out)
    info["descartadas"] = descartadas
    df = pd.DataFrame(out)
    df["arquivo_origem"] = caminho.name
    return df, info


# ---------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hts", type=Path, required=True, help="CSV(.gz) do HTS com coluna SMILES.")
    p.add_argument("--xlsx", "--planilhas", dest="xlsx", nargs="+", required=True,
                   help="Planilhas .xlsx ou CSVs de triagem (aceita curingas; CSV é lido por ler_csv).")
    p.add_argument("--saida", type=Path, default=Path("data/qsar/afinidade_5USF.csv.gz"))
    p.add_argument("--nucleos", type=int, default=0, help="Processos para canonizar (0 = todos).")
    args = p.parse_args()

    import os
    nucleos = args.nucleos or (os.cpu_count() or 1)
    arquivos: List[Path] = []
    for padrao in args.xlsx:
        arquivos += [Path(x) for x in sorted(glob.glob(padrao))] or [Path(padrao)]
    arquivos = [a for a in arquivos if a.is_file()]
    if not arquivos:
        print("Nenhuma planilha encontrada.", file=sys.stderr)
        return 1

    # 1) planilhas
    partes, provas = [], []
    for a in arquivos:
        df, info = ler_csv(a) if a.suffix.lower() == ".csv" else ler_planilha(a)
        print(f"  {a.name}: layout {info['layout']}, {len(df):,} ligantes com afinidade; "
              f"descartadas {info['descartadas']}", flush=True)
        partes.append(df)
        provas.append(info)
    dock = pd.concat(partes, ignore_index=True)
    print(f"Total lido: {len(dock):,} linhas.", flush=True)

    # 2) canonização (planilhas e HTS)
    print("Canonizando SMILES das planilhas…", flush=True)
    c = canonizar(dock["smiles_planilha"].tolist(), nucleos)
    dock["smiles_canonico"] = [x[0] for x in c]
    dock["atomos_pesados"] = [x[1] for x in c]
    n_ruim = int(dock["smiles_canonico"].isna().sum())
    dock = dock[dock["smiles_canonico"].notna()].copy()

    hts = pd.read_csv(args.hts)
    print(f"Canonizando SMILES do HTS ({len(hts):,})…", flush=True)
    ch = canonizar(hts["SMILES"].astype(str).tolist(), nucleos)
    hts["smiles_canonico"] = [x[0] for x in ch]
    n_hts_ruim = int(hts["smiles_canonico"].isna().sum())

    # 3) duplicatas dentro das planilhas: fica a melhor afinidade
    bruto = len(dock)
    dock["n_registros"] = dock.groupby("smiles_canonico")["afinidade"].transform("size")
    dock = (dock.sort_values("afinidade")
                .drop_duplicates("smiles_canonico", keep="first")
                .reset_index(drop=True))
    n_dup = bruto - len(dock)

    # 4) validade da afinidade e eficiência do ligante
    dock["afinidade_valida"] = (dock["afinidade"] < 0).astype(int)
    dock["eficiencia_ligante"] = np.where(
        (dock["afinidade_valida"] == 1) & (dock["atomos_pesados"] > 0),
        -dock["afinidade"] / dock["atomos_pesados"], np.nan)

    # 5) junção com o HTS
    # Duas linhas do HTS que viram o mesmo composto-pai (sal diferente) recebem
    # o MESMO resultado de docking; nenhuma linha do HTS é descartada.
    n_hts_dup = int(hts["smiles_canonico"].duplicated(keep=False).sum())
    hts_chave = hts
    cols = ["afinidade", "afinidade_valida", "atomos_pesados", "eficiencia_ligante", "n_poses",
            "media_poses", "receptor", "receptor_assumido", "n_registros", "arquivo_origem"]
    junto = hts_chave.merge(dock[["smiles_canonico"] + cols], on="smiles_canonico", how="left")
    junto = junto.rename(columns={"afinidade": "afinidade_kcal_mol"})
    junto["tem_docking"] = junto["afinidade_kcal_mol"].notna().astype(int)
    casadas = int(junto["tem_docking"].sum())
    nao_casam = dock[~dock["smiles_canonico"].isin(set(hts["smiles_canonico"].dropna()))]

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    junto.to_csv(args.saida, index=False, float_format="%.4f")

    # 6) relatório
    val = junto[(junto["tem_docking"] == 1) & (junto["afinidade_valida"] == 1)]["afinidade_kcal_mol"]
    receptor = str(dock["receptor"].mode()[0]) if len(dock) else RECEPTOR_PADRAO
    rel = {
        "alvo": ALVO_POR_RECEPTOR.get(receptor, receptor), "receptor": receptor,
        "planilhas": provas,
        "linhas_lidas_total": int(bruto + n_ruim),
        "smiles_invalidos_planilhas": n_ruim,
        "smiles_invalidos_hts": n_hts_ruim,
        "duplicatas_removidas_nas_planilhas": int(n_dup),
        "hts_moleculas": int(len(hts)),
        "hts_linhas_com_composto_pai_repetido": n_hts_dup,
        "moleculas_com_docking": casadas,
        "fracao_do_hts_com_docking": round(casadas / len(hts), 4),
        "docking_sem_par_no_hts": int(len(nao_casam)),
        "afinidade_positiva_invalida": int((dock["afinidade_valida"] == 0).sum()),
        "receptor_assumido_linhas": int(junto["receptor_assumido"].fillna(0).sum()),
        "afinidade_valida_resumo": {
            "n": int(len(val)), "media": round(float(val.mean()), 3), "dp": round(float(val.std()), 3),
            "min": float(val.min()), "p05": round(float(val.quantile(.05)), 3),
            "mediana": round(float(val.median()), 3), "p95": round(float(val.quantile(.95)), 3),
            "max": float(val.max()),
        },
        "ativos_hts_com_docking": int(junto.loc[junto["tem_docking"] == 1, "ativo"].sum()),
        "prevalencia_ativos_entre_docados": round(float(junto.loc[junto["tem_docking"] == 1, "ativo"].mean()), 4),
        "prevalencia_ativos_hts": round(float(hts["ativo"].mean()), 4),
    }
    (args.saida.parent / (args.saida.name.split(".")[0] + "_relatorio.json")).write_text(
        json.dumps(rel, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({k: v for k, v in rel.items() if k != "planilhas"}, indent=2, ensure_ascii=False, default=str))
    print(f"\nTabela: {args.saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
