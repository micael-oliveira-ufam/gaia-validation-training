#!/usr/bin/env python3
"""
tools/verificar_estereoquimica.py
=================================

Verificação REPRODUTÍVEL de como o gerador de derivados trata isomeria. Não
treina nada e não usa rede; roda em segundos e imprime (e grava em JSON) uma
tabela que qualquer pessoa pode reconferir:

  1. COBERTURA DO VOCABULÁRIO. Cada molécula do painel cabe no vocabulário
     antigo (só os caracteres do HTS) e no novo (gramática completa de SMILES)?
  2. PRESERVAÇÃO NA VIA DE REGRAS/FRAGMENTOS. Os derivados mantêm a
     estereoquímica da partida? Medido com e sem ``useChirality``, e com um
     CONTROLE NEGATIVO (o espelho da partida, ou o isômero Z, deve dar 0).
  3. PRESERVAÇÃO NA VIA RL. Ramos de teste colados em todos os pontos de
     inserção; mesma contagem. Inclui o caso em que o candidato é o
     ENANTIÔMERO da partida: tem de ser recusado.
  4. AUMENTO ESTEREOQUÍMICO. Quantos SMILES extras ele produz no banco de HTS.

Uso:
    python tools/verificar_estereoquimica.py [--hts data/qsar/leishmania_major_hts.csv.gz]
                                             [--saida estereoquimica.json]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "backend"))

from rdkit import Chem, RDLogger  # noqa: E402
RDLogger.DisableLog("rdApp.*")
import logging  # noqa: E402
logging.disable(logging.CRITICAL)

from app.api import generative as G  # noqa: E402
from app.core import gerador_lm  # noqa: E402

# Painel: SMILES isoméricos de domínio público (PubChem). O que se testa é o
# tratamento da isomeria, não a identidade de cada composto.
PAINEL = {
    "lupeol": "CC(=C)[C@@H]1CC[C@]2([C@H]1[C@H]3CC[C@@H]4[C@]5(CC[C@@H](C([C@@H]5CC[C@]4([C@@]3(CC2)C)C)(C)C)O)C)C",
    "colesterol": "C[C@H](CCCC(C)C)[C@H]1CC[C@@H]2[C@@]1(CC[C@H]3[C@H]2CC=C4[C@@]3(CC[C@@H](C4)O)C)C",
    "quinina": "COC1=CC2=C(C=CN=C2C=C1)[C@H]([C@@H]3C[C@@H]4CCN3C[C@@H]4C=C)O",
    "morfina": "CN1CC[C@]23[C@@H]4[C@H]1CC5=C2C(=C(C=C5)O)O[C@H]3[C@H](C=C4)O",
    "artemisinina": "C[C@@H]1CC[C@H]2[C@H](C(=O)O[C@H]3[C@@]24[C@H]1CC[C@](O3)(OO4)C)C",
    "S-ibuprofeno": "CC(C)Cc1ccc(cc1)[C@H](C)C(=O)O",
    "E-estilbeno": "C1=CC=C(C=C1)/C=C/C2=CC=CC=C2",
    "Z-estilbeno": "C1=CC=C(C=C1)/C=C\\C2=CC=CC=C2",
    "betaína (carga)": "C[N+](C)(C)CC(=O)[O-]",
    "acetato de sódio (sal)": "CC(=O)[O-].[Na+]",
    "ácido acético-13C (isótopo)": "[13CH3]C(=O)O",
    "ciclodecano (anel %10)": "C%10CCCCCCCCC%10",
}


def espelho(smi: str) -> str:
    """Inverte todos os centros tetraédricos (gera o enantiômero)."""
    return smi.replace("@@", "!").replace("@", "@@").replace("!", "@")


def controle(nome: str, smi: str) -> "Chem.Mol | None":
    if "estilbeno" in nome:  # inverte UMA das barras: troca E por Z
        i = smi.rfind("/")
        j = smi.rfind("\\")
        k = max(i, j)
        troca = "\\" if smi[k] == "/" else "/"
        return Chem.MolFromSmiles(smi[:k] + troca + smi[k + 1:])
    if "@" in smi:
        return Chem.MolFromSmiles(espelho(smi))
    return None


def n_estereo(m) -> int:
    """Centros tetraédricos definidos + duplas E/Z definidas."""
    duplas = sum(1 for b in m.GetBonds()
                 if b.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ))
    return duplas + len(Chem.FindMolChiralCenters(m, includeUnassigned=False))


def n_indefinidos(m) -> int:
    """Centros tetraédricos possíveis SEM configuração definida."""
    return sum(1 for _, t in Chem.FindMolChiralCenters(m, includeUnassigned=True,
                                                         useLegacyImplementation=False) if t == "?")


def cabe_isomerico(m, vocab) -> bool:
    """A molécula, escrita COM estereoquímica (aromática ou Kekulé), cabe no vocabulário?"""
    variantes = [Chem.MolToSmiles(m)]
    try:
        k = Chem.Mol(m)
        Chem.Kekulize(k, clearAromaticFlags=True)
        variantes.append(Chem.MolToSmiles(k, kekuleSmiles=True))
    except Exception:  # noqa: BLE001
        pass
    return any(all(c in vocab.stoi for c in v) for v in variantes)


def vocabularios(caminho_hts: Path):
    abrir = gzip.open if str(caminho_hts).endswith(".gz") else open
    with abrir(caminho_hts, "rt", encoding="utf-8") as f:
        ativos = [r["SMILES"] for r in csv.DictReader(f) if r["ativo"] == "1"]
    return ativos, gerador_lm.Vocabulario.a_partir_de(ativos, completo=False), \
        gerador_lm.Vocabulario.a_partir_de(ativos, completo=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hts", type=Path, default=RAIZ / "data" / "qsar" / "leishmania_major_hts.csv.gz")
    ap.add_argument("--saida", type=Path, default=Path("estereoquimica.json"))
    ap.add_argument("--semente", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.semente)

    ativos, v_antigo, v_novo = vocabularios(args.hts)
    linhas = []
    for nome, smi in PAINEL.items():
        m = Chem.MolFromSmiles(smi)
        assert m is not None, nome
        ctrl = controle(nome, smi)
        # --- 1. vocabulário
        cabe_antigo = cabe_isomerico(m, v_antigo)
        cabe_novo = cabe_isomerico(m, v_novo)
        # --- 2. regras
        cands = G.generate_candidates(m, G.get_modification_atom_list(m, []), 300, G.SUBSTITUENTS_SIMPLE)
        reg = {
            "candidatos": len(cands),
            "contem_partida_plano": sum(c.HasSubstructMatch(m) for c in cands),
            "contem_partida_quiral": sum(c.HasSubstructMatch(m, useChirality=True) for c in cands),
            "controle_quiral": (sum(c.HasSubstructMatch(ctrl, useChirality=True) for c in cands) if ctrl is not None else None),
            "controle_plano": (sum(c.HasSubstructMatch(ctrl) for c in cands) if ctrl is not None else None),
            # derivados cujo substituinte CRIOU um estereocentro/dupla sem configuração
            "com_centro_novo_indefinido": sum(
                1 for c in cands if n_indefinidos(c) > n_indefinidos(m)),
        }
        # --- 3. RL (ramos colados em todos os pontos de inserção)
        ramos = ["(C)", "(F)", "(CC)", "(O)", "(N)", "(Cl)", "(C=O)", "(OC)"]
        tot = aceitos = 0
        for p in G._pontos_de_insercao(smi):
            for r in ramos:
                mm = Chem.MolFromSmiles(smi[:p] + r + smi[p:])
                if mm is None:
                    continue
                tot += 1
                aceitos += bool(G.preserva_estrutura_de_partida(m, mm))
        rl = {"candidatos_validos": tot, "aceitos": aceitos}
        # candidato = ENANTIÔMERO da partida com um ramo: tem de ser recusado
        if ctrl is not None:
            p = G._pontos_de_insercao(Chem.MolToSmiles(ctrl))[0]
            s_ctrl = Chem.MolToSmiles(ctrl)
            mm = Chem.MolFromSmiles(s_ctrl[:p] + "(C)" + s_ctrl[p:])
            rl["enantiomero_ou_Z_aceito"] = bool(G.preserva_estrutura_de_partida(m, mm)) if mm is not None else None
            # o critério ANTERIOR à 3.46.0 (subestrutura sem quiralidade) aceitaria?
            rl["criterio_antigo_aceitaria"] = bool(mm.HasSubstructMatch(m)) if mm is not None else None
        linhas.append({
            "molecula": nome, "estereo_elementos": n_estereo(m),
            "cabe_vocabulario_antigo": bool(cabe_antigo), "cabe_vocabulario_novo": bool(cabe_novo),
            "regras": reg, "rl": rl,
        })

    # --- 4. aumento
    extras = gerador_lm.aumentar_com_estereoquimica(ativos, 0.5, 42, registrar=lambda *_: None)
    saida = {
        "vocabulario": {"simbolos_antigo": len(v_antigo), "simbolos_novo": len(v_novo)},
        "painel": linhas,
        "aumento": {"ativas": len(ativos), "fracao": 0.5, "smiles_extras": len(extras),
                    "proporcao_do_treino": round(len(extras) / (len(ativos) + len(extras)), 4)},
    }
    args.saida.write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Vocabulário: {len(v_antigo)} símbolos (antigo) -> {len(v_novo)} (novo)\n")
    print(f"{'molécula':<30}{'#est':>5} {'voc.antigo':>11} {'voc.novo':>9} "
          f"{'regras plano/quiral/ctrl':>26} {'RL aceitos':>12} {'RL enantiômero':>15}")
    for l in linhas:
        r = l["regras"]
        ctrl = "-" if r["controle_quiral"] is None else r["controle_quiral"]
        print(f"{l['molecula']:<30}{l['estereo_elementos']:>5} "
              f"{'cabe' if l['cabe_vocabulario_antigo'] else 'NÃO':>11} "
              f"{'cabe' if l['cabe_vocabulario_novo'] else 'NÃO':>9} "
              f"{r['contem_partida_plano']:>8}/{r['contem_partida_quiral']}/{ctrl:<6}"
              f"{l['rl']['aceitos']:>8}/{l['rl']['candidatos_validos']:<4}"
              f"{('aceito' if l['rl'].get('enantiomero_ou_Z_aceito') else 'recusado') if 'enantiomero_ou_Z_aceito' in l['rl'] else '-':>10}")
    a = saida["aumento"]
    print(f"\nAumento: {a['smiles_extras']} SMILES extras sobre {a['ativas']} ativas "
          f"({a['proporcao_do_treino']:.1%} do treino).")
    print(f"Detalhes em {args.saida}")


if __name__ == "__main__":
    main()
