"""Figura de diagnóstico por tamanho molecular, igual para todos os receptores.

Por que existe: o Spearman global do substituto de afinidade esconde como o erro
depende do tamanho da molécula. No 9N67 (caixa de 12 Å) moléculas grandes
frequentemente não acomodam no sítio e o Vina devolve energia positiva (descartada
no treino); o modelo só vê quem coube. Esta figura mostra, para os quatro
receptores e com a mesma escala: (1) fração de energias positivas por faixa de
átomos pesados, (2) Spearman previsto×Vina dentro de cada faixa, (3) RMSE.

Uso: python tools/figuras_afinidade_tamanho.py --oof-dir <pasta com
resultados_afinidade_<REC>/afinidade_oof.csv.gz> --saida docs/validacao_afinidade
Precisa de matplotlib, scipy, pandas (fora do ambiente `afinidade`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RECEPTORES = ["5USF", "2WUU", "9N67", "4JZX"]
FAIXAS = [0, 15, 20, 25, 30, 35, 60]
ROTULOS = ["≤15", "16–20", "21–25", "26–30", "31–35", ">35"]
# Paleta segura para daltonismo (Okabe-Ito).
CORES = {"5USF": "#0072B2", "2WUU": "#009E73", "9N67": "#D55E00", "4JZX": "#CC79A7"}
MARCAS = {"5USF": "o", "2WUU": "s", "9N67": "^", "4JZX": "D"}
MIN_N_FAIXA = 30  # abaixo disso o Spearman da faixa não é informativo


def estatisticas(raiz: Path, oof_dir: Path, rec: str) -> dict | None:
    from scipy.stats import spearmanr

    tabela = raiz / "data" / "qsar" / f"afinidade_{rec}.csv.gz"
    oof = oof_dir / f"resultados_afinidade_{rec}" / "afinidade_oof.csv.gz"
    if not tabela.exists() or not oof.exists():
        return None
    t = pd.read_csv(tabela)
    if "tem_docking" in t:
        t = t[t.tem_docking == 1]
    t = t.drop_duplicates("SMILES")
    t = t.assign(faixa=pd.cut(t.atomos_pesados, FAIXAS, labels=ROTULOS))
    taxa = t.groupby("faixa", observed=False).afinidade_valida.apply(lambda s: float((s == 0).mean()))
    v = t[t.afinidade_valida == 1]
    o = pd.read_csv(oof).merge(v[["SMILES", "afinidade_kcal_mol", "faixa"]], on="SMILES")
    rho, rmse, n = [], [], []
    for r in ROTULOS:
        g = o[o.faixa == r]
        n.append(int(len(g)))
        if len(g) < MIN_N_FAIXA:
            rho.append(np.nan)
            rmse.append(np.nan)
            continue
        rho.append(float(spearmanr(g.afinidade_prevista_oof, g.afinidade_kcal_mol)[0]))
        rmse.append(float(np.sqrt(((g.afinidade_prevista_oof - g.afinidade_kcal_mol) ** 2).mean())))
    return {"n_docados": int(len(t)), "positivos": int((t.afinidade_valida == 0).sum()),
            "taxa_positivo": [float(x) for x in taxa.reindex(ROTULOS).fillna(np.nan)],
            "rho": rho, "rmse": rmse, "n_validos": n}


def desenhar(dados: dict, destino: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, eixos = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    x = np.arange(len(ROTULOS))
    titulos = [("taxa_positivo", "Docking sem pose válida (energia positiva)", "fração por faixa"),
               ("rho", "Spearman previsto × Vina dentro da faixa", "Spearman (fora-da-dobra)"),
               ("rmse", "RMSE dentro da faixa", "RMSE (kcal/mol)")]
    for ax, (campo, titulo, rotulo_y) in zip(eixos, titulos):
        for rec in RECEPTORES:
            if rec in dados:
                ax.plot(x, dados[rec][campo], marker=MARCAS[rec], color=CORES[rec], lw=2, ms=7, label=rec)
        ax.set_xticks(x, ROTULOS)
        ax.set_xlabel("átomos pesados")
        ax.set_ylabel(rotulo_y)
        ax.set_title(titulo, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    eixos[0].set_ylim(0, 1)
    eixos[1].set_ylim(0.4, 1)
    eixos[0].legend(frameon=False)
    fig.suptitle("Diagnóstico por tamanho molecular: o Spearman global esconde a perda em moléculas grandes",
                 fontsize=13)
    fig.text(0.5, -0.03, "Previsão do que o AutoDock Vina daria; validação interna agrupada por arcabouço. "
             "Energias positivas são excluídas do treino; as caixas de docking diferem por receptor.",
             ha="center", fontsize=8.5, color="#555")
    fig.savefig(destino, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--oof-dir", required=True, type=Path)
    ap.add_argument("--saida", default="docs/validacao_afinidade", type=Path)
    ap.add_argument("--raiz", default=Path(__file__).resolve().parent.parent, type=Path)
    a = ap.parse_args()
    dados = {}
    for rec in RECEPTORES:
        e = estatisticas(a.raiz, a.oof_dir, rec)
        if e is None:
            print(f"[aviso] {rec}: tabela ou OOF ausente, receptor omitido.")
        else:
            dados[rec] = e
    a.saida.mkdir(parents=True, exist_ok=True)
    desenhar(dados, a.saida / "validacao_afinidade_por_tamanho.png")
    (a.saida / "validacao_afinidade_por_tamanho.json").write_text(
        json.dumps({"faixas": ROTULOS, "receptores": dados}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(a.saida / "validacao_afinidade_por_tamanho.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
