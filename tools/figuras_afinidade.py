#!/usr/bin/env python3
"""
tools/figuras_afinidade.py
==========================

Figuras de validação do substituto de afinidade de docking, UM PAINEL IGUAL PARA CADA RECEPTOR:
(1) previsão fora-da-dobra × energia do Vina (densidade hexagonal), (2) distribuição da energia
observada e da prevista, (3) resíduo (previsto − Vina) por faixa de energia observada.

De onde vêm os números: da previsão fora-da-dobra (``afinidade_oof.csv.gz``) que o treinador grava,
unida pelo SMILES à tabela de afinidades (``data/qsar/afinidade_<RECEPTOR>.csv.gz``, só linhas válidas).
Nada é recalculado por um modelo: o Spearman do cabeçalho de cada painel é o das previsões gravadas e
tem de coincidir com o do ``meta.json`` (o script avisa se divergir mais de 0,002).

Receptor sem tabela ou sem previsão fora-da-dobra (hoje o 9N67: o repositório só tem o modelo) NÃO é
omitido em silêncio: o painel aparece com o aviso de dados indisponíveis.

Limitação que vale para todas as figuras: a previsão é do que o Vina daria (não afinidade
experimental) e a validação é interna, agrupada por arcabouço de Bemis-Murcko, sem conjunto externo.

Requer matplotlib e scipy (matplotlib não está em envs/afinidade: pip install matplotlib).

Uso:
    python tools/figuras_afinidade.py --oof-dir <pasta com resultados_afinidade_<REC>/> --saida docs/validacao_afinidade
Cada ``<oof-dir>/resultados_afinidade_<REC>/afinidade_oof.csv.gz`` é lido se existir.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RECEPTORES = ["5USF", "2WUU", "9N67", "4JZX"]
# Paleta de poucos tons, distinguível em daltonismo (Okabe & Ito, 2008): azul = Vina, laranja = previsto.
LIMITES = (-14.0, -2.0)
# Textos da figura por idioma (--lang pt|en). O padrão continua português.
TXT = {
    "pt": {"xvina": "Energia do Vina (kcal/mol)", "yoof": "Prevista fora-da-dobra (kcal/mol)", "fora": "{} fora da janela",
           "cb": "moléculas (log)", "x2": "Energia (kcal/mol)", "y2": "moléculas", "prev": "prevista", "dist": "Distribuição",
           "x3": "Energia do Vina (mediana do decil)", "y3": "previsto − Vina (kcal/mol)", "res": "Resíduo por decil (mediana e quartis)",
           "indisp": "dados indisponíveis: falta ", "so_modelo": "Só o modelo e as métricas existem (Spearman {:.3f}).", "e": " e ",
           "sup": "Substituto de afinidade de docking: validação cruzada agrupada por arcabouço (previsão fora-da-dobra)",
           "rod": "Previsão do que o AutoDock Vina daria, não afinidade experimental; validação interna, sem conjunto externo."},
    "en": {"xvina": "Vina energy (kcal/mol)", "yoof": "Out-of-fold prediction (kcal/mol)", "fora": "{} outside the window",
           "cb": "molecules (log)", "x2": "Energy (kcal/mol)", "y2": "molecules", "prev": "predicted", "dist": "Distribution",
           "x3": "Vina energy (decile median)", "y3": "predicted − Vina (kcal/mol)", "res": "Residual by decile (median and quartiles)",
           "indisp": "data unavailable: missing ", "so_modelo": "Only the model and its metrics exist (Spearman {:.3f}).", "e": " and ",
           "sup": "Docking-affinity surrogate: scaffold-grouped cross-validation (out-of-fold prediction)",
           "rod": "Prediction of what AutoDock Vina would give, not an experimental affinity; internal validation, no external set."},
}
COR_VINA, COR_PREV, COR_NEUTRA = "#0072B2", "#E69F00", "#555555"


def _ler(receptor: str, oof_dir: Path, T: dict):
    arq_oof = oof_dir / f"resultados_afinidade_{receptor}" / "afinidade_oof.csv.gz"
    arq_tab = RAIZ / "data" / "qsar" / f"afinidade_{receptor}.csv.gz"
    if not arq_oof.is_file() or not arq_tab.is_file():
        faltam = [a.name for a in (arq_oof, arq_tab) if not a.is_file()]
        return None, T["indisp"] + T["e"].join(faltam)
    tab = pd.read_csv(arq_tab)
    tab = tab[tab["afinidade_valida"] == 1].drop_duplicates("SMILES")[["SMILES", "afinidade_kcal_mol"]]
    oof = pd.read_csv(arq_oof)
    m = oof.merge(tab, on="SMILES").dropna()
    return m.rename(columns={"afinidade_kcal_mol": "vina", "afinidade_prevista_oof": "prev"}), None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--oof-dir", type=Path, required=True)
    ap.add_argument("--lang", choices=["pt", "en"], default="pt", help="idioma dos rótulos da figura")
    ap.add_argument("--saida", type=Path, default=RAIZ / "docs" / "validacao_afinidade")
    a = ap.parse_args()
    T = TXT[a.lang]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    a.saida.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, eixos = plt.subplots(len(RECEPTORES), 3, figsize=(13, 3.6 * len(RECEPTORES)), dpi=150, layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1]})
    resumo = {}
    for i, rec in enumerate(RECEPTORES):
        meta = json.loads((RAIZ / "data" / "generative_rl" / "afinidade" / rec / "meta.json").read_text(encoding="utf-8"))
        d, aviso = _ler(rec, a.oof_dir, T)
        ax1, ax2, ax3 = eixos[i]
        if d is None:
            for ax in eixos[i]:
                ax.axis("off")
            # Os avisos ficam fora do cálculo do layout: o texto largo do painel vazio alargava a coluna
            # inteira e abria um vazio nos painéis dos outros receptores.
            t1 = ax1.text(0, 0.6, f"{rec}: {aviso}", fontsize=11, color=COR_NEUTRA, transform=ax1.transAxes)
            t1.set_in_layout(False)
            t2 = ax1.text(0, 0.35, T["so_modelo"].format(meta["metricas_cv_arcabouco"]["spearman"]),
                          fontsize=9, color=COR_NEUTRA, transform=ax1.transAxes)
            t2.set_in_layout(False)
            resumo[rec] = {"disponivel": False, "motivo": aviso}
            continue
        rho = float(spearmanr(d.prev, d.vina)[0])
        rho_meta = meta["metricas_cv_arcabouco"]["spearman"]
        if abs(rho - rho_meta) > 0.002:
            print(f"AVISO {rec}: Spearman das previsões {rho:.4f} difere do meta.json {rho_meta:.4f}", file=sys.stderr)
        rmse = float(np.sqrt(np.mean((d.prev - d.vina) ** 2)))
        # Mesmos limites em todos os receptores para os painéis serem comparáveis a olho. Pontos fora
        # da janela não são apagados dos números (Spearman e RMSE usam todos); só ficam fora do desenho.
        lim = LIMITES
        fora = int(((d.vina < lim[0]) | (d.vina > lim[1]) | (d.prev < lim[0]) | (d.prev > lim[1])).sum())
        # Histograma 2D + pcolormesh em vez de hexbin: o hexbin travava o eixo em caixa quadrada e deixava
        # um vazio grande entre este gráfico e os outros. Mesma informação (contagem por célula, escala log).
        from matplotlib.colors import LogNorm
        h, xe, ye = np.histogram2d(d.vina, d.prev, bins=90, range=[lim, lim])
        hb = ax1.pcolormesh(xe, ye, np.where(h.T > 0, h.T, np.nan), cmap="Blues", norm=LogNorm(vmin=1, vmax=max(h.max(), 10)))
        ax1.plot(lim, lim, color=COR_NEUTRA, lw=1, ls="--")
        ax1.set(xlim=lim, ylim=lim, xlabel=T["xvina"], ylabel=T["yoof"])
        ax1.text(0.02, 0.97, T["fora"].format(fora) if fora else "", transform=ax1.transAxes, va="top", fontsize=8, color=COR_NEUTRA)
        ax1.set_title(f"{rec}: n = {len(d):,}".replace(",", "." if a.lang == "pt" else ",") + f"; Spearman {rho:.3f}; RMSE {rmse:.2f}", loc="left", fontsize=10)
        # A barra de cores vai dentro do eixo: com ax=ax1 o matplotlib a deixava longe do gráfico
        # (o hexbin trava a caixa do eixo em proporção quadrada e sobra espaço na coluna).
        cax = ax1.inset_axes([0.93, 0.08, 0.025, 0.4])
        fig.colorbar(hb, cax=cax).set_label(T["cb"], fontsize=8)
        faixas = np.linspace(lim[0], lim[1], 60)
        ax2.hist(d.vina, bins=faixas, color=COR_VINA, alpha=0.55, label="Vina")
        ax2.hist(d.prev, bins=faixas, histtype="step", color=COR_PREV, lw=1.6, label=T["prev"])
        ax2.set(xlabel=T["x2"], ylabel=T["y2"])
        ax2.legend(frameon=False)
        ax2.set_title(T["dist"], loc="left", fontsize=10)
        # Resíduo por decil da energia observada: mostra o encolhimento para a média nas pontas.
        d = d.assign(faixa=pd.qcut(d.vina, 10, duplicates="drop"))
        # Laço explícito em vez de `groupby(...).apply(..., include_groups=False)`:
        # esse argumento só existe no pandas 2.2 em diante, e o requirements.txt
        # fixa `pandas>=2.0,<2.2` (teto que o admet-ai impõe). No ambiente
        # declarado do projeto a linha anterior era TypeError, e a figura não saía.
        g = pd.DataFrame([
            {"x": x.vina.median(),
             "med": (x.prev - x.vina).median(),
             "q1": (x.prev - x.vina).quantile(.25),
             "q3": (x.prev - x.vina).quantile(.75)}
            for _, x in d.groupby("faixa", observed=True)
        ])
        ax3.axhline(0, color=COR_NEUTRA, lw=1, ls="--")
        ax3.errorbar(g.x, g.med, yerr=[g.med - g.q1, g.q3 - g.med], fmt="o-", color=COR_VINA, capsize=2, lw=1.2, ms=4)
        ax3.set(xlabel=T["x3"], ylabel=T["y3"])
        ax3.set_title(T["res"], loc="left", fontsize=10)
        resumo[rec] = {"disponivel": True, "n": int(len(d)), "spearman_oof": round(rho, 4),
                       "spearman_meta": round(rho_meta, 4), "rmse_oof": round(rmse, 3)}
    fig.suptitle(T["sup"], fontsize=12)
    fig.supxlabel(T["rod"],
                fontsize=8, color=COR_NEUTRA)
    png = a.saida / "validacao_afinidade_painel.png"
    fig.savefig(png)
    (a.saida / "validacao_afinidade_resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    print(png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
