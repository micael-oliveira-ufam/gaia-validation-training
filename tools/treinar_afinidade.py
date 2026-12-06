#!/usr/bin/env python3
"""
tools/treinar_afinidade.py
==========================

Treina o MODELO SUBSTITUTO da afinidade de docking (AutoDock Vina) a partir da
tabela gerada por ``tools/preparar_afinidades.py``. Um treino por receptor:

* ``--receptor 5USF`` → tyrosyl-tRNA synthetase de *L. donovani*
* ``--receptor 2WUU`` → N-miristoiltransferase (NMT) de *L. donovani*
* ``--receptor 9N67`` → dihidroorotato desidrogenase (DHODH) de *L. braziliensis* (3.71.0)
* ``--receptor 4JZX`` → farnesil pirofosfato sintase (FPPS) de *L. major* (registrado na 3.91.0)

Cada receptor tem o seu próprio modelo, instalado em ``afinidade/<RECEPTOR>/``.
Nenhum modelo serve de substituto para o outro: a afinidade depende do sítio.

GPU PRIMEIRO. XGBoost roda com ``device="cuda"`` e a rede densa (PyTorch) na
placa quando ela de fato executa (``app.core.dispositivo``); sem GPU, cai para
a CPU com aviso. Ambiente próprio: ``envs/afinidade`` (ver
``tools/criar_ambientes.py``), para não brigar com as versões dos outros
treinadores.

Como é avaliado (honestidade metodológica)
------------------------------------------
* Validação cruzada AGRUPADA POR ARCABOUÇO de Bemis-Murcko: moléculas com o
  mesmo arcabouço nunca ficam em dobras diferentes. Com dobras aleatórias a
  métrica sai inflada por análogos quase idênticos.
* Uma linha de base que usa só propriedades globais (tamanho, logP, TPSA...)
  entra no painel. A afinidade do Vina cresce com o tamanho da molécula; se o
  modelo não superar essa linha, ele só aprendeu tamanho, e o relatório diz.
* Só entram no treino afinidades VÁLIDAS (negativas); positivas (a molécula
  "não coube") ficam de fora, e o relatório conta quantas.

Saídas (``--saida``, padrão ``resultados_afinidade_<RECEPTOR>``)
-----------------------------------------------------------------
* ``modelo/``            pasta do melhor modelo (meta.json + modelo.json|pt)
* ``afinidade_oof.csv.gz`` previsão fora-da-dobra de CADA molécula (chave: SMILES
  do HTS), usada pelo QSAR como característica sem vazamento
* ``relatorio_afinidade.json`` métricas por modelo, dispositivo, contagens

Uso
---
    python tools/treinar_afinidade.py --receptor 5USF --tabela data/qsar/afinidade_5USF.csv.gz --instalar
    python tools/treinar_afinidade.py --receptor 2WUU --tabela data/qsar/afinidade_2WUU.csv.gz --instalar
    python tools/treinar_afinidade.py --receptor 2WUU --tabela ... --max-moleculas 20000 --dispositivo cpu
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "backend"))

from app.core import afinidade as af  # noqa: E402
from app.core import dispositivo as disp  # noqa: E402

VERSAO_TREINO = "3.70.0"


def registrar(msg: str = "") -> None:
    print(msg, flush=True)


def _feat_bloco(bloco):
    X, idx = af.featurizar_smiles(bloco)
    return X, idx


def featurizar_paralelo(smiles, nucleos: int):
    """Featurização em paralelo (RDKit é CPU). Devolve (X, índices válidos)."""
    n = len(smiles)
    if nucleos <= 1 or n < 2000:
        return _feat_bloco(list(smiles))
    from multiprocessing import Pool
    tam = max(500, n // (nucleos * 8))
    blocos = [list(smiles[i:i + tam]) for i in range(0, n, tam)]
    with Pool(nucleos) as p:
        partes = p.map(_feat_bloco, blocos)
    Xs, idx, base = [], [], 0
    for (X, ix), b in zip(partes, blocos):
        Xs.append(X)
        idx += [base + i for i in ix]
        base += len(b)
    return np.vstack(Xs), idx


def arcaboucos(smiles) -> np.ndarray:
    """Rótulo inteiro do arcabouço de Bemis-Murcko (genérico quando acíclico → -1)."""
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit import Chem
    ids, tabela = [], {}
    for s in smiles:
        m = af._canonico_maior_fragmento(s)
        try:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m is not None else ""
        except Exception:  # noqa: BLE001
            sc = ""
        ids.append(tabela.setdefault(sc, len(tabela)))
    return np.asarray(ids)


def metricas(y, p) -> dict:
    from scipy.stats import pearsonr, spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    return {"spearman": float(spearmanr(y, p)[0]), "pearson": float(pearsonr(y, p)[0]),
            "rmse": rmse, "mae": float(np.mean(np.abs(y - p))),
            "r2": float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))}


# ---------------------------------------------------------------- modelos ---
def ajustar_xgboost(Xtr, ytr, Xva, dispositivo, semente, n_arvores):
    import xgboost as xgb
    kw = dict(n_estimators=n_arvores, learning_rate=0.08, max_depth=8, subsample=0.8,
              colsample_bytree=0.5, min_child_weight=3, tree_method="hist",
              random_state=semente, n_jobs=-1)
    try:
        m = xgb.XGBRegressor(device="cuda" if dispositivo == "cuda" else "cpu", **kw)
        m.fit(Xtr, ytr)
    except Exception as e:  # noqa: BLE001 — falha de CUDA no meio: refaz na CPU
        if dispositivo == "cuda" and disp.e_erro_de_cuda(e):
            registrar(f"   XGBoost na GPU falhou ({str(e)[:80]}); refazendo na CPU.")
            m = xgb.XGBRegressor(device="cpu", **kw)
            m.fit(Xtr, ytr)
        else:
            raise
    return m, m.predict(Xva)


def ajustar_mlp(Xtr, ytr, Xva, dispositivo, semente, epocas, ocultas=(512, 256), dropout=0.2):
    import torch
    torch.manual_seed(semente)
    media, dp = float(ytr.mean()), float(ytr.std() or 1.0)
    # Só os descritores globais são padronizados. Padronizar bits raros de
    # impressão digital (desvio ≈ 0) transforma uma molécula incomum em
    # entradas de dezenas de desvios e a previsão explode.
    mu, sd = np.zeros(Xtr.shape[1], np.float32), np.ones(Xtr.shape[1], np.float32)
    nd = len(af.NOMES_DESCRITORES)
    mu[-nd:], sd[-nd:] = Xtr[:, -nd:].mean(0), Xtr[:, -nd:].std(0) + 1e-6
    # A normalização das entradas vai junto do modelo (campos em meta.json).
    mlp = af.MLPAfinidade(Xtr.shape[1], ocultas, dropout)
    rede = mlp.rede.to(dispositivo)
    otim = torch.optim.AdamW(rede.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(otim, T_max=epocas)
    # Normalização POR LOTE. Antes havia uma cópia normalizada da matriz inteira
    # (~1,3 GB por dobra, somada à cópia da dobra e ao modelo XGBoost anterior), e o
    # processo era morto por falta de memória (OOM, código 137) com 7 GB. Aqui só o
    # lote corrente é convertido; o resultado numérico é o mesmo.
    yt = torch.as_tensor((ytr - media) / dp, dtype=torch.float32, device=dispositivo)
    mu_t = torch.as_tensor(mu, device=dispositivo)
    sd_t = torch.as_tensor(sd, device=dispositivo)

    def _lote(matriz, idx):
        xb = torch.as_tensor(matriz[idx], dtype=torch.float32, device=dispositivo)
        return (xb - mu_t) / sd_t

    n = len(ytr)
    g = torch.Generator(device="cpu").manual_seed(semente)
    for ep in range(epocas):
        rede.train()
        perm = torch.randperm(n, generator=g).numpy()
        for i in range(0, n, 512):
            b = perm[i:i + 512]
            saida = rede(_lote(Xtr, b)).squeeze(1)
            perda = torch.nn.functional.smooth_l1_loss(saida, yt[torch.as_tensor(b, device=dispositivo)])
            otim.zero_grad()
            perda.backward()
            otim.step()
        sched.step()
    rede.eval()
    with torch.no_grad():
        pv = np.concatenate([
            rede(_lote(Xva, np.arange(i, min(i + 8192, len(Xva))))).squeeze(1).float().cpu().numpy()
            for i in range(0, len(Xva), 8192)]) * dp + media
    estado = {"rede": rede, "media": media, "dp": dp, "mu": mu, "sd": sd,
              "ocultas": list(ocultas), "dropout": dropout}
    return estado, pv


def exportar_xgboost(modelo, pasta: Path, meta: dict) -> None:
    pasta.mkdir(parents=True, exist_ok=True)
    modelo.save_model(str(pasta / "modelo.json"))
    meta = dict(meta, tipo="xgboost")
    (pasta / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def exportar_mlp(estado, pasta: Path, meta: dict) -> None:
    """A normalização das entradas é incorporada à 1ª camada: pesos' = W/sd, b' = b − W·(mu/sd).
    Assim o arquivo carrega sem nenhum código auxiliar."""
    import torch
    pasta.mkdir(parents=True, exist_ok=True)
    rede = estado["rede"].cpu()
    sd = torch.as_tensor(estado["sd"], dtype=torch.float32)
    mu = torch.as_tensor(estado["mu"], dtype=torch.float32)
    primeira = rede[0]
    with torch.no_grad():
        b_novo = primeira.bias - (primeira.weight * (mu / sd)).sum(1)
        primeira.weight.div_(sd)
        primeira.bias.copy_(b_novo)
    torch.save(rede.state_dict(), pasta / "modelo.pt")
    meta = dict(meta, tipo="mlp", n_entrada=int(primeira.in_features), ocultas=estado["ocultas"],
                dropout=estado["dropout"], alvo_media=estado["media"], alvo_dp=estado["dp"])
    (pasta / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def ler_argumentos():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--receptor", choices=sorted(af.RECEPTORES_SUPORTADOS), default="5USF",
                   help="Receptor do docking desta tabela (5USF, 2WUU, 9N67 ou 4JZX). Define o alvo, a pasta de "
                        "instalação e o rótulo do modelo.")
    p.add_argument("--tabela", type=Path, required=True,
                   help="CSV da tools/preparar_afinidades.py (afinidade_<RECEPTOR>.csv.gz).")
    p.add_argument("--saida", type=Path, default=None,
                   help="Pasta de saída (padrão: resultados_afinidade_<RECEPTOR>).")
    p.add_argument("--dobras", type=int, default=5)
    p.add_argument("--semente", type=int, default=42)
    p.add_argument("--max-moleculas", type=int, default=0, help="Amostra para teste rápido (0 = tudo).")
    p.add_argument("--dispositivo", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--nucleos", type=int, default=0, help="Núcleos da featurização (0 = todos).")
    p.add_argument("--arvores", type=int, default=600, help="Árvores do XGBoost.")
    p.add_argument("--epocas", type=int, default=40, help="Épocas da rede densa.")
    p.add_argument("--instalar", action="store_true",
                   help="Copia o modelo para a pasta de modelos da plataforma "
                        "(data/generative_rl/afinidade), onde a interface web o encontra.")
    p.add_argument("--sem-mlp", action="store_true")
    p.add_argument("--sem-xgboost", action="store_true")
    return p.parse_args()


def main() -> int:
    a = ler_argumentos()
    t0 = time.time()
    import os
    nuc = a.nucleos or os.cpu_count() or 1
    dev = disp.resolver_dispositivo(a.dispositivo, registrar)
    registrar("=" * 70)
    alvo = af.RECEPTORES_SUPORTADOS[a.receptor]
    if a.saida is None:
        a.saida = Path(f"resultados_afinidade_{a.receptor}")
    registrar(f"Substituto da afinidade de docking — {a.receptor}: {alvo}  v{VERSAO_TREINO}")
    registrar(f"Dispositivo: {disp.descrever(dev)} | núcleos de CPU: {nuc}")
    registrar("=" * 70)

    df = pd.read_csv(a.tabela, low_memory=False)
    total = len(df)
    df = df[(df["afinidade_valida"] == 1)].dropna(subset=["afinidade_kcal_mol"]).reset_index(drop=True)
    registrar(f"{total:,} linhas; {len(df):,} com afinidade válida (negativa) entram no treino.")
    if a.max_moleculas and a.max_moleculas < len(df):
        df = df.sample(a.max_moleculas, random_state=a.semente).reset_index(drop=True)
        registrar(f"Amostra de {len(df):,} (--max-moleculas).")

    registrar("Featurizando (Morgan contagem + descritores)…")
    X, idx = featurizar_paralelo(df["SMILES"].tolist(), nuc)
    df = df.iloc[idx].reset_index(drop=True)
    y = df["afinidade_kcal_mol"].to_numpy(float)
    registrar(f"   X = {X.shape}, {len(df):,} moléculas.")
    grupos = arcaboucos(df["SMILES"].tolist())
    registrar(f"   {grupos.max() + 1:,} arcabouços distintos.")

    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    n_desc = len(af.NOMES_DESCRITORES)
    cv = list(GroupKFold(n_splits=a.dobras).split(X, y, grupos))

    painel = {"Linha de base (só propriedades globais)": "base"}
    if not a.sem_xgboost:
        painel["XGBoost"] = "xgb"
    if not a.sem_mlp:
        try:
            import torch  # noqa: F401
            painel["Rede densa (PyTorch)"] = "mlp"
        except ImportError:
            registrar("AVISO: PyTorch ausente neste ambiente; a rede densa foi pulada.")

    oof, resultados = {}, {}
    for nome, tipo in painel.items():
        registrar(f"\n── {nome} ──")
        p_oof = np.zeros(len(y))
        for k, (tr, va) in enumerate(cv, 1):
            t1 = time.time()
            if tipo == "base":
                mu, sd = X[tr, -n_desc:].mean(0), X[tr, -n_desc:].std(0) + 1e-6
                m = Ridge(alpha=1.0).fit((X[tr, -n_desc:] - mu) / sd, y[tr])
                p_oof[va] = m.predict((X[va, -n_desc:] - mu) / sd)
            elif tipo == "xgb":
                _, p_oof[va] = ajustar_xgboost(X[tr], y[tr], X[va], dev, a.semente, a.arvores)
            else:
                _, p_oof[va] = ajustar_mlp(X[tr], y[tr], X[va], dev, a.semente, a.epocas)
            registrar(f"   dobra {k}/{a.dobras}: Spearman {metricas(y[va], p_oof[va])['spearman']:.3f} "
                      f"({time.time() - t1:.0f}s)")
        oof[nome] = p_oof
        resultados[nome] = metricas(y, p_oof)
        registrar("   " + " | ".join(f"{k} {v:.3f}" for k, v in resultados[nome].items()))

    candidatos = {n: r for n, r in resultados.items() if painel[n] != "base"}
    if not candidatos:
        registrar("Nenhum modelo além da linha de base foi treinado; nada a exportar.")
        return 1
    melhor = max(candidatos, key=lambda n: candidatos[n]["spearman"])
    base_sp = resultados["Linha de base (só propriedades globais)"]["spearman"]
    ganho = resultados[melhor]["spearman"] - base_sp
    registrar(f"\nMelhor: {melhor} (Spearman {resultados[melhor]['spearman']:.3f}; "
              f"ganho sobre a linha de base {ganho:+.3f}).")
    aviso_tamanho = None
    if ganho < 0.05:
        aviso_tamanho = ("O modelo quase não supera a linha de base de propriedades globais: "
                         "ele aprendeu sobretudo tamanho/propriedades, não complementaridade com o sítio.")
        registrar("AVISO: " + aviso_tamanho)

    # --- ajuste final em tudo e exportação ----------------------------------
    registrar("Ajustando o melhor modelo em todos os dados e exportando…")
    meta = {"alvo": alvo, "receptor": a.receptor,
            "programa_docking": "AutoDock Vina", "unidade": "kcal/mol (mais negativo = melhor)",
            "versao_treino": VERSAO_TREINO, "n_moleculas": int(len(y)),
            "enzima": alvo,
            "aliases": af.ALIASES_POR_RECEPTOR[a.receptor],
            "n_bits": af.N_BITS, "raio": af.RAIO, "descritores": af.NOMES_DESCRITORES,
            "metricas_cv_arcabouco": resultados[melhor], "linha_de_base": resultados["Linha de base (só propriedades globais)"]}
    pasta_modelo = a.saida / "modelo"
    a.saida.mkdir(parents=True, exist_ok=True)
    if painel[melhor] == "xgb":
        m, _ = ajustar_xgboost(X, y, X[:2], dev, a.semente, a.arvores)
        exportar_xgboost(m, pasta_modelo, meta)
    else:
        est, _ = ajustar_mlp(X, y, X[:2], dev, a.semente, a.epocas)
        exportar_mlp(est, pasta_modelo, meta)

    # confere que o arquivo exportado reproduz o modelo (round-trip)
    sub = df["SMILES"].head(200).tolist()
    prev = af.AfinidadePrevista.carregar(pasta_modelo, "cpu").prever(sub)
    ok = [v for v in prev if v is not None]
    registrar(f"   round-trip: {len(ok)}/200 previsões; média {np.mean(ok):.2f} kcal/mol.")

    if a.instalar:
        import shutil
        from app.core import gerador_lm
        destino = af.pasta_substituto(gerador_lm.PASTA_MODELOS, a.receptor)
        if destino.exists():
            shutil.rmtree(destino)
        shutil.copytree(pasta_modelo, destino)
        registrar(f"   instalado na plataforma: {destino}")
    pd.DataFrame({"SMILES": df["SMILES"], "afinidade_prevista_oof": oof[melhor]}) \
        .to_csv(a.saida / "afinidade_oof.csv.gz", index=False)
    rel = {"versao": VERSAO_TREINO, "dispositivo": dev, "melhor": melhor, "metricas": resultados,
           "aviso": aviso_tamanho, "moleculas_treino": int(len(y)), "linhas_tabela": int(total),
           "dobras": a.dobras, "validacao": "GroupKFold por arcabouço de Bemis-Murcko",
           "segundos": round(time.time() - t0, 1),
           "ressalva": "Previsão do que o AutoDock Vina daria, não afinidade experimental."}
    (a.saida / "relatorio_afinidade.json").write_text(json.dumps(rel, indent=2, ensure_ascii=False))
    registrar(f"\nConcluído em {rel['segundos'] / 60:.1f} min. Saída: {a.saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
