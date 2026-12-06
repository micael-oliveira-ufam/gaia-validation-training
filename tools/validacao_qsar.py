#!/usr/bin/env python3
"""
tools/validacao_qsar.py
=======================

Validação QSAR que responde às perguntas de uma banca, com números:

  1. A divisão aleatória superestima o desempenho? Compara, no MESMO conjunto
     e com o MESMO modelo, três esquemas de validação cruzada estratificada:
        * ``aleatoria``   : estratificada por classe (o esquema usual);
        * ``sem_duplicata``: aleatória, mas moléculas com o mesmo SMILES
                            canônico ficam todas na mesma dobra;
        * ``scaffold``    : agrupada pelo esqueleto de Bemis-Murcko, de modo que
                            nenhum esqueleto aparece ao mesmo tempo no treino
                            e no teste (StratifiedGroupKFold).
  2. O modelo agrega algo além de um critério trivial? Mede, nas mesmas dobras,
     as linhas de base: escores aleatórios, logP sozinho (sentido definido no
     TREINO de cada dobra), os seis descritores clássicos com o mesmo modelo e
     o conjunto completo de descritores.
  3. O resultado depende da semente? Repete com várias sementes e informa média,
     desvio e intervalo de confiança por bootstrap das probabilidades fora da
     dobra (out-of-fold).
  4. Há vazamento? Conta duplicatas por SMILES canônico (e se têm rótulos
     discordantes), a fração do teste cujo esqueleto aparece no treino em cada
     esquema, e a similaridade de Tanimoto do vizinho mais próximo (treino) por
     esquema.
  5. O rótulo e a prevalência estão declarados? O relatório abre com a contagem
     de ativas/inativas e a prevalência, que é o que dá sentido a qualquer métrica.

O que NÃO faz: não usa os atributos ADMET-AI (ver ``--ressalva`` no relatório): são
saídas de outros modelos, funções da mesma estrutura, e entram no QSAR principal
(tools/qsar_leishmania.py) mas não aqui, onde a pergunta é sobre o esquema de
divisão e sobre os critérios triviais com descritores estruturais.

Uso:
    python tools/validacao_qsar.py --hts leishmania_major_hts.csv \\
        --saida resultados_validacao --sementes 42 43 44

Saídas: ``validacao_qsar.json`` (tudo), ``validacao_qsar.csv`` (uma linha por
esquema × modelo × semente), ``validacao_qsar_resumo.csv`` (média e IC) e
``LEIA-ME.txt``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

ESQUEMAS = ("aleatoria", "sem_duplicata", "scaffold")
CLASSICOS = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors", "NumRotatableBonds"]


def registrar(msg: str = "") -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Estrutura: SMILES canônico e esqueleto
# ---------------------------------------------------------------------------
def _canonico_e_esqueleto(lote: Sequence[str]) -> List[tuple]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")
    saida = []
    for smi in lote:
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            saida.append(("", ""))
            continue
        try:
            can = Chem.MolToSmiles(mol, isomericSmiles=False)
            esq = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except Exception:  # noqa: BLE001
            can, esq = "", ""
        saida.append((can, esq))
    return saida


def canonicos_e_esqueletos(smiles: Sequence[str], n_jobs: int) -> pd.DataFrame:
    from joblib import Parallel, delayed
    lista = list(smiles)
    tam = max(2000, int(np.ceil(len(lista) / (max(1, n_jobs) * 4))))
    blocos = [lista[i:i + tam] for i in range(0, len(lista), tam)]
    partes = Parallel(n_jobs=n_jobs)(delayed(_canonico_e_esqueleto)(b) for b in blocos)
    plano = [x for p in partes for x in p]
    return pd.DataFrame(plano, columns=["canonico", "esqueleto"])


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def fator_enriquecimento(y: np.ndarray, p: np.ndarray, fracao: float) -> float:
    k = max(1, int(round(fracao * len(y))))
    topo = np.argsort(-p, kind="stable")[:k]
    taxa = y.mean()
    return float(y[topo].mean() / taxa) if taxa > 0 else float("nan")


def metricas(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "ef_1": fator_enriquecimento(y, p, 0.01),
        "ef_5": fator_enriquecimento(y, p, 0.05),
    }


def ic_bootstrap(y: np.ndarray, p: np.ndarray, n: int, semente: int) -> Dict[str, List[float]]:
    """IC 95% por bootstrap sobre as moléculas (probabilidades out-of-fold)."""
    rng = np.random.RandomState(semente)
    vals = {k: [] for k in ("pr_auc", "roc_auc", "ef_1", "ef_5")}
    N = len(y)
    for _ in range(n):
        i = rng.randint(0, N, N)
        if y[i].sum() == 0:
            continue
        m = metricas(y[i], p[i])
        for k, v in m.items():
            vals[k].append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in vals.items() if v}


# ---------------------------------------------------------------------------
# Divisões
# ---------------------------------------------------------------------------
def dobras(esquema: str, y: np.ndarray, grupos_dup: np.ndarray, grupos_esq: np.ndarray,
           k: int, semente: int):
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    X0 = np.zeros(len(y))
    if esquema == "aleatoria":
        return list(StratifiedKFold(k, shuffle=True, random_state=semente).split(X0, y))
    g = grupos_dup if esquema == "sem_duplicata" else grupos_esq
    return list(StratifiedGroupKFold(k, shuffle=True, random_state=semente).split(X0, y, g))


def diagnostico_vazamento(esquema: str, divisoes, esqueletos: np.ndarray,
                          canonicos: np.ndarray, fps_amostra, semente: int) -> Dict[str, Any]:
    """Quanto do teste "já foi visto" pelo treino, em cada esquema."""
    frac_esq, frac_dup = [], []
    for tr, te in divisoes:
        s_tr = set(esqueletos[tr])
        c_tr = set(canonicos[tr])
        frac_esq.append(float(np.mean([e in s_tr for e in esqueletos[te]])))
        frac_dup.append(float(np.mean([c in c_tr for c in canonicos[te]])))
    out = {"teste_com_esqueleto_no_treino": float(np.mean(frac_esq)),
           "teste_com_smiles_duplicado_no_treino": float(np.mean(frac_dup))}
    if fps_amostra is not None:
        out["tanimoto_vizinho_mais_proximo_mediana"] = tanimoto_vizinho(
            divisoes[0], fps_amostra, semente)
    return out


def tanimoto_vizinho(divisao, fps, semente: int, n_teste: int = 1500, n_treino: int = 30000) -> float:
    """Mediana da similaridade ao vizinho mais próximo no treino (amostras)."""
    from rdkit import DataStructs
    tr, te = divisao
    rng = np.random.RandomState(semente)
    te_s = rng.choice(te, min(n_teste, len(te)), replace=False)
    tr_s = rng.choice(tr, min(n_treino, len(tr)), replace=False)
    base = [fps[i] for i in tr_s if fps[i] is not None]
    mx = []
    for i in te_s:
        if fps[i] is None:
            continue
        mx.append(max(DataStructs.BulkTanimotoSimilarity(fps[i], base)))
    return float(np.median(mx)) if mx else float("nan")


# ---------------------------------------------------------------------------
# Modelos e linhas de base
# ---------------------------------------------------------------------------
def modelo_xgboost(semente: int, n_jobs: int, arvores: int, peso_pos: float):
    import xgboost as xgb
    return xgb.XGBClassifier(
        n_estimators=arvores, learning_rate=0.06, max_depth=7, subsample=0.85,
        colsample_bytree=0.75, min_child_weight=4, reg_lambda=1.5,
        eval_metric="aucpr", random_state=semente, n_jobs=n_jobs,
        tree_method="hist", scale_pos_weight=peso_pos)


def avaliar_esquema(esquema: str, divisoes, y: np.ndarray, X: np.ndarray, nomes: List[str],
                    semente: int, n_jobs: int, arvores: int) -> Dict[str, np.ndarray]:
    """Probabilidades out-of-fold de cada método neste esquema/semente."""
    idx = {n: i for i, n in enumerate(nomes)}
    col_logp = idx["MolLogP"]
    cols6 = [idx[c] for c in CLASSICOS]
    N = len(y)
    oof = {m: np.full(N, np.nan) for m in
           ("completo_29", "classicos_6", "logP_sozinho", "aleatorio")}
    rng = np.random.RandomState(semente)
    for f, (tr, te) in enumerate(divisoes, 1):
        peso = float((y[tr] == 0).sum() / max(1, (y[tr] == 1).sum()))
        t0 = time.time()
        m29 = modelo_xgboost(semente, n_jobs, arvores, peso).fit(X[tr], y[tr])
        oof["completo_29"][te] = m29.predict_proba(X[te])[:, 1]
        m6 = modelo_xgboost(semente, n_jobs, arvores, peso).fit(X[tr][:, cols6], y[tr])
        oof["classicos_6"][te] = m6.predict_proba(X[te][:, cols6])[:, 1]
        # logP sozinho: o SENTIDO (maior = ativa ou menor = ativa) vem do treino.
        from sklearn.metrics import roc_auc_score
        lp_tr = np.nan_to_num(X[tr][:, col_logp], nan=np.nanmedian(X[tr][:, col_logp]))
        sinal = 1.0 if roc_auc_score(y[tr], lp_tr) >= 0.5 else -1.0
        lp_te = np.nan_to_num(X[te][:, col_logp], nan=np.nanmedian(X[tr][:, col_logp]))
        oof["logP_sozinho"][te] = sinal * lp_te
        oof["aleatorio"][te] = rng.rand(len(te))
        registrar(f"      dobra {f}/{len(divisoes)} ({esquema}, semente {semente}): "
                  f"{time.time() - t0:.0f} s")
    return oof


# ---------------------------------------------------------------------------
def ler_argumentos() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hts", type=Path, required=True,
                   help="CSV com SMILES e coluna 'ativo' (0/1).")
    p.add_argument("--saida", type=Path, default=Path("resultados_validacao"))
    p.add_argument("--dobras", type=int, default=5)
    p.add_argument("--sementes", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--max-moleculas", type=int, default=0,
                   help="Subamostra estratificada (0 = tudo). Só para testes rápidos.")
    p.add_argument("--arvores", type=int, default=700,
                   help="Árvores do XGBoost (700 = configuração do QSAR principal).")
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--nucleos", type=int, default=0, help="0 = todos.")
    p.add_argument("--cache", type=Path, default=None,
                   help="Pasta para guardar descritores/esqueletos e reaproveitar.")
    return p.parse_args()


def main() -> None:
    a = ler_argumentos()
    import os
    n_jobs = a.nucleos if a.nucleos > 0 else (os.cpu_count() or 1)
    a.saida.mkdir(parents=True, exist_ok=True)

    registrar(f"Lendo {a.hts}")
    hts = pd.read_csv(a.hts)
    col_smi = "SMILES" if "SMILES" in hts.columns else hts.columns[0]
    col_y = "ativo" if "ativo" in hts.columns else hts.columns[1]
    hts = hts[[col_smi, col_y]].rename(columns={col_smi: "smiles", col_y: "ativo"})
    hts = hts.dropna().reset_index(drop=True)
    hts["ativo"] = hts["ativo"].astype(int)
    if a.max_moleculas and len(hts) > a.max_moleculas:
        from sklearn.model_selection import train_test_split
        _, ficam = train_test_split(np.arange(len(hts)), test_size=a.max_moleculas,
                                    stratify=hts["ativo"], random_state=1)
        hts = hts.iloc[np.sort(ficam)].reset_index(drop=True)
        registrar(f"   subamostra estratificada: {len(hts):,} moléculas")
    y = hts["ativo"].to_numpy()
    n_at = int(y.sum())

    relatorio: Dict[str, Any] = {
        "dados": {
            "arquivo": a.hts.name, "n": int(len(y)), "ativas": n_at,
            "inativas": int(len(y) - n_at), "prevalencia": n_at / len(y),
            "desempenho_do_classificador_trivial": {
                "acuracia_sempre_inativa": 1 - n_at / len(y),
                "pr_auc_por_acaso": n_at / len(y),
                "ef_maximo_1pct": min(1 / (n_at / len(y)), 100.0),
            },
        },
        "rotulo": ("Coluna 'ativo' do CSV, tal como veio do depósito. O critério que o "
                   "depósito usou para chamar uma molécula de ativa (limiar de inibição, "
                   "ponto único ou curva) NÃO é inferido aqui e precisa ser declarado a "
                   "partir da descrição do ensaio."),
        "sementes": a.sementes, "dobras": a.dobras, "arvores_xgboost": a.arvores,
        "ressalva_admet": ("Atributos ADMET-AI não são usados nesta validação: são saídas de "
                           "outros modelos, funções da mesma estrutura de onde saem os "
                           "descritores, e por isso não acrescentam informação independente "
                           "da estrutura."),
    }
    registrar(f"Moléculas: {len(y):,} | ativas {n_at:,} ({100 * n_at / len(y):.2f}%)")

    # --- estrutura -------------------------------------------------------
    cache = a.cache
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    f_desc = cache / f"desc_{len(y)}.npy" if cache else None
    f_est = cache / f"estrutura_{len(y)}.pkl" if cache else None

    if f_est and f_est.exists():
        est = pd.read_pickle(f_est)
        registrar("Esqueletos lidos do cache.")
    else:
        registrar("Calculando SMILES canônico e esqueleto de Murcko…")
        est = canonicos_e_esqueletos(hts["smiles"], n_jobs)
        if f_est:
            est.to_pickle(f_est)
    canonicos = est["canonico"].to_numpy()
    esqueletos = est["esqueleto"].to_numpy()
    invalidos = int((canonicos == "").sum())
    if invalidos:
        registrar(f"   {invalidos} SMILES inválidos: removidos")
        ok = canonicos != ""
        hts, est = hts[ok].reset_index(drop=True), est[ok].reset_index(drop=True)
        y = hts["ativo"].to_numpy()
        canonicos, esqueletos = est["canonico"].to_numpy(), est["esqueleto"].to_numpy()

    # duplicatas por SMILES canônico e rótulos discordantes
    df_c = pd.DataFrame({"c": canonicos, "y": y})
    g = df_c.groupby("c")["y"].agg(["size", "min", "max"])
    dup = g[g["size"] > 1]
    relatorio["duplicatas"] = {
        "smiles_canonicos_unicos": int(len(g)),
        "smiles_canonicos_repetidos": int(len(dup)),
        "linhas_em_repetidos": int(dup["size"].sum()),
        "grupos_com_rotulo_discordante": int((dup["min"] != dup["max"]).sum()),
    }
    esq_series = pd.Series(esqueletos)
    cont = esq_series.value_counts()
    relatorio["esqueletos"] = {
        "distintos": int(len(cont)),
        "maior_grupo": int(cont.iloc[0]),
        "maior_grupo_smiles": str(cont.index[0])[:120] or "(acíclicos)",
        "esqueletos_com_uma_molecula": int((cont == 1).sum()),
        "fracao_em_esqueleto_unico": float((cont == 1).sum() / len(y)),
    }
    registrar(f"   duplicatas: {relatorio['duplicatas']}")
    registrar(f"   esqueletos: {relatorio['esqueletos']}")

    grupos_dup = pd.factorize(canonicos)[0]
    grupos_esq = pd.factorize(esqueletos)[0]

    # --- descritores -----------------------------------------------------
    if f_desc and f_desc.exists():
        X = np.load(f_desc)
        registrar("Descritores lidos do cache.")
    else:
        import qsar_leishmania as q
        X, nomes_calc = q.descritores_estruturais(hts["smiles"], n_jobs=n_jobs, registrar=registrar)
        if f_desc:
            np.save(f_desc, X)
    import qsar_leishmania as q
    nomes = q.nomes_descritores()
    assert X.shape[1] == len(nomes)
    # moléculas sem descritor (NaN em todas as colunas) já foram filtradas acima
    relatorio["atributos"] = {"n": len(nomes), "nomes": nomes, "classicos": CLASSICOS}

    # impressões para a similaridade (amostra fixa)
    fps = None
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        RDLogger.DisableLog("rdApp.*")
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        fps = [None] * len(y)
        rng = np.random.RandomState(0)
        usar = rng.choice(len(y), min(len(y), 100000), replace=False)
        for i in usar:
            m = Chem.MolFromSmiles(hts["smiles"].iat[int(i)])
            if m is not None:
                fps[int(i)] = gen.GetFingerprint(m)
    except Exception as exc:  # noqa: BLE001
        registrar(f"   similaridade pulada: {exc}")

    # --- validação -------------------------------------------------------
    linhas: List[Dict[str, Any]] = []
    oof_guardado: Dict[str, Dict[str, np.ndarray]] = {}
    vazamento: Dict[str, Any] = {}
    t_ini = time.time()
    for semente in a.sementes:
        for esquema in ESQUEMAS:
            registrar(f"== semente {semente} | esquema {esquema}")
            div = dobras(esquema, y, grupos_dup, grupos_esq, a.dobras, semente)
            if semente == a.sementes[0]:
                # similaridade só entre os índices com impressão digital calculada
                div_fp = [(tr, te) for tr, te in div]
                vazamento[esquema] = diagnostico_vazamento(
                    esquema, div_fp, esqueletos, canonicos,
                    [f for f in fps] if fps is not None else None, semente)
                registrar(f"   vazamento ({esquema}): {vazamento[esquema]}")
            oof = avaliar_esquema(esquema, div, y, X, nomes, semente, n_jobs, a.arvores)
            for metodo, p in oof.items():
                m = metricas(y, p)
                m.update({"esquema": esquema, "metodo": metodo, "semente": semente})
                linhas.append(m)
            if semente == a.sementes[0]:
                oof_guardado[esquema] = oof
            registrar(f"   decorrido: {(time.time() - t_ini) / 60:.1f} min")
    relatorio["vazamento"] = vazamento

    tab = pd.DataFrame(linhas)
    tab.to_csv(a.saida / "validacao_qsar.csv", index=False)

    # --- resumo e IC por bootstrap (primeira semente) --------------------
    resumo = []
    for (esq, met), g in tab.groupby(["esquema", "metodo"]):
        linha = {"esquema": esq, "metodo": met, "n_sementes": int(len(g))}
        for k in ("pr_auc", "roc_auc", "ef_1", "ef_5"):
            linha[k + "_media"] = float(g[k].mean())
            linha[k + "_dp"] = float(g[k].std(ddof=1)) if len(g) > 1 else float("nan")
        ic = ic_bootstrap(y, oof_guardado[esq][met], a.bootstrap, a.sementes[0])
        for k, (lo, hi) in ic.items():
            linha[k + "_ic95_inf"], linha[k + "_ic95_sup"] = lo, hi
        resumo.append(linha)
    res = pd.DataFrame(resumo)
    res.to_csv(a.saida / "validacao_qsar_resumo.csv", index=False)
    relatorio["resumo"] = json.loads(res.to_json(orient="records"))
    with open(a.saida / "validacao_qsar.json", "w", encoding="utf-8") as f:
        json.dump(relatorio, f, ensure_ascii=False, indent=2)

    # --- leitura direta ---------------------------------------------------
    cols = ["esquema", "metodo", "pr_auc_media", "pr_auc_dp", "roc_auc_media", "ef_1_media", "ef_5_media"]
    registrar("\n" + res[cols].round(3).to_string(index=False))
    with open(a.saida / "LEIA-ME.txt", "w", encoding="utf-8") as f:
        f.write(__doc__ or "")
        f.write("\n\nPrevalência: %.4f (PR-AUC por acaso = prevalência)\n" % (n_at / len(y)))
        f.write(res[cols].round(3).to_string(index=False))
    registrar(f"\nTempo total: {(time.time() - t_ini) / 60:.1f} min. Saída em {a.saida}")


if __name__ == "__main__":
    main()
