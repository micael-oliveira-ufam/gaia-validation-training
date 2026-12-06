"""
tools/preparar_leishmania_nn.py
===============================

Converte o "pacote Leishmania" (rede neural de duas cabeças + conjunto
ChEMBL fenotípico) nos arquivos que a plataforma lê em
``data/leishmania_nn/``. Roda uma vez, à mão; o servidor só LÊ o resultado.

    python tools/preparar_leishmania_nn.py PASTA_DO_PACOTE

Entrada (na pasta do pacote): ``leishmania_nn_model.pt``,
``leishmania_nn_oof_predictions.csv``, ``leishmania_chembl_curated.csv``,
``leishmania_nn_metrics.json``.

Saída (``data/leishmania_nn/``):

* ``modelo.pt``        só tensores (carrega com ``weights_only=True``: o
                       checkpoint original guardava arrays numpy em pickle, e
                       carregar pickle de arquivo é executar código dele);
* ``meta.json``        espécies, camadas, normalizador dos descritores,
                       limiar do pacote e métricas de validação do pacote;
* ``calibracao.json``  regressão isotônica do escore bruto -> frequência
                       observada de ativos, ajustada nas previsões FORA-DE-DOBRA
                       (``leishmania_nn_oof_predictions.csv``);
* ``referencia.npz``   impressões digitais empacotadas (2048 bits) dos 79.021
                       compostos de treino, rótulo e id ChEMBL, para o domínio
                       de aplicabilidade (vizinho mais próximo);
* ``referencia.csv.gz`` SMILES e rótulo na mesma ordem (só para mostrar o
                       vizinho).

PORQUÊ da calibração: a rede foi treinada com ``pos_weight`` (para os 2,9% de
ativos), o que infla a saída: escore 0,5 corresponde a ~4,5% de ativos reais
nos dados fora-de-dobra. Apresentar o escore bruto como "probabilidade" seria
enganar. Referência da regressão isotônica: Zadrozny & Elkan, KDD 2002.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
SAIDA = RAIZ / "data" / "leishmania_nn"
N_BITS = 2048


def main(pasta: Path) -> int:
    import torch
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score
    RDLogger.DisableLog("rdApp.*")

    SAIDA.mkdir(parents=True, exist_ok=True)

    # ---- modelo: só tensores + meta em JSON ------------------------------
    ck = torch.load(pasta / "leishmania_nn_model.pt", map_location="cpu", weights_only=False)
    torch.save({k: v.clone() for k, v in ck["state_dict"].items()}, SAIDA / "modelo.pt")
    metricas = json.loads((pasta / "leishmania_nn_metrics.json").read_text(encoding="utf-8"))
    meta = {
        "especies": list(ck["species"]), "hidden": list(ck["hidden"]),
        "n_fp": int(ck["n_fp"]), "n_desc": int(ck["n_desc"]),
        "desc_media": [float(x) for x in ck["desc_scaler_mean"]],
        "desc_escala": [float(x) for x in ck["desc_scaler_scale"]],
        "limiar_f1_pacote": float(ck["best_thr"]),
        "epocas_finais": int(ck["final_epochs"]),
        "validacao_do_pacote": metricas,
    }
    (SAIDA / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---- calibração: isotônica sobre as previsões fora-de-dobra ----------
    oof = pd.read_csv(pasta / "leishmania_nn_oof_predictions.csv",
                      usecols=["inchikey", "is_active", "pred_prob_active"])
    p, y = oof.pred_prob_active.to_numpy(float), oof.is_active.to_numpy(int)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0005, y_max=0.99).fit(p, y)
    # Honestidade da calibração: ajusta numa metade e mede na outra.
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(p)); a, b = idx[: len(p) // 2], idx[len(p) // 2:]
    iso_a = IsotonicRegression(out_of_bounds="clip", y_min=0.0005, y_max=0.99).fit(p[a], y[a])
    teste = {
        "brier_bruto": float(brier_score_loss(y[b], p[b])),
        "brier_calibrado": float(brier_score_loss(y[b], iso_a.predict(p[b]))),
        "brier_so_prevalencia": float(brier_score_loss(y[b], np.full(len(b), y[a].mean()))),
        "auc_bruto": float(roc_auc_score(y[b], p[b])),
        "auc_calibrado": float(roc_auc_score(y[b], iso_a.predict(p[b]))),
    }
    faixas = [0, .1, .3, .5, .7, .9, .97, .99, 1.0001]
    conf = pd.cut(p, faixas, right=False)
    tabela = [{"de": float(f.left), "ate": float(min(f.right, 1.0)), "n": int(g.shape[0]),
               "ativos_reais": float(g["y"].mean())}
              for f, g in pd.DataFrame({"f": conf, "y": y}).groupby("f", observed=True)]
    (SAIDA / "calibracao.json").write_text(json.dumps({
        "metodo": "regressão isotônica (Zadrozny & Elkan, KDD 2002) do escore bruto sobre a frequência "
                  "observada de ativos, nas previsões fora-de-dobra (CV agrupada por arcabouço)",
        "x": [float(v) for v in iso.X_thresholds_], "y": [float(v) for v in iso.y_thresholds_],
        "n": int(len(p)), "prevalencia": float(y.mean()),
        "teste_metade": teste, "tabela_confiabilidade": tabela,
        "ressalva": "Ajustada nas previsões fora-de-dobra de modelos treinados em 4/5 dos dados; o modelo "
                    "final (todos os dados, 6 épocas) pode ter calibração um pouco diferente. A frequência é a "
                    "do conjunto ChEMBL (2,9% de ativos), não a de uma biblioteca qualquer.",
    }, indent=1), encoding="utf-8")

    # ---- referência para o domínio de aplicabilidade ---------------------
    cur = pd.read_csv(pasta / "leishmania_chembl_curated.csv",
                      usecols=["smiles", "inchikey", "molecule_chembl_id", "is_active", "species"])
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)
    fps = np.zeros((len(cur), N_BITS // 8), dtype=np.uint8)
    for i, s in enumerate(cur.smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        fps[i] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8))
    np.savez_compressed(SAIDA / "referencia.npz", fps=fps,
                        ativo=cur.is_active.to_numpy(np.uint8),
                        chembl=cur.molecule_chembl_id.fillna("").to_numpy("U16"))
    cur[["smiles", "molecule_chembl_id", "is_active", "species"]].to_csv(
        SAIDA / "referencia.csv.gz", index=False, compression="gzip")
    print("gravado em", SAIDA, "| teste da calibração:", json.dumps(teste))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__); sys.exit(2)
    sys.exit(main(Path(sys.argv[1])))
