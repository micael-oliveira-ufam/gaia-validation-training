"""
backend/app/core/gerador_rl.py
================================

Módulo 4 – Generativo: ajuste fino por reinforcement learning (RL) do
modelo de linguagem de ``app/core/gerador_lm.py``, na linha do REINVENT
(Olivecrona et al., 2017). O modelo pré-treinado nas moléculas ativas
(a "política inicial") gera lotes de SMILES; cada um recebe uma
recompensa escalar; e o REINFORCE ajusta os pesos para tornar mais
prováveis as sequências mais bem recompensadas.

A recompensa combina três sinais, cada um com o peso que diz que tem:

  - Validade química (RDKit consegue interpretar o SMILES). Zero se não.
  - Probabilidade de atividade prevista por um oráculo próprio, treinado
    aqui (``treinar_oraculo_atividade``): XGBoost (GPU ou CPU) ou floresta aleatória sobre
    impressões digitais de Morgan/ECFP4, com validação cruzada
    estratificada de 5 dobras, no MESMO conjunto de HTS usado para o
    pré-treino (ativos e inativos, desta vez).
  - Índice farmacocinético (``indice_farmacocinetico``): QED, Lipinski,
    TPSA, ligações rotacionáveis e logP, SEMPRE presente. Antes só o QED
    entrava; o índice completo vivia num segundo treinador experimental,
    que gravava numa pasta que a plataforma não lê. Os dois foram unidos
    para que todo modelo treinado seja o que a plataforma usa E tenha
    aprendido farmacocinética.

Sobre o oráculo, a mesma ressalva de ``app/core/qsar.py``, que usa o
mesmo banco de dados e a mesma técnica: rótulos de HTS de ponto único,
sem confirmação por dose-resposta, sem conjunto de teste externo, sem
domínio de aplicabilidade definido. Aqui o papel do oráculo é diferente,
não é para relatar a alguém quão bem a triagem discrimina atividade, é
para dar ao ajuste fino um sinal de recompensa direcional. E como
qualquer sinal de recompensa aprendido, ele pode ser enganado pelo
próprio gerador (reward hacking) se o ajuste fino rodar por época demais
sem verificação manual das moléculas geradas — é por isso que o script de
treino grava amostras geradas a cada época, não só a métrica agregada.

Módulo da arquitetura: Módulo 4 – Generativo
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import Descriptors, QED, rdMolDescriptors

from rdkit.Chem import Crippen

from app.core.dispositivo import resolver_dispositivo
from app.core.gerador_lm import TOKEN_BOS, TOKEN_EOS, TOKEN_PAD, Vocabulario, torch_ou_erro


# =============================================================================
# Oráculo de atividade (reward model)
# =============================================================================

def _n_jobs() -> int:
    """``n_jobs`` das contas paralelas: o limite de núcleos escolhido
    (``--nucleos``, ``GAIA_NUCLEOS`` ou a tela de Configurações), ou -1
    (todos) se ninguém limitou. Ver ``core/nucleos.py``."""
    from app.core import nucleos
    return nucleos.n_jobs()


def _impressao_digital(mol, n_bits: int = 1024):
    import numpy as np
    return np.array(
        list(rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=n_bits)),
        dtype=float,
    )


def treinar_oraculo_atividade(smiles_lista: List[str], rotulos: List[int],
                               n_dobras: int = 5, semente: int = 42,
                               registrar: Callable[[str], None] = print,
                               dispositivo: str = "auto",
                               algoritmo: str = "xgboost") -> Dict[str, Any]:
    """
    Oráculo de atividade sobre Morgan/ECFP4 (1024 bits), com validação
    cruzada estratificada. ``algoritmo`` escolhe o modelo:

    * ``"xgboost"`` (padrão): boosting que roda na GPU (``dispositivo="auto"``
      usa a placa quando ela executa e a CPU quando não). Foi o que tirou da CPU
      a etapa que mais demorava antes do ajuste fino.
    * ``"floresta"``: floresta aleatória do scikit-learn, só CPU, o modelo
      original do oráculo (Breiman, *Machine Learning*, 2001).

    Os dois dão métricas diferentes: AUC e AP não são comparáveis um a um
    entre algoritmos, e são medidos de novo a cada treino.

    Compensação de classe por ``scale_pos_weight`` (negativos/positivos), pelo
    mesmo motivo do ``class_weight="balanced"`` de antes: cerca de 9% de
    ativos, e sem isso o modelo aprenderia a responder sempre "inativo".
    Referência: Chen & Guestrin, *KDD*, 2016 (XGBoost).

    O modelo final é gravado com ``device="cpu"``: a recompensa o consulta
    molécula a molécula, e uma chamada de GPU por molécula custa mais que a
    conta; e o arquivo precisa abrir em máquina sem placa (a API).
    """
    import numpy as np
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score

    algoritmo = (algoritmo or "xgboost").lower()
    if algoritmo not in ("xgboost", "floresta"):
        raise ValueError("algoritmo do oráculo deve ser 'xgboost' ou 'floresta'.")
    # A floresta não usa GPU: não há o que provar nem avisar.
    dispositivo = "cpu" if algoritmo == "floresta" else resolver_dispositivo(dispositivo, registrar)

    moleculas = [Chem.MolFromSmiles(s) for s in smiles_lista]
    validos = [(m, y) for m, y in zip(moleculas, rotulos) if m is not None]
    X = np.array([_impressao_digital(m) for m, _ in validos])
    y = np.array([y for _, y in validos])

    peso = float((len(y) - y.sum()) / max(1, y.sum()))

    def novo_modelo():
        if algoritmo == "floresta":
            from sklearn.ensemble import RandomForestClassifier
            return RandomForestClassifier(
                n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                random_state=semente, n_jobs=_n_jobs())
        import xgboost as xgb
        return xgb.XGBClassifier(
            n_estimators=400, learning_rate=0.08, max_depth=6, subsample=0.8,
            colsample_bytree=0.5, min_child_weight=2, reg_lambda=1.0,
            scale_pos_weight=peso, tree_method="hist", device=dispositivo,
            eval_metric="aucpr", random_state=semente, n_jobs=1)

    cv = StratifiedKFold(n_splits=n_dobras, shuffle=True, random_state=semente)
    # Laço manual, não cross_val_predict(n_jobs=-1): vários processos
    # disputando a mesma GPU só a travam (a floresta já paraleliza por dentro).
    prob = np.zeros(len(y))
    for treino, val in cv.split(X, y):
        m = novo_modelo()
        m.fit(X[treino], y[treino])
        prob[val] = m.predict_proba(X[val])[:, 1]
    pred = (prob >= 0.5).astype(int)

    metricas_dobras = []
    for i, (_, idx_val) in enumerate(cv.split(X, y), start=1):
        metricas_dobras.append({
            "dobra": i,
            "auc": float(roc_auc_score(y[idx_val], prob[idx_val])),
            "average_precision": float(average_precision_score(y[idx_val], prob[idx_val])),
            "acuracia": float(accuracy_score(y[idx_val], pred[idx_val])),
        })
        registrar(
            f"  oráculo, dobra {i}/{n_dobras}: "
            f"AUC={metricas_dobras[-1]['auc']:.3f} "
            f"acurácia={metricas_dobras[-1]['acuracia']:.1%}"
        )

    clf = novo_modelo()
    clf.fit(X, y)  # versão final, treinada em tudo, para uso como oráculo
    if algoritmo == "xgboost":
        clf.set_params(device="cpu")   # inferência portátil; ver docstring

    chaves = ["auc", "average_precision", "acuracia"]
    media = {
        chave: {
            "media": statistics.fmean(m[chave] for m in metricas_dobras),
            "desvio_padrao": statistics.pstdev(m[chave] for m in metricas_dobras)
                              if len(metricas_dobras) > 1 else 0.0,
        }
        for chave in chaves
    }

    return {
        "modelo": clf, "dobras": metricas_dobras, "media": media,
        "n_moleculas": int(len(y)), "n_ativos": int(y.sum()),
        "parametros": {"n_dobras": n_dobras, "semente": semente,
                       "algoritmo": ("Floresta aleatória" if algoritmo == "floresta"
                                     else f"XGBoost ({'GPU' if dispositivo == 'cuda' else 'CPU'})"),
                       "dispositivo": dispositivo},
    }


class OraculoPorDescritores:
    """
    Oráculo alternativo: o modelo ESTRUTURAL gravado por
    ``tools/qsar_leishmania.py`` (descritores do RDKit), no lugar da floresta
    sobre ECFP4. Existia só no treinador experimental (``--qsar-modelo``).

    Usa o estrutural, não o farmacocinético do mesmo pacote: o primeiro
    responde a qualquer SMILES gerado; o segundo exigiria uma passada do
    ADMET-AI por molécula, inviável a milhares de moléculas por época.
    ``funcao_descritores`` vem de quem chama (``tools/`` importa
    ``qsar_leishmania``; ``core/`` não pode importar de ``tools/``).
    Lento por molécula (descritores a cada SMILES, sem lote), e o QSAR herda
    as ressalvas do HTS de ponto único.
    """

    def __init__(self, modelo, colunas, funcao_descritores, nome: str = ""):
        self.modelo, self.colunas = modelo, colunas
        self._descritores, self.nome = funcao_descritores, nome

    def p_ativo_de_smiles(self, smiles: str) -> Optional[float]:
        """P(ativo), ou None se os descritores não puderam ser calculados
        (uma molécula ruim não derruba a época)."""
        try:
            import numpy as np
            X, _ = self._descritores([smiles], n_jobs=1, registrar=lambda *_: None)
            if not np.isfinite(X).any():
                return None
            return float(self.modelo.predict_proba(X)[:, 1][0])
        except Exception:  # noqa: BLE001 — falha de descritor numa molécula vira "sem sinal"
            return None


def salvar_oraculo(oraculo_clf, pasta: Path, nome: str = "oraculo_atividade") -> None:
    import joblib
    pasta.mkdir(parents=True, exist_ok=True)
    joblib.dump(oraculo_clf, pasta / f"{nome}.joblib")


def carregar_oraculo(pasta: Path, nome: str = "oraculo_atividade"):
    import joblib
    caminho = pasta / f"{nome}.joblib"
    if not caminho.is_file():
        raise FileNotFoundError(
            f"Não há oráculo de atividade treinado em {caminho}. Rode "
            "tools/treinar_gerador_derivados.py antes de usar a abordagem "
            "de reinforcement learning."
        )
    return joblib.load(caminho)


# =============================================================================
# Função de recompensa
# =============================================================================

def _desejabilidade_faixa(valor: float, minimo: float, maximo: float,
                          tolerancia: float) -> float:
    """1.0 dentro de [minimo, maximo]; cai linearmente até 0 a uma distância
    ``tolerancia`` da borda mais próxima. Função de desejabilidade de
    Derringer & Suich (*J Qual Technol*, 1980), comum para combinar
    critérios de ADME com faixas-alvo em vez de um ótimo pontual."""
    if minimo <= valor <= maximo:
        return 1.0
    distancia = (minimo - valor) if valor < minimo else (valor - maximo)
    return max(0.0, 1.0 - distancia / max(1e-6, tolerancia))


def indice_farmacocinetico(mol) -> Tuple[float, Dict[str, float]]:
    """
    Índice em [0, 1], MAIOR é melhor, calculado só da estrutura (RDKit), sem
    modelo preditivo e sem dado de docking:

      - QED (Bickerton et al., *Nat Chem*, 2012): peso 0,35.
      - Regra dos Cinco de Lipinski (Lipinski et al., *Adv Drug Deliv Rev*,
        1997), como 1 − violações/4: peso 0,25.
      - TPSA entre 20 e 130 Å² (Veber et al., *J Med Chem*, 2002): peso 0,20.
      - Ligações rotacionáveis ≤ 10 (Veber et al., 2002): peso 0,10.
      - logP de Crippen entre −0,4 e 5,6 (faixa de Ghose et al., *J Comb
        Chem*, 1999): peso 0,10.

    Os pesos são ESCOLHA DO PROJETO, não resultado experimental: mais peso
    ao QED (já agrega várias propriedades) e aos critérios duros de Lipinski,
    menos aos ajustes finos de Veber/Ghose. É uma aproximação de
    farmacocinética por regras consagradas, não uma predição de ADME
    validada; para predição existe o ADMET-AI (Módulo 2).
    """
    qed = float(QED.qed(mol))
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    violacoes = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    lipinski_ok = 1.0 - violacoes / 4.0
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    rot = rdMolDescriptors.CalcNumRotatableBonds(mol)

    indice = (0.35 * qed + 0.25 * lipinski_ok
              + 0.20 * _desejabilidade_faixa(tpsa, 20.0, 130.0, 60.0)
              + 0.10 * _desejabilidade_faixa(rot, 0.0, 10.0, 6.0)
              + 0.10 * _desejabilidade_faixa(logp, -0.4, 5.6, 2.5))
    return indice, {
        "qed": round(qed, 4), "violacoes_lipinski": violacoes,
        "tpsa": round(tpsa, 1), "rotacionaveis": rot, "logp": round(logp, 2),
        "massa_molecular": round(mw, 1),
    }


# Pesos da recompensa. Escolha do projeto (não ajustada por busca): 0,6 para
# a atividade prevista, que é o que a triagem quer maximizar, e 0,4 para a
# farmacocinética, o bastante para empurrar o gerador para longe de moléculas
# que o oráculo adora mas que não seriam fármaco (era 0,3 só de QED, e o QED
# é 35% do índice novo — a farmacocinética passa a pesar mais, de propósito,
# a pedido de quem treina).
PESO_ATIVIDADE = 0.6
PESO_FARMACOCINETICA = 0.4


def recompensa_smiles(smiles: str, oraculo_clf,
                      peso_atividade: float = PESO_ATIVIDADE,
                      oraculo_afinidade=None,
                      peso_afinidade: float = 0.0) -> Tuple[float, Dict[str, Any]]:
    """
    Recompensa em [0, 1]: ``(0,6·P(ativo) + 0,4·índice farmacocinético)``,
    com penalidade dura (×0,5) para massa molecular fora de 150–700 Da, para
    não convergir em fragmentos triviais (QED alto por serem pequenos) nem em
    moléculas grandes demais para um fármaco oral. Zero se o SMILES for
    inválido. ``peso_atividade`` (0 a 1) é o da atividade; o resto fica com a
    farmacocinética, então a recompensa continua em [0, 1] e a escala do
    gradiente do RL não muda. Padrão: ``PESO_ATIVIDADE``.

    Afinidade de docking (3.61.0): com ``oraculo_afinidade`` (objeto com
    ``afinidade_de_smiles`` → kcal/mol, ver ``app.core.afinidade``) e
    ``peso_afinidade`` > 0, a recompensa vira
    ``(1−w)·(atividade/farmacocinética) + w·desejabilidade(afinidade)``,
    ainda em [0, 1]. Sem o oráculo ou com peso 0, é exatamente a fórmula
    anterior. O alvo é a TyrRS de *L. donovani* (5USF); a afinidade é a
    PREVISTA pelo substituto, não um docking real.
    """
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return 0.0, {"valido": False}
    try:
        Chem.SanitizeMol(mol)
    except Exception:  # noqa: BLE001 — SMILES gerado por modelo cru pode falhar de muitos modos; vale como inválido
        return 0.0, {"valido": False}

    escore_recompensa = None
    if hasattr(oraculo_clf, "p_ativo_de_smiles"):
        p_ativo = oraculo_clf.p_ativo_de_smiles(smiles) or 0.0
        # Oráculos que distinguem probabilidade (para mostrar) de escore (para
        # recompensar), como a rede de Leishmania (core/leishmania_nn.py): a
        # probabilidade calibrada tem mediana ~0,01 e quase não mexeria na
        # recompensa; o escore bruto tem a mesma ordem e dispersão em 0..1.
        if hasattr(oraculo_clf, "escore_de_smiles"):
            escore_recompensa = oraculo_clf.escore_de_smiles(smiles) or 0.0
    else:
        fp = _impressao_digital(mol).reshape(1, -1)
        p_ativo = float(oraculo_clf.predict_proba(fp)[0, 1])
    pk, det_pk = indice_farmacocinetico(mol)
    massa = det_pk["massa_molecular"]
    fator_massa = 1.0 if 150.0 <= massa <= 700.0 else 0.5

    peso_atividade = max(0.0, min(1.0, peso_atividade))
    sinal_atividade = p_ativo if escore_recompensa is None else escore_recompensa
    base = peso_atividade * sinal_atividade + (1.0 - peso_atividade) * pk
    extra: Dict[str, Any] = {}
    peso_afinidade = max(0.0, min(1.0, peso_afinidade))
    if oraculo_afinidade is not None and peso_afinidade > 0.0:
        from .afinidade import desejabilidade
        aff = oraculo_afinidade.afinidade_de_smiles(smiles)
        d = desejabilidade(aff)
        base = (1.0 - peso_afinidade) * base + peso_afinidade * d
        extra = {"afinidade_prevista": None if aff is None else round(float(aff), 3),
                 "desejabilidade_afinidade": round(d, 4)}
    r = base * fator_massa
    return r, {
        "valido": True, "p_ativo": round(p_ativo, 4),
        "indice_pk": round(pk, 4), "qed": det_pk["qed"],
        "massa_molecular": massa, **extra,
    }


# =============================================================================
# Ajuste fino por REINFORCE
# =============================================================================

def ajuste_fino_rl(
    modelo, vocab: Vocabulario, oraculo_clf,
    epocas: int = 20, tamanho_lote: int = 32, tamanho_max: int = 100,
    taxa_aprendizado: float = 1e-4, temperatura: float = 1.0,
    dispositivo: str = "auto", semente: Optional[int] = 42,
    peso_atividade: float = PESO_ATIVIDADE,
    registrar: Callable[[str], None] = print,
    oraculo_afinidade=None, peso_afinidade: float = 0.0,
) -> Dict[str, Any]:
    """
    REINFORCE com linha de base móvel (média exponencial da recompensa),
    a variante mais simples que ainda reduz a variância do gradiente o
    bastante para treinar em poucas dezenas de épocas. Sem linha de base,
    o sinal de cada lote é dominado pela escala absoluta da recompensa, e
    não pela diferença entre sequências boas e ruins dentro do lote, que é
    o que de fato ensina a política a preferir umas às outras.

    Sequências que já emitiram `<eos>` continuam recebendo `<pad>` só para
    manter o tensor do lote retangular; a probabilidade dessas posições
    é zerada antes de somar ao log-prob da sequência, então elas não
    contribuem gradiente depois do fim.

    Devolve o histórico por época (recompensa média, linha de base, taxa
    de validade e uma amostra de SMILES gerados), para o script de treino
    gravar e para quem for revisar a olho perceber cedo se o ajuste fino
    está enveredando para reward hacking (recompensa média subindo com a
    taxa de validade caindo, por exemplo).
    """
    torch = torch_ou_erro()
    import torch.nn.functional as F

    # a GPU é provada antes e, se não executa, segue-se na CPU (ver core/dispositivo.py); o modelo é movido
    # explicitamente porque quem chama pode tê-lo criado na CPU.
    dispositivo = resolver_dispositivo(dispositivo, registrar)
    modelo.to(dispositivo)

    if semente is not None:
        torch.manual_seed(semente)

    otimizador = torch.optim.Adam(modelo.parameters(), lr=taxa_aprendizado)
    linha_base = 0.0
    bos, eos, pad = vocab.stoi[TOKEN_BOS], vocab.stoi[TOKEN_EOS], vocab.stoi[TOKEN_PAD]
    historico = []

    for ep in range(1, epocas + 1):
        modelo.train()
        seqs = torch.full((tamanho_lote, 1), bos, dtype=torch.long, device=dispositivo)
        terminado = torch.zeros(tamanho_lote, dtype=torch.bool, device=dispositivo)
        log_probs_totais = torch.zeros(tamanho_lote, device=dispositivo)

        for _passo in range(tamanho_max - 1):
            logits = modelo(seqs)
            proximo_logits = logits[:, -1, :] / max(1e-6, temperatura)
            probs = F.softmax(proximo_logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            prox = dist.sample()
            logp = dist.log_prob(prox)

            logp = torch.where(terminado, torch.zeros_like(logp), logp)
            log_probs_totais = log_probs_totais + logp

            prox = torch.where(terminado, torch.full_like(prox, pad), prox)
            seqs = torch.cat([seqs, prox.unsqueeze(1)], dim=1)
            terminado = terminado | (prox == eos)
            if bool(terminado.all()):
                break

        smiles_gerados = [vocab.decodificar(seq.tolist()) for seq in seqs]
        recompensas, detalhes = [], []
        for s in smiles_gerados:
            r, det = recompensa_smiles(s, oraculo_clf, peso_atividade,
                                       oraculo_afinidade, peso_afinidade)
            recompensas.append(r)
            detalhes.append(det)

        recompensas_t = torch.tensor(recompensas, dtype=torch.float32, device=dispositivo)
        linha_base = 0.9 * linha_base + 0.1 * float(recompensas_t.mean().item())
        vantagem = recompensas_t - linha_base

        perda = -(vantagem.detach() * log_probs_totais).mean()
        otimizador.zero_grad()
        perda.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
        otimizador.step()

        taxa_validade = sum(1 for d in detalhes if d["valido"]) / len(detalhes)
        validos = [d for d in detalhes if d["valido"]]
        # Médias por componente (só entre válidas): sem elas, uma
        # recompensa média subindo não diz se foi a atividade ou a
        # farmacocinética que subiu — e é isso que mostra reward hacking.
        p_ativo_medio = (sum(d["p_ativo"] for d in validos) / len(validos)) if validos else 0.0
        pk_medio = (sum(d["indice_pk"] for d in validos) / len(validos)) if validos else 0.0
        recompensa_media = float(recompensas_t.mean().item())
        amostra_smiles = [s for s, d in zip(smiles_gerados, detalhes) if d["valido"]][:5]
        historico.append({
            "epoca": ep, "recompensa_media": round(recompensa_media, 4),
            "linha_base": round(linha_base, 4), "taxa_validade": round(taxa_validade, 4),
            "perda": round(float(perda.item()), 4), "amostra": amostra_smiles,
            "p_ativo_medio": round(p_ativo_medio, 4), "indice_pk_medio": round(pk_medio, 4),
        })
        registrar(
            f"  RL, época {ep}/{epocas}: recompensa média={recompensa_media:.3f} "
            f"P(ativo)={p_ativo_medio:.3f} PK={pk_medio:.3f} "
            f"validade={taxa_validade:.1%}"
        )

    return {"historico": historico}
