"""
tools/treinar_gerador_derivados.py
====================================

ÚNICO treinador do gerador de derivados por reinforcement learning do
Módulo 7 – Generativo. Compara quatro arquiteturas de modelo de linguagem
(LSTM, GRU, Transformer causal, CNN dilatada) por validação cruzada k-fold
nas moléculas ativas contra *Leishmania major* do banco de HTS embutido na
plataforma (``data/qsar/leishmania_major_hts.csv.gz``, o mesmo do Módulo 2),
treina um oráculo de atividade e ajusta a arquitetura vencedora por
REINFORCE com recompensa que SEMPRE inclui a farmacocinética (índice
QED + Lipinski + TPSA + rotacionáveis + logP, ver
``app/core/gerador_rl.py::indice_farmacocinetico``). Grava tudo em
``data/generative_rl/`` (ou ``GERADOR_RL_DIR``, do ``.env``): checkpoints,
vocabulário, oráculo, gráficos e o ``manifesto.json`` que a API lê para saber
que a abordagem está disponível.

Por que é um só: existiam dois treinadores. Este gravava em
``data/generative_rl/`` (o que a plataforma lê) mas só tinha QED na
recompensa; o outro (``treino_rl_farmacocinetica.py``) tinha o índice
farmacocinético completo mas gravava em ``data/generative_rl_pk_dev/``, num
formato que a API não lê. Quem treinava com o segundo via a plataforma
dizer que faltava rodar ``treinar_gerador_derivados.py``. O segundo foi
fundido aqui e removido.

GPU: ``--dispositivo auto`` (padrão) PROVA a GPU antes (arquitetura da placa
contra a roda do PyTorch + um kernel mínimo) e usa-a quando executa; cai
para a CPU quando não, dizendo por quê. Se a GPU falhar no meio do treino
(memória, kernel), o treino é refeito na CPU em vez de se perder. GPU e CPU
são ambas aceitas (3.43.0 reverteu a GPU obrigatória da 3.42.0, a pedido).
O oráculo de atividade é XGBoost (GPU ou CPU, padrão) ou floresta aleatória
(CPU), por ``--algoritmo-oraculo``.

Uso:

    python tools/treinar_gerador_derivados.py
    python tools/treinar_gerador_derivados.py --k 5 --epocas-lm 20 --epocas-rl 30
    python tools/treinar_gerador_derivados.py --arquiteturas lstm transformer
    python tools/treinar_gerador_derivados.py --n-ativos 4000   # amostra menor, treino mais rápido
    python tools/treinar_gerador_derivados.py --dispositivo cpu # força CPU

Depende de PyTorch (dependência indireta via admet-ai; para placas RTX 50xx
veja tools/requirements.txt).

Limitações: o oráculo é treinado em rótulos de HTS de ponto único, sem
confirmação por dose-resposta; o índice farmacocinético é uma aproximação
por regras (Lipinski, Veber, Ghose), não predição de ADME validada; e o RL
pode "enganar" o oráculo (reward hacking) — por isso o manifesto guarda
amostras e as médias de cada componente por época.

Módulo da arquitetura: Ferramentas
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

RAIZ_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_REPO / "backend"))

from app.core import ambiente, dispositivo as disp, gerador_lm, gerador_rl, nucleos, qsar  # noqa: E402

VERSAO_TREINO = "3.41.0"

# Um modelo ainda cru amostra SMILES inválidos aos milhares; sem isto o RDKit
# escreve um aviso por molécula e enterra o log do treino.
from rdkit import RDLogger  # noqa: E402
RDLogger.DisableLog("rdApp.*")


def ler_argumentos() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Treina a abordagem de RL do Módulo 4 (Generativo) localmente.",
    )
    p.add_argument("--arquiteturas", nargs="+", default=list(gerador_lm.ARQUITETURAS_DISPONIVEIS),
                    choices=list(gerador_lm.ARQUITETURAS_DISPONIVEIS),
                    help="Arquiteturas a comparar por k-fold. Padrão: todas.")
    p.add_argument("--k", type=int, default=5, help="Número de dobras do k-fold. Padrão: 5.")
    p.add_argument("--epocas-lm", type=int, default=15,
                    help="Épocas de treino de linguagem, por dobra e por arquitetura. Padrão: 15.")
    p.add_argument("--epocas-final", type=int, default=30,
                    help="Épocas de treino da arquitetura vencedora, na base inteira. Padrão: 30.")
    p.add_argument("--epocas-rl", type=int, default=30,
                    help="Épocas de ajuste fino por REINFORCE. Padrão: 30.")
    p.add_argument("--n-ativos", type=int, default=0,
                    help="Amostra de moléculas ativas para o pré-treino (0 = usar todas, "
                         "~17,5 mil). Reduza para um treino mais rápido de teste.")
    p.add_argument("--n-oraculo", type=int, default=0,
                    help="Amostra do conjunto completo (ativos+inativos) para treinar o "
                         "oráculo de atividade (0 = usar todas, ~195 mil). Reduza numa "
                         "máquina com pouca memória; o treino de produção usa o padrão.")
    p.add_argument("--tamanho-max", type=int, default=128,
                    help="Comprimento máximo de SMILES considerado, em tokens. Padrão: 128 "
                         "(era 100; a estereoquímica alonga o SMILES: o lupeol isomérico tem "
                         "mais de 100 caracteres).")
    p.add_argument("--aumento-estereo", type=float, default=0.5,
                    help="Fração das moléculas com estereocentros/duplas E/Z indefinidos que "
                         "ganha uma cópia com configuração sorteada no TREINO (nunca na validação), "
                         "para o modelo aprender a sintaxe de @, @@, / e \\. Não ensina qual "
                         "configuração é mais ativa. 0 desliga. Padrão: 0,5.")
    p.add_argument("--tamanho-lote", type=int, default=64, help="Lote do treino de linguagem.")
    p.add_argument("--lote-rl", type=int, default=32, help="Lote do ajuste fino por RL.")
    p.add_argument("--semente", type=int, default=42)
    p.add_argument("--algoritmo-oraculo", default="xgboost", choices=["xgboost", "floresta"],
                    help="Modelo do oráculo de atividade sobre ECFP4: xgboost (padrão; usa a "
                         "GPU quando ela executa) ou floresta (scikit-learn, só CPU).")
    p.add_argument("--dispositivo", default="auto", choices=["auto", "cpu", "cuda"],
                    help="auto (padrão): usa a GPU quando ela de fato executa e cai "
                         "para a CPU quando não. Era 'cpu' fixo, então quem tinha "
                         "placa treinava na CPU sem saber.")
    p.add_argument("--taxa-aprendizado", type=float, default=1e-3,
                    help="Taxa de aprendizado do treino de linguagem. Padrão: 1e-3.")
    p.add_argument("--taxa-aprendizado-rl", type=float, default=1e-4,
                    help="Taxa de aprendizado do ajuste fino por RL. Padrão: 1e-4.")
    p.add_argument("--peso-atividade", "--peso-qsar", type=float, default=gerador_rl.PESO_ATIVIDADE,
                    dest="peso_atividade",
                    help="Peso (0 a 1) da probabilidade de atividade na recompensa; o "
                         "resto fica com o índice farmacocinético, que NUNCA sai da "
                         f"recompensa. Padrão: {gerador_rl.PESO_ATIVIDADE} (escolha do "
                         "projeto). --peso-qsar é o nome antigo, do treinador experimental.")
    p.add_argument("--qsar-modelo", default="",
                    help="modelo_qsar.joblib de tools/qsar_leishmania.py. Com ele, a "
                         "atividade da recompensa vem do QSAR estrutural (descritores do "
                         "RDKit), não da floresta sobre ECFP4. A floresta é treinada de "
                         "qualquer jeito: a API a usa para ordenar os candidatos.")
    p.add_argument("--afinidade-modelo", default="",
                    help="Pasta do substituto de afinidade de docking (saída de "
                         "tools/treinar_afinidade.py, subpasta 'modelo'; alvo TyrRS de "
                         "L. donovani, 5USF). Liga o termo de afinidade na recompensa do RL.")
    p.add_argument("--peso-afinidade", type=float, default=0.25,
                    help="Peso (0 a 1) da afinidade prevista na recompensa, quando "
                         "--afinidade-modelo é dado. Padrão 0,25.")
    p.add_argument("--dataset-extra", nargs="+", default=[],
                    help="Arquivos extras de SMILES (CSV com coluna SMILES, ou .smi/.txt "
                         "com um por linha) somados ao treino E ao vocabulário. É assim "
                         "que se ensina o modelo a ESCREVER isomeria: o banco de HTS não "
                         "tem estereocentro declarado, então o modelo quase nunca produz "
                         "'@'. Um conjunto de produtos naturais resolve.")
    nucleos.adicionar_argumentos(p)
    p.add_argument("--nucleos-torch", type=int, default=0,
                    help="(antigo; prefira --nucleos) Threads do PyTorch na CPU.")
    p.add_argument("--n-amostra-final", type=int, default=200,
                    help="Moléculas amostradas do modelo final para as métricas de "
                         "geração e o CSV de amostras. Padrão: 200.")
    p.add_argument("--com-admet-ai", action="store_true",
                    help="Roda o ADMET-AI sobre a amostra final, só para registrar no "
                         "manifesto (NÃO entra na recompensa). Era automático no "
                         "treinador experimental; aqui é opcional porque carrega ~2 GB "
                         "de pesos.")
    p.add_argument("--saida", default=None,
                    help="Pasta de saída. Padrão: data/generative_rl "
                         "(ou GERADOR_RL_DIR, se definida no .env).")
    p.add_argument("--pular-rl", action="store_true",
                    help="Só faz o k-fold e o pré-treino; não roda o ajuste fino por RL. "
                         "Útil para só comparar as arquiteturas primeiro.")
    return p.parse_args()


def registrar(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def carregar_smiles_extras(caminhos: Sequence[str]) -> List[str]:
    """
    SMILES de arquivos adicionais (``--dataset-extra``). Aceita CSV com coluna
    ``SMILES`` ou texto com um SMILES por linha; valida no RDKit e MANTÉM a
    isomeria (``isomericSmiles=True``), que é o ponto de existir a opção.
    """
    from rdkit import Chem
    brutos: List[str] = []
    for texto in caminhos:
        caminho = Path(texto)
        if not caminho.is_file():
            registrar(f"  aviso: --dataset-extra ignorado, arquivo não encontrado: {caminho}")
            continue
        with open(caminho, "rt", encoding="utf-8") as f:
            primeira = f.readline()
            f.seek(0)
            if "SMILES" in primeira.upper() and "," in primeira:
                for linha in csv.DictReader(f):
                    smi = (linha.get("SMILES") or linha.get("smiles") or "").strip()
                    if smi:
                        brutos.append(smi)
            else:
                for linha in f:
                    partes = linha.strip().split()
                    if partes:
                        brutos.append(partes[0])
    validos = []
    for smi in brutos:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            validos.append(Chem.MolToSmiles(mol, isomericSmiles=True))
    return validos


def carregar_oraculo_qsar(caminho: str) -> Optional[Any]:
    """Oráculo por descritores a partir do ``.joblib`` do QSAR; None (com
    aviso) se o arquivo não existir ou não tiver o modelo estrutural."""
    try:
        import joblib
        caminho_p = Path(caminho)
        if not caminho_p.is_file():
            registrar(f"AVISO: modelo QSAR não encontrado em {caminho_p}; "
                      "a atividade da recompensa vem da floresta sobre ECFP4.")
            return None
        estrutural = joblib.load(caminho_p).get("estrutural")
        if not estrutural:
            registrar("AVISO: o pacote QSAR não traz o modelo estrutural "
                      "(treinado com --sem-estrutural?); usando a floresta sobre ECFP4.")
            return None
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from qsar_leishmania import descritores_estruturais
        registrar(f"Oráculo QSAR carregado: {estrutural['nome']} "
                  f"({len(estrutural['colunas'])} descritores).")
        return gerador_rl.OraculoPorDescritores(
            estrutural["modelo"], estrutural["colunas"], descritores_estruturais,
            nome=estrutural["nome"])
    except Exception as exc:  # noqa: BLE001 — oráculo opcional: qualquer falha cai para a floresta, com aviso
        registrar(f"AVISO: não foi possível carregar o oráculo QSAR "
                  f"({type(exc).__name__}: {exc}); usando a floresta sobre ECFP4.")
        return None


def metricas_de_geracao(amostras: Sequence[str], smiles_treino: Sequence[str]) -> Dict[str, Any]:
    """
    Métricas canônicas de modelo generativo (Polykovskiy et al., *Front
    Pharmacol*, 2020 — MOSES), que a acurácia de token NÃO mede: validade,
    unicidade (baixa = colapso em poucos modos), novidade (baixa = memorizou
    o treino) e diversidade interna (1 − Tanimoto médio entre pares,
    amostrada para não custar O(n²)). Mais a fração com estereocentro, que
    mostra em vez de supor o efeito de o banco de HTS não ter isomeria.
    """
    import random as _random
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, FindMolChiralCenters

    validas, canonicos = [], []
    for smi in amostras:
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is not None:
            validas.append(mol)
            canonicos.append(Chem.MolToSmiles(mol, isomericSmiles=True))
    unicos = sorted(set(canonicos))
    treino_canon = set()
    for smi in list(smiles_treino)[:50000]:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            treino_canon.add(Chem.MolToSmiles(mol, isomericSmiles=True))
    novas = [c for c in unicos if c not in treino_canon]

    com_estereo = 0
    for mol in validas:
        try:
            if FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False) \
                    or any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds()):
                com_estereo += 1
        except Exception:  # noqa: BLE001 — estereoquímica indecifrável conta como "sem"
            pass

    diversidade = None
    if len(validas) >= 2:
        sub = validas if len(validas) <= 150 else _random.Random(0).sample(validas, 150)
        fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024) for m in sub]
        soma, pares = 0.0, 0
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                soma += DataStructs.TanimotoSimilarity(fps[i], fps[j])
                pares += 1
        diversidade = 1.0 - soma / pares if pares else None

    n = max(1, len(amostras))
    return {
        "n_amostradas": len(amostras), "n_validas": len(validas),
        "n_unicas": len(unicos), "n_novas": len(novas),
        "validade": len(validas) / n,
        "unicidade": len(unicos) / max(1, len(validas)),
        "novidade": len(novas) / max(1, len(unicos)),
        "diversidade_interna": diversidade,
        "fracao_com_estereocentro": com_estereo / max(1, len(validas)),
    }


def enriquecimento_admet_ai(smiles_lista: Sequence[str]) -> Optional[Dict[str, float]]:
    """Só diagnóstico: média de cada propriedade do ADMET-AI sobre a amostra
    final, para o manifesto. NUNCA pontua o treino. None se o pacote faltar
    ou falhar; isto não interrompe o treino."""
    try:
        from admet_ai import ADMETModel  # type: ignore
        pred = ADMETModel().predict(smiles=list(smiles_lista))
        medias = {}
        for coluna in pred.columns:
            try:
                medias[coluna] = float(pred[coluna].astype(float).mean())
            except (TypeError, ValueError):
                continue
        registrar(f"admet-ai: {len(medias)} propriedades médias registradas (informativo).")
        return medias
    except Exception as exc:  # noqa: BLE001 — ADMET-AI é só enfeite informativo aqui
        registrar(f"admet-ai indisponível ({type(exc).__name__}); seguindo sem o enriquecimento.")
        return None


def gerar_graficos(pasta: Path, resultado_kfold: dict, resultado_rl: dict | None,
                   melhor: str) -> list:
    """
    Gráficos de validação em ``pasta/graficos/``: acurácia por arquitetura no
    k-fold (barras com desvio entre dobras) e as curvas do RL por época,
    separando atividade, farmacocinética e validade — a recompensa média
    sozinha não mostra se subiu por um componente enquanto o outro caía.
    Matplotlib é opcional: sem ele o treino segue e só os gráficos faltam.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        registrar("matplotlib não instalado; gráficos não gerados.")
        return []
    saida = pasta / "graficos"
    saida.mkdir(parents=True, exist_ok=True)
    gravados = []

    nomes = list(resultado_kfold["por_arquitetura"])
    medias = [resultado_kfold["por_arquitetura"][a]["media"]["acuracia_token"]["media"] for a in nomes]
    desvios = [resultado_kfold["por_arquitetura"][a]["media"]["acuracia_token"]["desvio_padrao"] for a in nomes]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(nomes, medias, yerr=desvios, capsize=4,
           color=["#2e7d32" if a == melhor else "#90a4ae" for a in nomes])
    ax.set_ylabel("Acurácia de token (média ± desvio entre dobras)")
    ax.set_title("Comparação de arquiteturas (k-fold)")
    fig.tight_layout()
    caminho = saida / "kfold_arquiteturas.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    gravados.append(caminho)

    if resultado_rl and resultado_rl.get("historico"):
        h = resultado_rl["historico"]
        ep = [x["epoca"] for x in h]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(ep, [x["recompensa_media"] for x in h], label="recompensa")
        ax.plot(ep, [x["p_ativo_medio"] for x in h], label="P(ativo) médio")
        ax.plot(ep, [x["indice_pk_medio"] for x in h], label="índice farmacocinético médio")
        ax.plot(ep, [x["taxa_validade"] for x in h], "--", label="taxa de validade")
        ax.set_xlabel("Época de RL")
        ax.set_title("Ajuste fino por REINFORCE")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))  # fora da área: não cobre as curvas
        fig.tight_layout()
        caminho = saida / "rl_curvas.png"
        fig.savefig(caminho, dpi=150)
        plt.close(fig)
        gravados.append(caminho)
    return gravados


def medias_de_qualidade(amostras: list, oraculo, peso_atividade: float,
                        oraculo_afinidade=None, peso_afinidade: float = 0.0) -> dict:
    """P(ativo) e índice farmacocinético médios das amostras VÁLIDAS —
    usado para comparar prior × RL com a mesma régua, em vez de confiar só
    na curva de recompensa."""
    validas = []
    for smi in amostras:
        _r, det = gerador_rl.recompensa_smiles(smi, oraculo, peso_atividade,
                                               oraculo_afinidade, peso_afinidade)
        if det.get("valido"):
            validas.append(det)
    if not validas:
        return {"n_validas": 0}
    saida_aff = {}
    afs = [d["afinidade_prevista"] for d in validas if d.get("afinidade_prevista") is not None]
    if afs:
        saida_aff = {"afinidade_prevista_media_kcal_mol": round(sum(afs) / len(afs), 3)}
    return {**saida_aff,
        "n_validas": len(validas),
        "p_ativo_medio": round(sum(d["p_ativo"] for d in validas) / len(validas), 4),
        "indice_pk_medio": round(sum(d["indice_pk"] for d in validas) / len(validas), 4),
    }


def main() -> None:
    args = ler_argumentos()
    if not args.nucleos and args.nucleos_torch > 0:   # opção antiga continua valendo
        args.nucleos = args.nucleos_torch
    # O limite vale para TUDO o que o treino faz (BLAS, torch, XGBoost,
    # floresta, RDKit em processos filhos), por isso vem antes do resto.
    nucleos.aplicar(args.nucleos or nucleos.da_configuracao(),
                    prioridade_baixa=args.prioridade_baixa, registrar=registrar)
    dispositivo = disp.resolver_dispositivo(args.dispositivo, registrar)
    registrar(f"Dispositivo de treino: {disp.descrever(dispositivo)}")
    try:
        treinar(args, dispositivo)
    except Exception as exc:  # noqa: BLE001 — qualquer erro de CUDA vira refazer na CPU; o resto é relançado
        if dispositivo == "cpu" or not disp.e_erro_de_cuda(exc):
            raise
        # A prova inicial pega arquitetura incompatível, mas não falta de
        # memória nem erro de kernel no meio do caminho. Refazer na CPU é
        # caro, e ainda assim melhor que terminar sem modelo.
        registrar(f"Erro de GPU durante o treino ({type(exc).__name__}: {str(exc)[:160]}). "
                  "Refazendo o treino na CPU.")
        treinar(args, "cpu")


def treinar(args: argparse.Namespace, dispositivo: str) -> None:
    pasta_saida = Path(args.saida) if args.saida else gerador_lm.PASTA_MODELOS
    pasta_saida.mkdir(parents=True, exist_ok=True)

    registrar("== GAIA — treino do gerador de derivados por RL ==")
    registrar(f"Pasta de saída: {pasta_saida}")
    nucleos.aplicar_torch(registrar)

    # -----------------------------------------------------------------
    # 1) Dataset: moléculas ativas (pré-treino) e conjunto completo
    #    ativos+inativos (oráculo), do mesmo arquivo do Módulo 2.
    # -----------------------------------------------------------------
    registrar("Carregando data/qsar/leishmania_major_hts.csv.gz ...")
    smiles_todos, rotulos_todos, meta = qsar.carregar_conjunto(
        "leishmania_major_hts", amostra=0, semente=args.semente,
    )
    smiles_ativos = [s for s, y in zip(smiles_todos, rotulos_todos) if y == 1]
    registrar(f"Conjunto completo: {meta['n_analisado']} moléculas, "
              f"{len(smiles_ativos)} ativas.")

    if args.n_ativos and args.n_ativos < len(smiles_ativos):
        import random
        random.Random(args.semente).shuffle(smiles_ativos)
        smiles_ativos = smiles_ativos[:args.n_ativos]
        registrar(f"Amostra pedida: treinando com {len(smiles_ativos)} ativas.")

    smiles_extras = carregar_smiles_extras(args.dataset_extra) if args.dataset_extra else []
    if smiles_extras:
        # Entram no treino E no vocabulário (o vocabulário sai de
        # smiles_ativos em validar_k_fold).
        smiles_ativos = smiles_ativos + smiles_extras
        registrar(f"--dataset-extra: +{len(smiles_extras)} moléculas válidas somadas ao treino.")

    # -----------------------------------------------------------------
    # 2) Validação cruzada k-fold, comparando arquiteturas.
    # -----------------------------------------------------------------
    registrar(
        f"Validação cruzada k-fold (k={args.k}) nas arquiteturas "
        f"{args.arquiteturas} ..."
    )
    resultado_kfold = gerador_lm.validar_k_fold(
        smiles_ativos, arquiteturas=args.arquiteturas, k=args.k,
        epocas=args.epocas_lm, tamanho_max=args.tamanho_max,
        tamanho_lote=args.tamanho_lote, taxa_aprendizado=args.taxa_aprendizado,
        semente=args.semente, dispositivo=dispositivo, registrar=registrar,
        aumento_estereo=args.aumento_estereo,
    )
    vocab = resultado_kfold["vocabulario"]
    melhor_arquitetura = resultado_kfold["melhor_arquitetura"]
    registrar(f"Arquitetura escolhida (maior acurácia média de token): {melhor_arquitetura}")

    # -----------------------------------------------------------------
    # 3) Treino final da arquitetura vencedora, na base inteira de ativos.
    # -----------------------------------------------------------------
    registrar(f"Treinando {melhor_arquitetura} na base inteira de ativos "
              f"({args.epocas_final} épocas) ...")
    modelo_prior = gerador_lm.treinar_modelo_final(
        smiles_ativos, melhor_arquitetura, vocab, epocas=args.epocas_final,
        tamanho_max=args.tamanho_max, tamanho_lote=args.tamanho_lote,
        taxa_aprendizado=args.taxa_aprendizado,
        dispositivo=dispositivo, registrar=registrar,
        aumento_estereo=args.aumento_estereo, semente=args.semente,
    )
    gerador_lm.salvar_modelo(modelo_prior, vocab, melhor_arquitetura, pasta_saida, "prior")
    registrar(f"Modelo prior salvo em {pasta_saida / 'prior.pt'}")

    amostras_prior = gerador_lm.amostrar(modelo_prior, vocab, 20,
                                          tamanho_max=args.tamanho_max,
                                          dispositivo=dispositivo,
                                          semente=args.semente)
    validas_prior = [s for s in amostras_prior if gerador_lm.smiles_valido(s)]
    registrar(f"Amostra do prior: {len(validas_prior)}/20 SMILES válidos.")

    # -----------------------------------------------------------------
    # 4) Oráculo de atividade (recompensa do RL), no conjunto completo.
    # -----------------------------------------------------------------
    smiles_oraculo, rotulos_oraculo = smiles_todos, rotulos_todos
    if args.n_oraculo and args.n_oraculo < len(smiles_todos):
        import random
        pares = list(zip(smiles_todos, rotulos_todos))
        random.Random(args.semente).shuffle(pares)
        pares = pares[:args.n_oraculo]
        smiles_oraculo, rotulos_oraculo = [p[0] for p in pares], [p[1] for p in pares]
        registrar(f"Amostra pedida para o oráculo: {len(smiles_oraculo)} moléculas.")

    registrar(f"Treinando o oráculo de atividade ({args.algoritmo_oraculo}, k-fold) ...")
    resultado_oraculo = gerador_rl.treinar_oraculo_atividade(
        smiles_oraculo, rotulos_oraculo, n_dobras=5, semente=args.semente,
        registrar=registrar, dispositivo=dispositivo,
        algoritmo=args.algoritmo_oraculo,
    )
    gerador_rl.salvar_oraculo(resultado_oraculo["modelo"], pasta_saida)
    registrar(
        f"Oráculo: AUC médio={resultado_oraculo['media']['auc']['media']:.3f} "
        f"± {resultado_oraculo['media']['auc']['desvio_padrao']:.3f}"
    )

    # -----------------------------------------------------------------
    # 5) Ajuste fino por REINFORCE.
    # -----------------------------------------------------------------
    resultado_rl = None
    modelo_rl = None
    # Atividade da recompensa: a floresta sobre ECFP4 (padrão) ou, com
    # --qsar-modelo, o QSAR estrutural. A farmacocinética entra em ambos os
    # casos, com o peso complementar.
    oraculo_recompensa = resultado_oraculo["modelo"]
    fonte_atividade = f"{resultado_oraculo['parametros']['algoritmo']} sobre ECFP4"
    if args.qsar_modelo:
        qsar_oraculo = carregar_oraculo_qsar(args.qsar_modelo)
        if qsar_oraculo is not None:
            oraculo_recompensa = qsar_oraculo
            fonte_atividade = f"QSAR estrutural ({qsar_oraculo.nome})"
    oraculo_afinidade = None
    if args.afinidade_modelo:
        try:
            from app.core.afinidade import AfinidadePrevista
            oraculo_afinidade = AfinidadePrevista.carregar(
                args.afinidade_modelo, "cuda" if dispositivo == "cuda" else "cpu")
            registrar(f"Termo de afinidade na recompensa: {oraculo_afinidade.nome} "
                      f"(peso {args.peso_afinidade:.2f}; Spearman CV por arcabouço "
                      f"{oraculo_afinidade.meta.get('metricas_cv_arcabouco', {}).get('spearman', float('nan')):.3f}).")
        except Exception as exc:  # noqa: BLE001 — sem o substituto o RL segue sem o termo, e o log diz
            registrar(f"AVISO: não carreguei o substituto de afinidade ({exc}); RL sem o termo.")
    if not args.pular_rl:
        registrar(f"Ajuste fino por RL ({args.epocas_rl} épocas) ...")
        # Ajusta uma cópia do prior — o prior em si fica salvo intacto,
        # para quem quiser comparar antes/depois ou recomeçar o RL com
        # outros hiperparâmetros sem repetir o pré-treino.
        import copy
        modelo_rl = copy.deepcopy(modelo_prior)
        resultado_rl = gerador_rl.ajuste_fino_rl(
            modelo_rl, vocab, oraculo_recompensa, epocas=args.epocas_rl,
            tamanho_lote=args.lote_rl, tamanho_max=args.tamanho_max,
            taxa_aprendizado=args.taxa_aprendizado_rl,
            dispositivo=dispositivo, semente=args.semente,
            peso_atividade=args.peso_atividade, registrar=registrar,
            oraculo_afinidade=oraculo_afinidade,
            peso_afinidade=args.peso_afinidade if oraculo_afinidade is not None else 0.0,
        )
        gerador_lm.salvar_modelo(modelo_rl, vocab, melhor_arquitetura, pasta_saida, "rl")
        registrar(f"Modelo ajustado por RL salvo em {pasta_saida / 'rl.pt'}")
    else:
        # Sem RL, a API usa o prior como se fosse o modelo "rl" — ainda
        # gera SMILES no estilo dos ativos, só não teve o empurrão extra
        # da recompensa.
        gerador_lm.salvar_modelo(modelo_prior, vocab, melhor_arquitetura, pasta_saida, "rl")
        registrar("--pular-rl: o prior foi copiado como modelo final (sem ajuste fino).")

    # -----------------------------------------------------------------
    # 6) Manifesto: o que a API lê para saber que está tudo pronto e com
    #    que métricas, e o que a interface lê para montar a comparação.
    # -----------------------------------------------------------------
    # Régua única para prior e RL: prova (ou desmente) que o ajuste fino
    # melhorou atividade e farmacocinética, em vez de supor.
    amostras_rl = gerador_lm.amostrar(modelo_rl if modelo_rl is not None else modelo_prior, vocab, 100,
                                       tamanho_max=args.tamanho_max, dispositivo=dispositivo,
                                       semente=args.semente + 1)
    amostras_pr = gerador_lm.amostrar(modelo_prior, vocab, 100, tamanho_max=args.tamanho_max,
                                       dispositivo=dispositivo, semente=args.semente + 1)
    comparacao = {
        "prior": medias_de_qualidade(amostras_pr, oraculo_recompensa, args.peso_atividade,
                                     oraculo_afinidade, args.peso_afinidade),
        "final": medias_de_qualidade(amostras_rl, oraculo_recompensa, args.peso_atividade,
                                     oraculo_afinidade, args.peso_afinidade),
        "n_amostras": 100,
    }
    registrar(f"Prior × final (100 amostras cada): {comparacao['prior']} × {comparacao['final']}")

    amostras_finais = gerador_lm.amostrar(
        modelo_rl if modelo_rl is not None else modelo_prior, vocab, args.n_amostra_final,
        tamanho_max=args.tamanho_max, dispositivo=dispositivo, semente=args.semente + 2)
    metricas_ger = metricas_de_geracao(amostras_finais, smiles_ativos)
    registrar("Métricas de geração (modelo final): "
              f"validade={metricas_ger['validade']:.1%} unicidade={metricas_ger['unicidade']:.1%} "
              f"novidade={metricas_ger['novidade']:.1%}")
    enriquecimento = None
    if args.com_admet_ai:
        enriquecimento = enriquecimento_admet_ai(
            [smi for smi in amostras_finais if gerador_lm.smiles_valido(smi)])

    graficos = gerar_graficos(pasta_saida, resultado_kfold, resultado_rl, melhor_arquitetura)
    for g in graficos:
        registrar(f"Gráfico: {g}")

    manifesto = {
        "versao_treino": VERSAO_TREINO,
        "dispositivo": disp.descrever(dispositivo),
        "recompensa": {
            "formula": "(w·P(ativo) + (1−w)·índice farmacocinético) × fator de massa",
            "fonte_atividade": fonte_atividade,
            "peso_atividade": args.peso_atividade,
            "peso_farmacocinetica": round(1.0 - args.peso_atividade, 4),
            "afinidade_docking": ({"alvo": oraculo_afinidade.meta.get("alvo"),
                                   "receptor": oraculo_afinidade.meta.get("receptor"),
                                   "peso": args.peso_afinidade,
                                   "formula": "(1−wa)·(fórmula acima) + wa·desejabilidade(afinidade prevista)",
                                   "natureza": "afinidade PREVISTA por substituto treinado em docking Vina, não docking real"}
                                  if oraculo_afinidade is not None else None),
            "indice_farmacocinetico": "QED 0,35 · Lipinski 0,25 · TPSA 0,20 · rotacionáveis 0,10 · logP 0,10",
            "observacao": "pesos são escolha do projeto, não resultado experimental",
        },
        "comparacao_prior_final": comparacao,
        "metricas_geracao": metricas_ger,
        "enriquecimento_admet_ai_informativo": enriquecimento,
        "dataset_extra": {"arquivos": list(args.dataset_extra), "n_moleculas": len(smiles_extras)},
        "criado_em": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dataset": {
            "nome": "leishmania_major_hts", "fonte": "PubChem BioAssay AID 1063",
            "n_total": meta["total_no_arquivo"], "n_ativos": len(smiles_ativos),
        },
        "parametros_kfold": resultado_kfold["parametros"],
        "por_arquitetura": {
            arq: {
                "dobras": dados["dobras"],
                "media": dados["media"],
            }
            for arq, dados in resultado_kfold["por_arquitetura"].items()
        },
        "melhor_arquitetura": melhor_arquitetura,
        "prior": {
            "epocas": args.epocas_final,
            "taxa_validade_amostra": len(validas_prior) / 20,
        },
        "oraculo_atividade": {
            "dobras": resultado_oraculo["dobras"],
            "media": resultado_oraculo["media"],
            "n_moleculas": resultado_oraculo["n_moleculas"],
            "n_ativos": resultado_oraculo["n_ativos"],
        },
        "reinforcement_learning": (
            {"epocas": args.epocas_rl, "historico": resultado_rl["historico"]}
            if resultado_rl else {"pulado": True}
        ),
    }
    (pasta_saida / "manifesto.json").write_text(
        json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    registrar(f"Manifesto gravado em {pasta_saida / 'manifesto.json'}")

    # -----------------------------------------------------------------
    # 7) Amostra de demonstração, para conferir a olho antes de usar.
    # -----------------------------------------------------------------
    modelo_final, vocab_final, _ = gerador_lm.carregar_modelo(
        pasta_saida, "rl", dispositivo=dispositivo,
    )
    amostras = gerador_lm.amostrar(modelo_final, vocab_final, args.n_amostra_final,
                                    tamanho_max=args.tamanho_max,
                                    dispositivo=dispositivo,
                                    semente=args.semente)
    linhas = [s for s in amostras if gerador_lm.smiles_valido(s)]
    (pasta_saida / "amostras_geradas.csv").write_text(
        "smiles\n" + "\n".join(linhas) + "\n", encoding="utf-8",
    )
    registrar(
        f"Amostra de demonstração: {len(linhas)}/{len(amostras)} SMILES válidos, "
        f"em {pasta_saida / 'amostras_geradas.csv'}"
    )
    registrar("Pronto. A abordagem de RL já está disponível no Módulo 4 – Generativo.")


if __name__ == "__main__":
    main()
