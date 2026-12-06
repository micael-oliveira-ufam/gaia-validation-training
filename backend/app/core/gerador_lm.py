"""
backend/app/core/gerador_lm.py
===============================

Módulo 4 – Generativo: gerador de derivados por modelo de linguagem (LM)
sobre SMILES, treinado nas moléculas ATIVAS contra *Leishmania major* do
mesmo banco de HTS usado no Módulo 2 (``data/qsar/leishmania_major_hts.csv.gz``,
via ``app.core.qsar.carregar_conjunto``). É a abordagem alternativa à
geração por regras (substituintes no farmacóforo) já implementada em
``app/api/generative.py``; o ajuste fino por reinforcement learning fica
em ``app/core/gerador_rl.py``, que importa este módulo.

Ideia: um modelo de linguagem char-level aprende a "escrever" SMILES
imitando só as moléculas sabidamente ativas. Ele não aprende o que torna
uma molécula ativa, aprende o estilo sintático dessas moléculas, e
amostrar dele gera SMILES novos, quimicamente distintos, dentro desse
mesmo estilo. É o primeiro estágio do REINVENT (Olivecrona et al., 2017);
o ajuste fino por RL do segundo estágio é o que de fato empurra a geração
na direção de "mais provável de ser ativo".

Quatro arquiteturas, todas pequenas o bastante para treinar numa CPU comum
em minutos (e bem mais rápido numa GPU): LSTM, GRU, um Transformer causal
pequeno e uma rede convolucional causal e dilatada (CNN/TCN, ao estilo
WaveNet; o campo receptivo cresce exponencialmente com a profundidade, não
linearmente como numa RNN). A escolha entre elas não é teórica, sai de
validação cruzada k-fold (``validar_k_fold``): cada uma treina e é avaliada
em k dobras, e a que tiver melhor acurácia média de previsão do próximo
caractere (com o desvio entre dobras, para não confundir sorte de divisão
com desempenho real) é a escolhida para treinar na base inteira e seguir
para o ajuste fino.

Sobre o VAE (Gómez-Bombarelli et al., *ACS Cent Sci*, 2018): a lista antes
o incluía, mas SEM implementação aqui — o treinador de produção, com a lista
padrão, quebrava em ``AssertionError`` ao chegar nele. O VAE só existia no
treinador experimental, hoje fundido a este. Ele precisa de laço de treino
próprio (encoder, latente, decoder) e não serve à geração por continuação de
prefixo que a plataforma usa, então ficou de fora até haver pedido e
implementação de verdade.

Limitação a ter em mente, a mesma já registrada em ``app/core/qsar.py``
sobre o mesmo banco: os rótulos vêm de triagem de ponto único (HTS), sem
confirmação por curva dose-resposta, e "ativo" aqui quer dizer "acerto de
triagem", não "composto validado". O modelo aprende o estilo estrutural
desse conjunto, com as mesmas limitações que ele carrega.

Módulo da arquitetura: Módulo 4 – Generativo
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rdkit import Chem

from app.core import ambiente
from app.core.dispositivo import resolver_dispositivo

# ---------------------------------------------------------------------
# Onde os modelos treinados e os relatórios de treino são gravados.
# Configurável (mesma convenção de app/core/qsar.py), para quem quiser os
# artefatos fora da árvore do repositório.
# ---------------------------------------------------------------------
PASTA_MODELOS = ambiente.pasta("GERADOR_RL_DIR", "data/generative_rl")

TOKEN_PAD = "<pad>"
TOKEN_BOS = "<bos>"
TOKEN_EOS = "<eos>"

ARQUITETURAS_DISPONIVEIS = ("lstm", "gru", "transformer", "cnn")

# Arquiteturas autorregressivas (causais): mesma interface
# ``forward(x) -> logits`` e os mesmos treinar_epoca/avaliar/amostrar.
ARQUITETURAS_CAUSAIS = ("lstm", "gru", "transformer", "cnn")


def _torch():
    """
    Importação tardia: só quem for treinar ou gerar pela abordagem de RL
    precisa de PyTorch. O resto da plataforma sobe sem ele. Ele já vem
    junto do admet-ai (veja requirements.txt); esta função só existe para
    dar um erro compreensível se, por algum motivo, não estiver presente.
    """
    try:
        import torch  # noqa: F401
        return torch
    except ImportError as e:
        raise RuntimeError(
            "PyTorch não está instalado. Ele já é uma dependência indireta "
            "da plataforma via admet-ai (veja requirements.txt); rode o "
            "instalador de novo ou, à mão, `pip install torch`."
        ) from e


# Nome público: ``gerador_rl.py`` (ajuste fino por RL) usa o mesmo modelo
# de linguagem definido aqui e precisa do mesmo torch importado sob demanda.
torch_ou_erro = _torch


def smiles_valido(smiles: str) -> bool:
    """Só verifica se o RDKit consegue interpretar a string. Não diz nada
    sobre atividade biológica nem sobre ser sintetizável."""
    if not smiles:
        return False
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol is not None
    except Exception:
        return False


# =============================================================================
# Vocabulário
# =============================================================================

# Gramática completa de SMILES (OpenSMILES), caractere a caractere: letras
# (símbolos de todos os elementos, `Cl`, `Br`, `Na`, `Se`, aromáticos `c n o s
# p`, `H` explícito), dígitos (anéis, cargas, isótopos), `%` (anéis ≥ 10),
# ligações (`- = # $ : / \\`), estereoquímica tetraédrica (`@`, `@@`) e de
# dupla (`/`, `\\`), cargas (`+ -`), ramos, colchetes, `.` (sais) e `*`.
CARACTERES_SMILES = (
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    "()[]=#$:-+.%@/\\*"
)


class Vocabulario:
    """
    Vocabulário char-level: cada caractere do alfabeto SMILES observado no
    conjunto de treino vira um token, mais três especiais (padding, início
    e fim de sequência). Simples de propósito — um tokenizador por
    sub-palavras (BPE, SentencePiece) ganharia pouco em sequências deste
    tamanho e complicaria o `salvar`/`carregar` que a plataforma precisa
    fazer entre o treino local e a geração pela API.
    """

    def __init__(self, itos: List[str]):
        self.itos = itos
        self.stoi = {c: i for i, c in enumerate(itos)}

    @classmethod
    def a_partir_de(cls, smiles_lista: Sequence[str],
                    completo: bool = True) -> "Vocabulario":
        """
        ``completo=True`` (padrão, desde a 3.45.0) junta aos caracteres
        vistos nos dados o conjunto ``CARACTERES_SMILES``: toda a gramática
        de SMILES (estereoquímica ``@ @@ / \\``, cargas, isótopos, fechamento
        de anel ``%nn``, átomos entre colchetes, ligações aromáticas e
        qualquer símbolo de elemento). Antes o vocabulário era só o que o
        HTS tinha, e o HTS não traz estereoquímica: uma molécula como o
        lupeol (8 centros) nunca cabia no modelo e a geração por RL era
        pulada. ``completo=False`` reproduz o comportamento antigo.
        """
        chars = set(CARACTERES_SMILES) if completo else set()
        for s in smiles_lista:
            chars.update(s)
        especiais = [TOKEN_PAD, TOKEN_BOS, TOKEN_EOS]
        return cls(especiais + sorted(chars))

    def __len__(self) -> int:
        return len(self.itos)

    def codificar(self, smiles: str, tamanho_max: int) -> List[int]:
        ids = ([self.stoi[TOKEN_BOS]]
               + [self.stoi.get(c, self.stoi[TOKEN_PAD]) for c in smiles]
               + [self.stoi[TOKEN_EOS]])
        ids = ids[:tamanho_max]
        ids += [self.stoi[TOKEN_PAD]] * (tamanho_max - len(ids))
        return ids

    def decodificar(self, ids: Sequence[int]) -> str:
        pad, bos, eos = self.stoi[TOKEN_PAD], self.stoi[TOKEN_BOS], self.stoi[TOKEN_EOS]
        letras = []
        for i in ids:
            i = int(i)
            if i == eos:
                break
            if i in (pad, bos):
                continue
            if 0 <= i < len(self.itos):
                letras.append(self.itos[i])
        return "".join(letras)

    def salvar(self, caminho: Path) -> None:
        caminho.write_text(
            json.dumps({"itos": self.itos}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def carregar(cls, caminho: Path) -> "Vocabulario":
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        return cls(dados["itos"])


# =============================================================================
# Arquiteturas
# =============================================================================

def construir_modelo(arquitetura: str, tamanho_vocab: int, dim_emb: int = 128,
                      dim_oculta: int = 256, camadas: int = 2, cabecas: int = 4):
    """
    Devolve um ``nn.Module`` com uma interface comum:
    ``forward(x) -> logits`` de formato (lote, posição, vocabulário), sempre
    causal (a posição i só vê i para trás), para que ``treinar_epoca``,
    ``avaliar`` e ``amostrar`` sirvam para as três arquiteturas sem
    distinção de caso.
    """
    torch = _torch()
    import torch.nn as nn

    if arquitetura not in ARQUITETURAS_DISPONIVEIS:
        raise ValueError(
            f"Arquitetura desconhecida: {arquitetura!r}. "
            f"Use uma de {ARQUITETURAS_DISPONIVEIS}."
        )

    if arquitetura in ("lstm", "gru"):
        classe_rnn = nn.LSTM if arquitetura == "lstm" else nn.GRU

        class ModeloRecorrente(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(tamanho_vocab, dim_emb, padding_idx=0)
                self.rnn = classe_rnn(dim_emb, dim_oculta, num_layers=camadas,
                                       batch_first=True)
                self.saida = nn.Linear(dim_oculta, tamanho_vocab)

            def forward(self, x):
                e = self.emb(x)
                h, _ = self.rnn(e)
                return self.saida(h)

        return ModeloRecorrente()

    # Transformer causal pequeno. A máscara triangular é recriada a cada
    # chamada porque o comprimento da sequência muda (treino em lotes de
    # comprimento fixo, geração passo a passo com sequência crescente).
    class ModeloTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(tamanho_vocab, dim_emb, padding_idx=0)
            self.pos = nn.Embedding(512, dim_emb)
            camada = nn.TransformerEncoderLayer(
                d_model=dim_emb, nhead=cabecas, dim_feedforward=dim_emb * 4,
                batch_first=True, activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(camada, num_layers=camadas)
            self.saida = nn.Linear(dim_emb, tamanho_vocab)

        def forward(self, x):
            torch_ = _torch()
            tam_seq = x.size(1)
            posicoes = torch_.arange(tam_seq, device=x.device).unsqueeze(0)
            e = self.emb(x) + self.pos(posicoes)
            mascara = nn.Transformer.generate_square_subsequent_mask(tam_seq).to(x.device)
            h = self.encoder(e, mask=mascara, is_causal=True)
            return self.saida(h)

    if arquitetura == "transformer":
        return ModeloTransformer()

    import torch.nn.functional as F

    class BlocoResidualCausal(nn.Module):
        """
        Um bloco de uma rede convolucional causal e dilatada (TCN, ao
        estilo WaveNet: Oord et al., 2016): duas convoluções 1D com a
        MESMA dilatação, seguidas de um recorte ("chomp") que descarta as
        últimas posições geradas pelo preenchimento simétrico do PyTorch —
        sem isso, a posição i enxergaria também posições depois dela, o
        que não é causal.
        """

        def __init__(self, canais: int, kernel: int, dilatacao: int):
            super().__init__()
            self.pad = (kernel - 1) * dilatacao
            self.conv1 = nn.Conv1d(canais, canais, kernel,
                                    dilation=dilatacao, padding=self.pad)
            self.conv2 = nn.Conv1d(canais, canais, kernel,
                                    dilation=dilatacao, padding=self.pad)
            self.norma = nn.GroupNorm(1, canais)

        def forward(self, x):
            h = F.relu(self.conv1(x)[:, :, :-self.pad])
            h = F.relu(self.conv2(h)[:, :, :-self.pad])
            return self.norma(x + h)

    class ModeloCNN(nn.Module):
        """
        Dilatação dobrando a cada camada (1, 2, 4, 8, ...): o campo
        receptivo cresce exponencialmente com a profundidade, não
        linearmente como numa RNN — pega uma dependência de longo alcance
        (como fechar, muitos caracteres depois, um anel aberto no início
        do SMILES) com poucas camadas. Sem recorrência, os passos de tempo
        processam em paralelo no treino, o que costuma treinar mais rápido
        que LSTM/GRU no mesmo hardware.
        """

        def __init__(self):
            super().__init__()
            canais = dim_oculta
            self.emb = nn.Embedding(tamanho_vocab, dim_emb, padding_idx=0)
            self.entrada = nn.Conv1d(dim_emb, canais, 1)
            self.blocos = nn.ModuleList([
                BlocoResidualCausal(canais, kernel=3, dilatacao=2 ** i)
                for i in range(camadas + 2)   # mais camadas: cada uma enxerga
                                               # menos de cada vez que uma RNN
            ])
            self.saida = nn.Linear(canais, tamanho_vocab)

        def forward(self, x):
            h = self.emb(x).transpose(1, 2)       # (lote, canais, posição)
            h = self.entrada(h)
            for bloco in self.blocos:
                h = bloco(h)
            h = h.transpose(1, 2)                 # (lote, posição, canais)
            return self.saida(h)

    if arquitetura == "cnn":
        return ModeloCNN()

    raise AssertionError(f"arquitetura causal sem construtor: {arquitetura!r}")


# =============================================================================
# Aumento com estereoquímica (para o modelo conhecer `@`, `@@`, `/`, `\\`)
# =============================================================================

def aumentar_com_estereoquimica(smiles_lista: Sequence[str], fracao: float = 0.5,
                                semente: int = 42,
                                registrar: Callable[[str], None] = print) -> List[str]:
    """
    Devolve SMILES EXTRAS: para uma fração das moléculas que têm centros
    estereogênicos ou duplas E/Z sem configuração definida, escreve uma das
    configurações possíveis (sorteada), no mesmo estilo Kekulé dos dados.

    Para que serve, e o que NÃO é: o banco de HTS não traz estereoquímica,
    então sem isto o modelo nunca viu `@` nem `/` e não saberia ler a
    molécula de partida do usuário (um produto natural com 8 centros, por
    exemplo) como prefixo. Isto ensina a SINTAXE da estereoquímica. NÃO
    ensina que uma configuração é mais ativa que outra: a configuração
    sorteada é arbitrária e o rótulo de atividade do HTS não a distingue. Por
    isso o aumento entra só no treino, nunca na validação (o k-fold continua
    medindo SMILES planos, sem vazamento de cópias).
    """
    import random
    from rdkit import Chem, RDLogger
    from rdkit.Chem.EnumerateStereoisomers import (
        EnumerateStereoisomers, StereoEnumerationOptions)

    RDLogger.DisableLog("rdApp.*")
    rng = random.Random(semente)
    extras: List[str] = []
    candidatos = 0
    for smi in smiles_lista:
        if rng.random() > fracao:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            opcoes = StereoEnumerationOptions(
                onlyUnassigned=True, unique=True, maxIsomers=8,
                rand=rng.randint(0, 2**31 - 1), tryEmbedding=False)
            isomeros = list(EnumerateStereoisomers(mol, options=opcoes))
        except Exception:  # noqa: BLE001
            continue
        if not isomeros:
            continue
        iso = rng.choice(isomeros)
        try:
            Chem.Kekulize(iso, clearAromaticFlags=True)
            novo = Chem.MolToSmiles(iso, kekuleSmiles=True)
        except Exception:  # noqa: BLE001
            continue
        if "@" in novo or "/" in novo or "\\" in novo:
            candidatos += 1
            extras.append(novo)
    registrar(f"  aumento estereoquímico: {len(extras)} SMILES extras "
              f"(de {len(smiles_lista)} moléculas, fração {fracao:.0%})")
    return extras


# =============================================================================
# Treino supervisionado (pré-treino de linguagem)
# =============================================================================

def _dataset_smiles(smiles_lista: Sequence[str], vocab: Vocabulario, tamanho_max: int):
    torch = _torch()
    from torch.utils.data import Dataset

    codificados = [vocab.codificar(s, tamanho_max) for s in smiles_lista]

    class DatasetSMILES(Dataset):
        def __len__(self):
            return len(codificados)

        def __getitem__(self, idx):
            ids = codificados[idx]
            entrada = torch.tensor(ids[:-1], dtype=torch.long)
            alvo = torch.tensor(ids[1:], dtype=torch.long)
            return entrada, alvo

    return DatasetSMILES()


def treinar_epoca(modelo, carregador, otimizador, dispositivo="cpu") -> Tuple[float, float]:
    """Uma passada de treino. Devolve (perda média por token, acurácia de
    previsão do próximo caractere), ambas ignorando as posições de
    padding — sem isso, um SMILES curto num lote de sequências longas
    infla a acurácia só de acertar `<pad>` repetidamente."""
    torch = _torch()
    import torch.nn.functional as F

    modelo.train()
    perda_total, tokens_total, acertos = 0.0, 0, 0
    for entrada, alvo in carregador:
        entrada, alvo = entrada.to(dispositivo), alvo.to(dispositivo)
        logits = modelo(entrada)
        perda = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), alvo.reshape(-1), ignore_index=0,
        )
        otimizador.zero_grad()
        perda.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
        otimizador.step()

        mascara = alvo != 0
        n_tok = int(mascara.sum().item())
        acertos += int(((logits.argmax(-1) == alvo) & mascara).sum().item())
        tokens_total += n_tok
        perda_total += perda.item() * n_tok

    return (perda_total / max(1, tokens_total), acertos / max(1, tokens_total))


def avaliar(modelo, carregador, dispositivo="cpu") -> Dict[str, float]:
    """Mesmas métricas de ``treinar_epoca``, sem atualizar os pesos, mais a
    perplexidade (exp da perda média): um jeito mais intuitivo de ler a
    perda de um modelo de linguagem, "quantos caracteres o modelo hesita
    em média a cada posição"."""
    torch = _torch()
    import torch.nn.functional as F

    modelo.eval()
    perda_total, tokens_total, acertos = 0.0, 0, 0
    with torch.no_grad():
        for entrada, alvo in carregador:
            entrada, alvo = entrada.to(dispositivo), alvo.to(dispositivo)
            logits = modelo(entrada)
            perda = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), alvo.reshape(-1),
                ignore_index=0, reduction="sum",
            )
            mascara = alvo != 0
            acertos += int(((logits.argmax(-1) == alvo) & mascara).sum().item())
            tokens_total += int(mascara.sum().item())
            perda_total += perda.item()

    perda_media = perda_total / max(1, tokens_total)
    return {
        "perda": perda_media,
        "perplexidade": math.exp(min(20.0, perda_media)),
        "acuracia_token": acertos / max(1, tokens_total),
    }


def amostrar(modelo, vocab: Vocabulario, n: int, tamanho_max: int = 120,
             temperatura: float = 1.0, dispositivo: str = "cpu",
             semente: Optional[int] = None) -> List[str]:
    """
    Gera ``n`` SMILES amostrando caractere a caractere. A cada passo, o
    modelo vê a sequência inteira gerada até ali (simples e correto para
    as três arquiteturas, inclusive o Transformer, que não tem estado
    oculto para reaproveitar entre passos); o custo é O(comprimento²), sem
    problema para SMILES curtos e os tamanhos de lote usados aqui.
    """
    torch = _torch()
    import torch.nn.functional as F

    if semente is not None:
        torch.manual_seed(semente)

    modelo.eval()
    bos, eos = vocab.stoi[TOKEN_BOS], vocab.stoi[TOKEN_EOS]
    resultados = []
    with torch.no_grad():
        for _ in range(n):
            ids = [bos]
            for _passo in range(tamanho_max):
                x = torch.tensor([ids], dtype=torch.long, device=dispositivo)
                logits = modelo(x)
                proximo = logits[0, -1] / max(1e-6, temperatura)
                probs = F.softmax(proximo, dim=-1)
                escolhido = int(torch.multinomial(probs, 1).item())
                if escolhido == eos:
                    break
                ids.append(escolhido)
            resultados.append(vocab.decodificar(ids))
    return resultados


# =============================================================================
# Validação cruzada k-fold e comparação de arquiteturas
# =============================================================================

def _agregar(metricas_por_dobra: List[Dict[str, float]],
             chaves: Sequence[str]) -> Dict[str, Dict[str, float]]:
    saida = {}
    for chave in chaves:
        valores = [m[chave] for m in metricas_por_dobra]
        saida[chave] = {
            "media": statistics.fmean(valores),
            "desvio_padrao": statistics.pstdev(valores) if len(valores) > 1 else 0.0,
        }
    return saida


def validar_k_fold(
    smiles_ativos: Sequence[str],
    arquiteturas: Sequence[str] = ARQUITETURAS_DISPONIVEIS,
    k: int = 5,
    epocas: int = 15,
    tamanho_max: int = 100,
    tamanho_lote: int = 64,
    taxa_aprendizado: float = 1e-3,
    semente: int = 42,
    n_amostras_validade: int = 100,
    dispositivo: str = "auto",
    registrar: Callable[[str], None] = print,
    aumento_estereo: float = 0.0,
) -> Dict[str, Any]:
    """
    Para cada arquitetura em ``arquiteturas``: treina em k-1 dobras e
    valida na dobra restante, k vezes, e agrega perda, perplexidade,
    acurácia de token e taxa de validade química (SMILES amostrados do
    modelo da dobra que o RDKit consegue interpretar) em média ± desvio
    padrão entre as k dobras. Isso é o que dá um número de acurácia
    comparável entre arquiteturas, e não um resultado que muda conforme a
    sorte de uma única divisão treino/validação.

    Devolve um dicionário com o vocabulário (compartilhado entre
    arquiteturas e dobras, construído na base inteira de ativos para que
    nenhum caractere fique fora do vocabulário em nenhuma dobra), os
    resultados por arquitetura e a arquitetura de melhor acurácia média.
    """
    torch = _torch()
    from torch.utils.data import DataLoader
    from sklearn.model_selection import KFold

    # "auto" prova a GPU e usa-a; cai para a CPU, com aviso, quando ela não
    # executa (3.43.0 reverteu a GPU obrigatória da 3.42.0, a pedido).
    dispositivo = resolver_dispositivo(dispositivo, registrar)
    smiles_ativos = list(smiles_ativos)
    vocab = Vocabulario.a_partir_de(smiles_ativos)
    kf = KFold(n_splits=k, shuffle=True, random_state=semente)
    indices = list(range(len(smiles_ativos)))

    resultado_por_arquitetura: Dict[str, Any] = {}
    for arquitetura in arquiteturas:
        registrar(f"== Arquitetura: {arquitetura} ==")
        metricas_dobras = []
        for i_dobra, (idx_treino, idx_val) in enumerate(kf.split(indices), start=1):
            treino = [smiles_ativos[i] for i in idx_treino]
            val = [smiles_ativos[i] for i in idx_val]
            if aumento_estereo > 0:
                # só o treino é aumentado; a validação fica plana (sem vazamento)
                treino = treino + aumentar_com_estereoquimica(
                    treino, aumento_estereo, semente + i_dobra, registrar)

            dl_treino = DataLoader(
                _dataset_smiles(treino, vocab, tamanho_max),
                batch_size=tamanho_lote, shuffle=True,
            )
            dl_val = DataLoader(
                _dataset_smiles(val, vocab, tamanho_max), batch_size=tamanho_lote,
            )

            modelo = construir_modelo(arquitetura, len(vocab)).to(dispositivo)
            otimizador = torch.optim.Adam(modelo.parameters(), lr=taxa_aprendizado)
            for _ep in range(epocas):
                treinar_epoca(modelo, dl_treino, otimizador, dispositivo)

            metricas = avaliar(modelo, dl_val, dispositivo)
            amostras = amostrar(modelo, vocab, n_amostras_validade,
                                 tamanho_max=tamanho_max, dispositivo=dispositivo,
                                 semente=semente + i_dobra)
            validas = [s for s in amostras if smiles_valido(s)]
            metricas["taxa_validade"] = len(validas) / max(1, len(amostras))
            metricas["dobra"] = i_dobra
            metricas_dobras.append(metricas)
            registrar(
                f"  dobra {i_dobra}/{k}: perda={metricas['perda']:.3f} "
                f"acurácia={metricas['acuracia_token']:.1%} "
                f"validade={metricas['taxa_validade']:.1%}"
            )

        agregada = _agregar(
            metricas_dobras, ["perda", "perplexidade", "acuracia_token", "taxa_validade"],
        )
        resultado_por_arquitetura[arquitetura] = {
            "dobras": metricas_dobras, "media": agregada,
        }

    melhor = max(
        resultado_por_arquitetura,
        key=lambda a: resultado_por_arquitetura[a]["media"]["acuracia_token"]["media"],
    )
    return {
        "vocabulario": vocab,
        "por_arquitetura": resultado_por_arquitetura,
        "melhor_arquitetura": melhor,
        "parametros": {
            "k": k, "epocas": epocas, "tamanho_max": tamanho_max,
            "tamanho_lote": tamanho_lote, "taxa_aprendizado": taxa_aprendizado,
            "semente": semente, "n_moleculas": len(smiles_ativos),
            "aumento_estereo": aumento_estereo,
        },
    }


def treinar_modelo_final(smiles_ativos: Sequence[str], arquitetura: str,
                          vocab: Vocabulario, epocas: int = 30,
                          tamanho_max: int = 100, tamanho_lote: int = 64,
                          taxa_aprendizado: float = 1e-3, dispositivo: str = "auto",
                          registrar: Callable[[str], None] = print,
                          aumento_estereo: float = 0.0, semente: int = 42):
    """Depois do k-fold escolher a arquitetura, treina ela de novo, agora
    na base inteira de ativos (sem separar dobra de validação, porque a
    decisão de qual arquitetura usar já foi tomada)."""
    torch = _torch()
    from torch.utils.data import DataLoader

    dispositivo = resolver_dispositivo(dispositivo, registrar)
    modelo = construir_modelo(arquitetura, len(vocab)).to(dispositivo)
    otimizador = torch.optim.Adam(modelo.parameters(), lr=taxa_aprendizado)
    base = list(smiles_ativos)
    if aumento_estereo > 0:
        base = base + aumentar_com_estereoquimica(base, aumento_estereo, semente, registrar)
    dl = DataLoader(
        _dataset_smiles(base, vocab, tamanho_max),
        batch_size=tamanho_lote, shuffle=True,
    )
    for ep in range(1, epocas + 1):
        perda, acc = treinar_epoca(modelo, dl, otimizador, dispositivo)
        if ep % max(1, epocas // 10) == 0 or ep == epocas:
            registrar(f"  época {ep}/{epocas}: perda={perda:.3f} acurácia={acc:.1%}")
    return modelo


# =============================================================================
# Persistência
# =============================================================================

def salvar_modelo(modelo, vocab: Vocabulario, arquitetura: str, pasta: Path,
                   nome: str) -> None:
    torch = _torch()
    pasta.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"arquitetura": arquitetura, "state_dict": modelo.state_dict()},
        pasta / f"{nome}.pt",
    )
    vocab.salvar(pasta / f"{nome}.vocab.json")


def carregar_modelo(pasta: Path, nome: str, dispositivo: str = "cpu"):
    torch = _torch()
    caminho_modelo = pasta / f"{nome}.pt"
    caminho_vocab = pasta / f"{nome}.vocab.json"
    if not caminho_modelo.is_file() or not caminho_vocab.is_file():
        raise FileNotFoundError(
            f"Não há modelo treinado em {pasta} com o nome '{nome}'. "
            "Rode tools/treinar_gerador_derivados.py antes de usar a "
            "abordagem de reinforcement learning."
        )
    # weights_only=True: o ponto de controle guarda só o nome da
    # arquitetura (str) e o state_dict (tensores), que a trava aceita.
    # Sem ela, carregar um .pt vindo de fora executa pickle arbitrário.
    dados = torch.load(caminho_modelo, map_location=dispositivo,
                       weights_only=True)
    vocab = Vocabulario.carregar(caminho_vocab)
    modelo = construir_modelo(dados["arquitetura"], len(vocab)).to(dispositivo)
    modelo.load_state_dict(dados["state_dict"])
    modelo.eval()
    return modelo, vocab, dados["arquitetura"]


# =============================================================================
# Geração condicionada à molécula de partida
# =============================================================================

def amostrar_continuacoes(modelo, vocab: Vocabulario, prefixo: str, n: int,
                           max_novos: int = 30, temperatura: float = 1.0,
                           ate_fechar_ramo: bool = False,
                           dispositivo: str = "cpu") -> List[Optional[str]]:
    """
    Continua um prefixo de SMILES, em vez de começar do zero.

    É o que permite ao modelo de linguagem decorar uma molécula que já
    existe sem reescrevê-la: quem chama fornece o começo do SMILES da
    molécula de partida e o modelo só escreve o que vem depois.

    Com ``ate_fechar_ramo=True`` o prefixo termina num ``(`` recém-aberto e
    a geração para quando o parêntese é fechado, devolvendo o texto do ramo
    já com o ``)`` final. Quem chama então cola o resto do SMILES original
    depois dele, o que deixa a molécula de partida intacta por construção.
    Continuação que não fechou o ramo dentro de ``max_novos`` tokens vem
    como ``None``. Sem essa opção, a geração termina em ``<eos>``.
    Caractere do prefixo fora do vocabulário: todas as saídas são ``None``.
    """
    torch = _torch()
    import torch.nn.functional as F

    if any(c not in vocab.stoi for c in prefixo):
        return [None] * n

    modelo.eval()
    bos, eos = vocab.stoi[TOKEN_BOS], vocab.stoi[TOKEN_EOS]
    base = [bos] + [vocab.stoi[c] for c in prefixo]
    saidas: List[Optional[str]] = []
    with torch.no_grad():
        for _ in range(n):
            ids = list(base)
            texto: List[str] = []
            profundidade = 1 if ate_fechar_ramo else 0
            resultado: Optional[str] = None
            for _passo in range(max_novos):
                x = torch.tensor([ids], dtype=torch.long, device=dispositivo)
                logits = modelo(x)[0, -1] / max(1e-6, temperatura)
                escolhido = int(torch.multinomial(F.softmax(logits, dim=-1), 1).item())
                if escolhido == eos:
                    if not ate_fechar_ramo:
                        resultado = "".join(texto)
                    break
                if escolhido == vocab.stoi[TOKEN_PAD] or escolhido == bos:
                    break
                ids.append(escolhido)
                letra = vocab.itos[escolhido]
                texto.append(letra)
                if ate_fechar_ramo:
                    profundidade += letra.count("(") - letra.count(")")
                    if profundidade == 0:
                        resultado = "".join(texto)
                        break
            saidas.append(resultado)
    return saidas
