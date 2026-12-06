"""
backend/app/core/dispositivo.py
================================

Escolha do dispositivo de cálculo (GPU ou CPU) para TODO código de treino da
GAIA que usa PyTorch. Módulo da arquitetura: Módulo 4 – Generativo (e as
ferramentas de ``tools/``).

Por que existe: o treino dos geradores rodava na CPU por padrão
(``--dispositivo cpu``), então quem tinha placa de vídeo treinava na CPU sem
saber. E trocar o padrão para ``torch.cuda.is_available()`` não bastaria,
porque essa função só confirma driver e dispositivo: ela devolve ``True``
numa placa cujos kernels não existem na roda do PyTorch instalada (placa
Blackwell, RTX 50xx, sm_120, com um PyTorch compilado só até sm_90, por
exemplo), e o erro ``no kernel image is available for execution on the
device`` só aparece no meio do treino, depois de horas de preparo. A prova
feita aqui custa microssegundos e responde de verdade.

GPU PREFERIDA, CPU PERMITIDA (3.43.0). A 3.42.0 tornou a GPU obrigatória e
foi revertida a pedido: ``auto`` (padrão) usa a GPU quando ela de fato
executa e cai para a CPU, com aviso, quando não; ``cuda`` pedido à mão faz o
mesmo (obedecer faria o treino falhar na primeira época); ``cpu`` é sempre
respeitado. O erro de CUDA no meio do trabalho volta a poder ser refeito na
CPU por quem chama (``e_erro_de_cuda``).

Limitações: a prova cobre a arquitetura e um kernel mínimo; falta de memória
da placa, por exemplo, só aparece no treino real. Partes que não têm versão
para GPU seguem na CPU de qualquer jeito — cálculo de descritores e
impressões digitais do RDKit e a inferência molécula a molécula da
recompensa — e a geração pelo servidor (``api/``), que não é treino.
"""

from __future__ import annotations

from typing import Callable, Tuple


def cuda_executa() -> Tuple[bool, str]:
    """
    Diz se a GPU **de fato executa** e, quando não executa, por quê.

    Importa o torch aqui dentro (importação tardia: o servidor sobe sem ele).
    """
    import warnings as _warnings
    try:
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            return False, "nenhuma GPU visível ao PyTorch"

        # Comparar a capacidade da placa com a lista de arquiteturas da roda
        # instalada responde "serve ou não" com certeza e dá uma mensagem que
        # diz o que instalar, em vez de um "CUDA error" genérico lá na
        # frente. O catch_warnings existe porque o próprio PyTorch emite aqui
        # um UserWarning longo em inglês; ele é trocado pela explicação
        # abaixo para a saída não ter duas mensagens dizendo a mesma coisa.
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            nome = torch.cuda.get_device_name(0)
            maior, menor = torch.cuda.get_device_capability(0)
            arquiteturas = list(torch.cuda.get_arch_list() or [])
        alvo = f"sm_{maior}{menor}"
        if arquiteturas and alvo not in arquiteturas:
            return False, (
                f"{nome} é {alvo}, e o PyTorch instalado só traz kernels para "
                f"{', '.join(arquiteturas)}. Instale a roda do PyTorch que "
                f"inclua {alvo} (veja https://pytorch.org/get-started/locally/) "
                "ou siga na CPU")

        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            a = torch.zeros(8, 8, device="cuda")
            # Multiplicar força um kernel de verdade; só alocar memória não
            # exercita o código compilado por arquitetura.
            (a @ a).sum().item()
        return True, ""
    except Exception as exc:  # noqa: BLE001 — qualquer falha aqui significa "sem GPU utilizável"
        return False, f"{type(exc).__name__}: {exc}"[:200]


def e_erro_de_cuda(exc: BaseException) -> bool:
    """Reconhece falha de GPU no meio do trabalho, para refazê-lo na CPU."""
    texto = f"{type(exc).__name__}: {exc}".lower()
    return ("cuda" in texto or "no kernel image" in texto
            or "device-side assert" in texto or "cublas" in texto
            or "out of memory" in texto)


def resolver_dispositivo(pedido: str = "auto",
                         registrar: Callable[[str], None] = print) -> str:
    """
    Transforma o que foi pedido no dispositivo que de fato será usado.

    ``auto`` (padrão) prova a GPU e usa-a quando ela executa; cai para a CPU
    quando não. ``cuda`` pedido à mão também cai, com aviso: obedecer ao
    pedido significaria falhar na primeira época e perder o treino todo.
    ``cpu`` é sempre respeitado.
    """
    pedido = (pedido or "auto").lower()
    if pedido == "cpu":
        return "cpu"
    ok, motivo = cuda_executa()
    if ok:
        return "cuda"
    if pedido == "cuda":
        registrar(f"AVISO: GPU pedida, mas ela não executa ({motivo}). Seguindo na CPU.")
    else:
        registrar(f"GPU não utilizável ({motivo}); seguindo na CPU.")
    return "cpu"


def descrever(dispositivo: str) -> str:
    """Texto curto para o log: qual placa está sendo usada."""
    if dispositivo != "cuda":
        return "CPU"
    try:
        import torch
        return f"GPU ({torch.cuda.get_device_name(0)})"
    except Exception:  # noqa: BLE001 — só enfeite de log
        return "GPU"
