"""
backend/app/core/nucleos.py
===========================

Quantos núcleos do processador o TREINO (e os cálculos pesados) podem usar,
para não travar o resto do computador: navegador, outros programas, outro
experimento rodando junto.

Padrão: SEM mudança. ``0`` (ou nada) = todos os núcleos disponíveis ao
processo, como sempre foi. Quem quiser deixar a máquina respirar escolhe um
número menor, por ``--nucleos N`` nos scripts de ``tools/`` ou por
``GAIA_NUCLEOS=N`` no ``.env`` / na tela de Configurações (esta última vale
para as contas feitas DENTRO do servidor, como o QSAR da tela).

O que ``aplicar`` faz (cada camada cobre o que a anterior não alcança):

1. **Variáveis de ambiente** ``OMP_NUM_THREADS``, ``MKL_NUM_THREADS``,
   ``OPENBLAS_NUM_THREADS``, ``NUMEXPR_NUM_THREADS``, para o que ainda vai ser
   importado depois (filhos incluídos).
2. **Bibliotecas já carregadas**: ``threadpoolctl`` (BLAS/OpenMP do
   numpy/scikit-learn) e ``torch.set_num_threads`` (se o torch estiver
   instalado e já importado ou importável).
3. **Afinidade de CPU** (``sched_setaffinity`` no Linux; ``psutil`` no
   Windows, se instalado): o sistema operacional passa a escalonar o processo
   SÓ nos N núcleos escolhidos. É a garantia que vale para XGBoost, LightGBM,
   CatBoost, RDKit e processos filhos, que ignoram as camadas acima. Escolhem-se
   os ÚLTIMOS N núcleos permitidos (o núcleo 0 costuma ser o mais disputado
   pelo sistema). No macOS não existe afinidade: ali valem só as camadas 1 e 2
   e o ``n_jobs``, e o teto é "boa vontade" das bibliotecas, não garantia.
4. **Prioridade baixa** (opcional, ``--prioridade-baixa``): ``nice 10`` no
   Linux/macOS, ``BELOW_NORMAL`` no Windows (com ``psutil``). Complementa o
   limite de núcleos: mesmo nos núcleos escolhidos, o treino cede a vez.

Limite declarado: isto limita CPU. Não limita a memória, nem o uso da GPU
(para isso, ``--dispositivo cpu`` ou o ``CUDA_VISIBLE_DEVICES``).

Módulo da arquitetura: infraestrutura (usado por ``tools/`` e ``core/qsar``,
``core/gerador_rl``).
"""
from __future__ import annotations

import os
import sys
from typing import Any, Callable, Dict, List, Optional

_VARIAVEIS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

# Limite em vigor neste processo (0 = sem limite). Lido por ``n_jobs()``.
_limite: int = 0


def disponiveis() -> int:
    """Núcleos que ESTE processo pode usar (respeita afinidade e cgroup do
    Docker quando o sistema informa), não os da máquina."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:          # macOS e Windows
        return max(1, os.cpu_count() or 1)


def resolver(pedido: Optional[int]) -> int:
    """Converte o pedido numa quantidade válida. ``None``/0/negativo = todos;
    acima do que existe = todos (não é erro: a mesma linha de comando serve em
    máquinas diferentes)."""
    total = disponiveis()
    if not pedido or pedido <= 0:
        return total
    return min(int(pedido), total)


def n_jobs() -> int:
    """Valor para ``n_jobs=`` do scikit-learn/joblib/XGBoost: o limite em
    vigor, ou -1 (todos) se ninguém limitou. Substitui o ``n_jobs=-1`` fixo."""
    return _limite if _limite > 0 else -1


def limite_atual() -> int:
    return _limite


def _fixar_afinidade(n: int) -> str:
    """Prende o processo a N núcleos. Devolve '' se deu certo ou o motivo de
    não ter dado."""
    try:
        if hasattr(os, "sched_setaffinity"):
            permitidos = sorted(os.sched_getaffinity(0))
            if n >= len(permitidos):
                return ""
            os.sched_setaffinity(0, set(permitidos[-n:]))
            return ""
    except Exception as e:  # noqa: BLE001 — sem permissão (ex.: restrição do contêiner)
        return f"{type(e).__name__}: {e}"[:160]
    try:
        import psutil  # type: ignore
        p = psutil.Process()
        todos = p.cpu_affinity()
        if n < len(todos):
            p.cpu_affinity(sorted(todos)[-n:])
        return ""
    except ImportError:
        return "este sistema não tem afinidade de CPU (instale psutil no Windows para ter)"
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"[:160]


def _baixar_prioridade() -> str:
    try:
        if hasattr(os, "nice"):
            os.nice(10)
            return ""
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"[:160]
    try:
        import psutil  # type: ignore
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        return ""
    except ImportError:
        return "sem psutil, não dá para baixar a prioridade neste sistema"
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"[:160]


def aplicar(pedido: Optional[int] = 0, *, prioridade_baixa: bool = False,
            fixar_afinidade: bool = True,
            registrar: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Aplica o limite ao processo atual. Devolve o que de fato foi feito
    (``camadas``) e o que não foi possível (``avisos``), para o registro do
    treino dizer a verdade em vez de supor.

    ``fixar_afinidade=False`` é para o SERVIDOR web: lá limita-se só o
    ``n_jobs``/BLAS, para não estrangular a própria interface."""
    global _limite
    saida = registrar or (lambda _m: None)
    total = disponiveis()
    n = resolver(pedido)
    sem_limite = n >= total
    info: Dict[str, Any] = {"pedido": pedido or 0, "usados": n, "disponiveis": total,
                            "camadas": [], "avisos": []}
    if sem_limite and not prioridade_baixa:
        _limite = 0
        saida(f"Núcleos: todos os {total} disponíveis (nenhum limite pedido).")
        return info

    if not sem_limite:
        _limite = n
        for v in _VARIAVEIS:
            os.environ[v] = str(n)
        info["camadas"].append("variáveis de ambiente (OMP/MKL/OpenBLAS)")
        try:
            from threadpoolctl import threadpool_limits  # type: ignore
            threadpool_limits(limits=n)
            info["camadas"].append("threadpoolctl (BLAS/OpenMP)")
        except ImportError:
            info["avisos"].append("threadpoolctl ausente: BLAS já carregado pode ignorar o limite")
        except Exception as e:  # noqa: BLE001
            info["avisos"].append(f"threadpoolctl: {type(e).__name__}: {e}"[:160])
        if "torch" in sys.modules:
            try:
                sys.modules["torch"].set_num_threads(n)
                info["camadas"].append("torch.set_num_threads")
            except Exception as e:  # noqa: BLE001
                info["avisos"].append(f"torch: {type(e).__name__}: {e}"[:160])
        if fixar_afinidade:
            motivo = _fixar_afinidade(n)
            if motivo:
                info["avisos"].append(f"afinidade de CPU não aplicada ({motivo})")
            else:
                info["camadas"].append(f"afinidade de CPU ({n} núcleos)")
    if prioridade_baixa:
        motivo = _baixar_prioridade()
        if motivo:
            info["avisos"].append(f"prioridade baixa não aplicada ({motivo})")
        else:
            info["camadas"].append("prioridade baixa")

    saida(f"Núcleos: usando {n} de {total}"
          + (f" ({'; '.join(info['camadas'])})" if info["camadas"] else "") + ".")
    for a in info["avisos"]:
        saida(f"AVISO: {a}")
    return info


def aplicar_torch(registrar: Optional[Callable[[str], None]] = None) -> None:
    """Chame DEPOIS de importar o torch, se o limite já foi aplicado antes
    dele: ajusta as threads do torch (``aplicar`` só vê o torch se ele já
    estava importado)."""
    if _limite > 0:
        try:
            import torch  # type: ignore
            torch.set_num_threads(_limite)
            try:
                torch.set_num_interop_threads(max(1, min(_limite, 4)))
            except RuntimeError:
                pass  # só pode ser definido antes do primeiro uso paralelo
        except ImportError:
            return


def adicionar_argumentos(parser) -> None:
    """Acrescenta ``--nucleos`` e ``--prioridade-baixa`` a um argparse."""
    g = parser.add_argument_group("recursos do processador")
    g.add_argument("--nucleos", type=int, default=0,
                   help="Quantos núcleos do processador usar (0 = todos, o padrão). "
                        "Use um número menor para não travar outros programas. "
                        f"Esta máquina tem {disponiveis()} disponíveis.")
    g.add_argument("--prioridade-baixa", action="store_true",
                   help="Roda com prioridade baixa: o treino cede a vez a outros programas.")


def argumentos_para_filhos(args) -> List[str]:
    """Repassa ``--nucleos``/``--prioridade-baixa`` a um script filho."""
    saida: List[str] = []
    if getattr(args, "nucleos", 0):
        saida += ["--nucleos", str(args.nucleos)]
    if getattr(args, "prioridade_baixa", False):
        saida.append("--prioridade-baixa")
    return saida


def _arquivo_config():
    from pathlib import Path
    pasta = os.environ.get("CONFIG_LOCAL_DIR", "").strip()
    base = Path(pasta) if pasta else Path(__file__).resolve().parents[3] / "data" / "config"
    return base / "plataforma.json"


def da_configuracao() -> int:
    """Limite configurado FORA da linha de comando: o valor salvo pela tela de
    Configurações (``data/config/plataforma.json``, chave ``nucleos``) vale
    mais que ``GAIA_NUCLEOS`` do ``.env``, como as demais configurações da tela. 0 = sem
    limite; valor inválido = sem limite."""
    try:
        import json
        with open(_arquivo_config(), encoding="utf-8") as f:
            salvo = json.load(f).get("nucleos")
        if isinstance(salvo, int) and not isinstance(salvo, bool) and salvo > 0:
            return salvo
    except Exception:  # noqa: BLE001 — sem arquivo = sem valor salvo
        pass
    bruto = os.environ.get("GAIA_NUCLEOS", "").strip()
    try:
        return max(0, int(bruto)) if bruto else 0
    except ValueError:
        return 0
