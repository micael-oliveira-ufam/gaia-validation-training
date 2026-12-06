#!/usr/bin/env python3
"""
tools/criar_ambientes.py
========================

Cria um ambiente virtual ISOLADO para cada código de treino da GAIA
(``envs/<nome>/requirements.txt`` → ``envs/.venvs/<nome>``), para que versões
de uma biblioteca não briguem com as de outra (o pip tentando trocar o torch,
o ``numpy<2`` do ADMET-AI contra o resto, etc.).

GPU primeiro: o PyTorch é instalado da roda CUDA que serve à sua placa,
escolhida pela versão de CUDA que o ``nvidia-smi`` informa:

    CUDA do driver ≥ 13.0 → cu130 | ≥ 12.8 → cu128 | ≥ 12.6 → cu126
    abaixo disso, ou sem placa → roda de CPU (com aviso)

``--cuda cu126`` (ou outra) força a roda; ``--cuda cpu`` força CPU. Placas
Blackwell (RTX 50xx) exigem cu128 ou superior.

Nada aqui é baixado sem você pedir: o comando mostra o que fará, e ``--simular``
só imprime os comandos. Uso:

    python tools/criar_ambientes.py [nome ...] [--cuda auto|cpu|cuXXX]
                                    [--python python3.12] [--recriar]
                                    [--simular] [--listar] [--verificar] [--qualquer-python]
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ENVS = RAIZ / "envs"
VENVS = ENVS / ".venvs"
MARCA = ".gaia_pronto"

# Quais ambientes precisam de PyTorch (e, portanto, da roda CUDA escolhida).
USA_TORCH = {"preparo": False, "afinidade": True, "qsar": True, "gerador": True}
# Teste de importação de cada ambiente (`--verificar`).
IMPORTS = {
    "preparo": ["numpy", "pandas", "openpyxl", "rdkit"],
    "afinidade": ["numpy", "pandas", "sklearn", "xgboost", "rdkit", "torch"],
    "qsar": ["numpy", "pandas", "sklearn", "xgboost", "lightgbm", "catboost", "shap", "rdkit", "torch"],
    "gerador": ["numpy", "pandas", "sklearn", "xgboost", "rdkit", "torch"],
}


def nomes_disponiveis():
    return sorted(p.name for p in ENVS.iterdir() if (p / "requirements.txt").exists())


def python_do_ambiente(nome: str) -> Path:
    base = VENVS / nome
    return base / ("Scripts/python.exe" if sys.platform.startswith("win") else "bin/python")


def cuda_do_driver():
    """Versão de CUDA que o driver suporta (tupla) ou None, lida do nvidia-smi."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        saida = subprocess.run([exe], capture_output=True, text=True, timeout=20).stdout
    except Exception:  # noqa: BLE001
        return None
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", saida)
    return (int(m.group(1)), int(m.group(2))) if m else None


def escolher_roda(pedido: str):
    """(sufixo do índice do PyTorch, explicação). Sufixo 'cpu' = roda de CPU."""
    if pedido != "auto":
        return pedido, f"escolhida por você (--cuda {pedido})"
    v = cuda_do_driver()
    if v is None:
        return "cpu", "nenhuma GPU NVIDIA detectada (nvidia-smi ausente ou sem resposta)"
    for minimo, sufixo in (((13, 0), "cu130"), ((12, 8), "cu128"), ((12, 6), "cu126")):
        if v >= minimo:
            return sufixo, f"driver com CUDA {v[0]}.{v[1]}"
    return "cpu", (f"driver com CUDA {v[0]}.{v[1]}, abaixo do mínimo das rodas atuais (12.6); "
                   "atualize o driver ou use --cuda cuXXX à mão")


def localizar_python(pedido: str | None, qualquer: bool = False):
    """Interpretador 3.10–3.12 para criar os ambientes (numpy<2 não tem roda no 3.13)."""
    candidatos = [pedido] if pedido else ["python3.12", "python3.11", "python3.10", sys.executable, "python3"]
    for c in candidatos:
        exe = shutil.which(c) if c and not Path(c).exists() else c
        if not exe:
            continue
        try:
            v = subprocess.run([exe, "-c", "import sys;print(sys.version_info[:2])"],
                               capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:  # noqa: BLE001
            continue
        m = re.match(r"\((\d+), (\d+)\)", v)
        if m and (qualquer or (3, 10) <= (int(m.group(1)), int(m.group(2))) <= (3, 12)):
            return exe
    return None


def rodar(cmd, simular):
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    if simular:
        return 0
    return subprocess.call([str(c) for c in cmd])


def _conferir_arquitetura(py, sufixo):
    """Avisa (e tenta uma roda mais nova) se o PyTorch instalado não cobre a GPU.

    Placas RTX 50 (sm_120) exigem roda cu128 ou superior; uma roda mais antiga
    (ou a do PyPI de uma versão antiga) instala sem erro e só falha no treino.
    """
    cod = ("import warnings;warnings.simplefilter('ignore')\n"
           "import torch\n"
           "if not torch.cuda.is_available(): print('SEMGPU')\n"
           "else:\n"
           "    a,b=torch.cuda.get_device_capability(0)\n"
           "    print('OK' if f'sm_{a}{b}' in torch.cuda.get_arch_list() else f'FALTA sm_{a}{b} '+','.join(torch.cuda.get_arch_list()))\n")
    r = subprocess.run([str(py), "-c", cod], capture_output=True, text=True)
    saida = (r.stdout or "").strip().splitlines()[-1:] or [""]
    if not saida[0].startswith("FALTA"):
        return
    print(f"  [!] O PyTorch instalado não cobre a sua placa ({saida[0]}).", flush=True)
    for novo in ("cu128", "cu130"):
        if sufixo != "cpu" and novo <= sufixo:
            continue
        print(f"  [!] Tentando a roda {novo}.", flush=True)
        if rodar([py, "-m", "pip", "install", "--upgrade", "--force-reinstall", "torch",
                  "--index-url", f"https://download.pytorch.org/whl/{novo}"], False) == 0:
            r = subprocess.run([str(py), "-c", cod], capture_output=True, text=True)
            if (r.stdout or "").strip().endswith("OK"):
                print(f"  Placa reconhecida com a roda {novo}.", flush=True)
                return
    print("  [!] Segue sem cobrir a placa: o treino usará a CPU. "
          "Tente: python tools/criar_ambientes.py <nome> --recriar --cuda cu128", flush=True)


def criar(nome, sufixo, py_base, recriar, simular) -> bool:
    destino = VENVS / nome
    if destino.exists() and recriar and not simular:
        shutil.rmtree(destino)
    if not destino.exists():
        if rodar([py_base, "-m", "venv", destino], simular) != 0:
            return False
    py = python_do_ambiente(nome)
    if rodar([py, "-m", "pip", "install", "--upgrade", "pip"], simular) != 0:
        return False
    if USA_TORCH.get(nome):
        indice = ("https://download.pytorch.org/whl/cpu" if sufixo == "cpu"
                  else f"https://download.pytorch.org/whl/{sufixo}")
        if rodar([py, "-m", "pip", "install", "torch", "--index-url", indice], simular) != 0:
            # Rede que bloqueia download.pytorch.org (firewall, proxy corporativo):
            # o PyPI também publica o torch (no Linux, com CUDA embutida).
            print(f"  [!] Não consegui o PyTorch de {indice}; tentando o PyPI.", flush=True)
            if rodar([py, "-m", "pip", "install", "torch"], simular) != 0:
                print("  [!] Falhou instalar o PyTorch.", flush=True)
                return False
    if USA_TORCH.get(nome) and not simular:
        _conferir_arquitetura(py, sufixo)
    ok = rodar([py, "-m", "pip", "install", "-r", ENVS / nome / "requirements.txt"], simular) == 0
    # Marca só o ambiente que terminou inteiro: um criado pela metade (torch que
    # não baixou, por exemplo) não pode ser tomado por pronto pelo orquestrador.
    if ok and not simular:
        (destino / MARCA).write_text("ok\n")
    return ok


def listar():
    for n in nomes_disponiveis():
        py = python_do_ambiente(n)
        pronto = py.exists() and (VENVS / n / MARCA).exists()
        estado = "pronto" if pronto else ("incompleto" if py.exists() else "não criado")
        print(f"  {n:<10s} {estado:<12s} {py if py.exists() else ''}")


def verificar(nomes) -> int:
    falhas = 0
    for n in nomes:
        py = python_do_ambiente(n)
        if not py.exists():
            print(f"  {n}: não criado")
            falhas += 1
            continue
        cod = ("import importlib,sys\nbad=[]\n"
               f"for m in {IMPORTS.get(n, [])!r}:\n"
               "    try: importlib.import_module(m)\n    except Exception as e: bad.append(f'{m} ({type(e).__name__})')\n"
               "try:\n    import torch; gpu=torch.cuda.is_available()\nexcept Exception: gpu=None\n"
               "print('FALTA: '+', '.join(bad) if bad else 'ok', '| torch.cuda:', gpu)\n"
               "sys.exit(1 if bad else 0)")
        r = subprocess.run([str(py), "-c", cod], capture_output=True, text=True)
        print(f"  {n:<10s} {r.stdout.strip() or r.stderr.strip()[-200:]}")
        falhas += r.returncode != 0
    return falhas


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("nomes", nargs="*", help="Ambientes (padrão: todos).")
    p.add_argument("--cuda", default="auto", help="auto | cpu | cu126 | cu128 | cu130 ...")
    p.add_argument("--python", default=None, help="Interpretador base (3.10–3.12).")
    p.add_argument("--recriar", action="store_true", help="Apaga e refaz o ambiente.")
    p.add_argument("--simular", action="store_true", help="Só imprime os comandos.")
    p.add_argument("--qualquer-python", action="store_true",
                   help="Aceita qualquer Python 3 (as versões fixadas podem não ter roda no 3.13).")
    p.add_argument("--listar", action="store_true")
    p.add_argument("--verificar", action="store_true", help="Importa as bibliotecas de cada ambiente.")
    a = p.parse_args()

    todos = nomes_disponiveis()
    nomes = a.nomes or todos
    desconhecidos = [n for n in nomes if n not in todos]
    if desconhecidos:
        p.error(f"ambiente(s) desconhecido(s): {', '.join(desconhecidos)}. Existem: {', '.join(todos)}")
    if a.listar:
        listar()
        return 0
    if a.verificar:
        return 1 if verificar(nomes) else 0

    py_base = localizar_python(a.python, a.qualquer_python or a.simular)
    if not py_base:
        print("Não achei Python 3.10, 3.11 ou 3.12 (o numpy<2 não tem roda para o 3.13).\n"
              "Instale um deles ou indique o caminho com --python.")
        return 2
    sufixo, motivo = escolher_roda(a.cuda)
    print(f"Python base: {py_base}")
    print(f"PyTorch: {'roda de CPU' if sufixo == 'cpu' else 'roda ' + sufixo} — {motivo}")
    if sufixo == "cpu" and a.cuda == "auto":
        print("  (sem GPU utilizável os treinos rodam na CPU, mais lentos; nada quebra.)")
    ok_tudo = True
    for n in nomes:
        print(f"\n== ambiente '{n}' ==", flush=True)
        ok = criar(n, sufixo, py_base, a.recriar, a.simular)
        print(f"  {'OK' if ok else 'FALHOU'}")
        ok_tudo &= ok
    if not a.simular:
        print("\nVerificação:")
        verificar(nomes)
    return 0 if ok_tudo else 1


if __name__ == "__main__":
    sys.exit(main())
