#!/usr/bin/env python3
"""
tools/treinar_gaia.py
=====================

Ponto único de treino da GAIA: roda, num só comando, (0) o preparo das
afinidades de docking, (1) o substituto de afinidade (``treinar_afinidade.py``),
(2) o QSAR (``qsar_leishmania.py``) e (3) o gerador de derivados por RL
(``treinar_gerador_derivados.py``), com o mesmo dispositivo (GPU ou CPU), a
mesma semente e os modelos encadeados: a afinidade alimenta o QSAR e a
recompensa do gerador; o QSAR é o oráculo de atividade do gerador.

AMBIENTES ISOLADOS (3.61.0). Cada etapa roda no Python do SEU ambiente
(``envs/.venvs/<etapa>``, criado por ``tools/criar_ambientes.py``), para
versões de bibliotecas de uma etapa não quebrarem as de outra. Se o ambiente
da etapa não existe, a etapa usa o Python que chamou este script, com aviso.

AFINIDADE DE DOCKING. Alvo atual: tyrosyl-tRNA synthetase de *Leishmania
donovani* (5USF, AutoDock Vina). ``--afinidade-tabela`` aponta para a tabela já
preparada; ``--planilhas`` (globs dos .xlsx) manda prepará-la antes.
``--sem-afinidade`` desliga tudo isso e volta ao comportamento anterior.

O que isto é — e o que não é
----------------------------
É um ORQUESTRADOR: chama os dois treinadores existentes como processos e liga
a saída de um à entrada do outro. Os algoritmos continuam nos dois módulos
(classificadores do QSAR; rede de linguagem + REINFORCE do gerador); NÃO foram
fundidos numa implementação só, porque resolvem problemas diferentes
(classificar ativas/inativas vs. gerar moléculas) e fundi-los seria reescrever
os dois sem ganho de tempo. O ganho está em: um comando só, um dispositivo
escolhido uma vez, o QSAR treinado UMA vez e reaproveitado pelo gerador, e um
manifesto com as duas etapas.

GPU e CPU
---------
``--dispositivo auto`` (padrão) usa a GPU quando ela de fato executa e cai para
a CPU quando não; ``cpu`` nunca usa a placa; ``cuda`` pede a GPU e avisa se
cair. (A GPU obrigatória da 3.42.0 foi revertida a pedido.)

Como rodar
----------
    python tools/treinar_gaia.py \\
        --admet resultados_ADMET_196k_moleculas.csv \\
        --hts   leishmania_major_hts.csv \\
        --saida resultados_gaia

    # só uma das etapas
    python tools/treinar_gaia.py --so-qsar   --admet ... --hts ...
    python tools/treinar_gaia.py --so-gerador --qsar-modelo resultados_qsar/modelo_qsar.joblib

    # opções extras de cada treinador, depois de --treino-afinidade / --qsar / --gerador
    python tools/treinar_gaia.py --admet ... --hts ... \\
        --qsar --dobras 3 --sem-shap --gerador --epocas-rl 10 --pular-rl
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ_DADOS = AQUI.parent / "data" / "qsar"
PREPARO = AQUI / "preparar_afinidades.py"
AFINIDADE = AQUI / "treinar_afinidade.py"
QSAR = AQUI / "qsar_leishmania.py"
GERADOR = AQUI / "treinar_gerador_derivados.py"
VENVS = AQUI.parent / "envs" / ".venvs"


def python_da_etapa(nome: str) -> str:
    """Python do ambiente isolado da etapa; na falta dele, o Python atual (com aviso)."""
    py = VENVS / nome / ("Scripts/python.exe" if sys.platform.startswith("win") else "bin/python")
    if py.exists() and (VENVS / nome / ".gaia_pronto").exists():
        return str(py)
    print(f"AVISO: ambiente '{nome}' não existe ou está incompleto (rode: python tools/criar_ambientes.py {nome}); "
          f"usando o Python atual.", flush=True)
    return sys.executable


def _separar_extras(argv):
    """Divide a linha de comando em: principal, extras do QSAR, extras do gerador."""
    principal, qsar, gerador, afin, alvo = [], [], [], [], None
    for a in argv:
        if a == "--treino-afinidade":
            alvo = afin
        elif a == "--qsar":
            alvo = qsar
        elif a == "--gerador":
            alvo = gerador
        else:
            (alvo if alvo is not None else principal).append(a)
    return principal, qsar, gerador, afin


def _recursos(args):
    """--nucleos/--prioridade-baixa repassados às duas etapas."""
    saida = []
    if args.nucleos:
        saida += ["--nucleos", str(args.nucleos)]
    if args.prioridade_baixa:
        saida.append("--prioridade-baixa")
    return saida


def _rodar(nome, comando):
    print(f"\n{'=' * 74}\n{nome}\n{'=' * 74}\n$ {' '.join(comando)}\n", flush=True)
    t0 = time.time()
    rc = subprocess.call(comando)
    return rc, time.time() - t0


def main() -> int:
    principal, extras_qsar, extras_gerador, extras_afin = _separar_extras(sys.argv[1:])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--admet", type=Path, help="CSV com as predições ADMET-AI (etapa QSAR).")
    p.add_argument("--hts", type=Path, help="CSV do HTS com SMILES e coluna 'ativo' (etapa QSAR).")
    p.add_argument("--saida", type=Path, default=Path("resultados_gaia"),
                   help="Pasta-mãe: QSAR em <saida>/qsar, gerador em <saida>/gerador.")
    p.add_argument("--dispositivo", default="auto", choices=["auto", "cpu", "cuda"],
                   help="GPU ou CPU para as duas etapas (padrão auto).")
    p.add_argument("--semente", type=int, default=42)
    p.add_argument("--afinidade-tabela", type=Path, default=None,
                   help="Tabela de afinidade preparada (data/qsar/afinidade_5USF.csv.gz). "
                        "Padrão: a da plataforma, se existir.")
    p.add_argument("--planilhas", default="",
                   help="Glob dos .xlsx de docking: prepara a tabela de afinidade antes do treino.")
    p.add_argument("--sem-afinidade", action="store_true",
                   help="Não usa afinidade de docking (comportamento anterior à 3.61.0).")
    p.add_argument("--so-afinidade", action="store_true", help="Roda só preparo + substituto de afinidade.")
    p.add_argument("--peso-afinidade", type=float, default=0.25,
                   help="Peso da afinidade prevista na recompensa do gerador (padrão 0,25).")
    p.add_argument("--so-qsar", action="store_true", help="Roda só o QSAR.")
    p.add_argument("--so-gerador", action="store_true", help="Roda só o gerador.")
    p.add_argument("--afinidade-modelo-pronto", default="",
                   help="Pasta de um substituto de afinidade já treinado (com --so-gerador).")
    p.add_argument("--qsar-modelo", default="",
                   help="modelo_qsar.joblib já treinado, para o gerador usar como oráculo "
                        "(com --so-gerador). Sem ele, após o QSAR usa-se o recém-treinado.")
    p.add_argument("--pular-rl", action="store_true", help="Gerador: só k-fold e pré-treino.")
    p.add_argument("--nucleos", type=int, default=0,
                   help="Núcleos do processador nas duas etapas (0 = todos, o padrão). "
                        "Use menos para não travar outros programas.")
    p.add_argument("--prioridade-baixa", action="store_true",
                   help="Roda as duas etapas com prioridade baixa.")
    args = p.parse_args(principal)

    if sum([args.so_qsar, args.so_gerador, args.so_afinidade]) > 1:
        p.error("use no máximo um entre --so-qsar, --so-gerador e --so-afinidade.")
    usar_aff = not args.sem_afinidade
    fazer_aff = usar_aff and not (args.so_qsar or args.so_gerador)
    fazer_qsar = not (args.so_gerador or args.so_afinidade)
    fazer_gerador = not (args.so_qsar or args.so_afinidade)
    if fazer_qsar and not (args.admet and args.hts):
        p.error("a etapa QSAR precisa de --admet e --hts (ou use --so-gerador / --so-afinidade).")

    saida_aff = args.saida / "afinidade"
    saida_qsar = args.saida / "qsar"
    saida_ger = args.saida / "gerador"
    args.saida.mkdir(parents=True, exist_ok=True)
    manifesto = {"versao_orquestrador": "3.61.0", "dispositivo_pedido": args.dispositivo,
                 "semente": args.semente, "etapas": {}}
    modelo_qsar = args.qsar_modelo

    def _gravar():
        (args.saida / "manifesto_treino.json").write_text(json.dumps(manifesto, indent=2, ensure_ascii=False))

    # --- afinidade: tabela (preparo) e substituto -------------------------
    tabela_aff = args.afinidade_tabela or (RAIZ_DADOS / "afinidade_5USF.csv.gz")
    modelo_aff = args.afinidade_modelo_pronto
    oof_aff = None
    if usar_aff and args.planilhas:
        tabela_aff = args.afinidade_tabela or (args.saida / "afinidade_5USF.csv.gz")
        hts = args.hts or (RAIZ_DADOS / "leishmania_major_hts.csv.gz")
        py = python_da_etapa("preparo")
        cmd = [py, str(PREPARO), "--hts", str(hts), "--xlsx", args.planilhas, "--saida", str(tabela_aff),
               *(["--nucleos", str(args.nucleos)] if args.nucleos else [])]
        rc, seg = _rodar("Etapa 0 — preparo das afinidades de docking (planilhas → tabela)", cmd)
        manifesto["etapas"]["preparo_afinidade"] = {"codigo_saida": rc, "segundos": round(seg, 1),
                                                    "python": py, "tabela": str(tabela_aff)}
        if rc != 0:
            print(f"\nPreparo das afinidades terminou com erro (código {rc}).", flush=True)
            _gravar()
            return rc
    if fazer_aff:
        if not Path(tabela_aff).exists():
            print(f"\nAVISO: tabela de afinidade não encontrada ({tabela_aff}); seguindo SEM afinidade. "
                  "Passe --planilhas ou --afinidade-tabela.", flush=True)
            usar_aff = False
        else:
            py = python_da_etapa("afinidade")
            cmd = [py, str(AFINIDADE), "--tabela", str(tabela_aff), "--saida", str(saida_aff),
                   "--semente", str(args.semente), "--dispositivo", args.dispositivo,
                   *(["--nucleos", str(args.nucleos)] if args.nucleos else []), *extras_afin]
            rc, seg = _rodar("Etapa 1 — substituto da afinidade de docking (GPU preferida)", cmd)
            manifesto["etapas"]["afinidade"] = {"codigo_saida": rc, "segundos": round(seg, 1),
                                                "python": py, "pasta": str(saida_aff)}
            if rc != 0:
                # Sem o substituto o QSAR ainda pode usar a afinidade MEDIDA; o gerador segue sem o termo.
                print(f"\nSubstituto de afinidade terminou com erro (código {rc}); "
                      "o treino segue sem a afinidade PREVISTA.", flush=True)
            else:
                modelo_aff = str(saida_aff / "modelo")
                oof_aff = saida_aff / "afinidade_oof.csv.gz"
        if args.so_afinidade:
            _gravar()
            return manifesto["etapas"].get("afinidade", {}).get("codigo_saida", 0)
    if usar_aff and not Path(tabela_aff).exists():
        usar_aff = False

    if fazer_qsar:
        py = python_da_etapa("qsar")
        cmd = [py, str(QSAR), "--admet", str(args.admet), "--hts", str(args.hts),
               "--saida", str(saida_qsar), "--semente", str(args.semente),
               "--dispositivo", args.dispositivo, *_recursos(args)]
        if usar_aff:
            cmd += ["--afinidade", str(tabela_aff)]
            if oof_aff is not None and Path(oof_aff).exists():
                cmd += ["--afinidade-oof", str(oof_aff)]
        cmd += extras_qsar
        rc, seg = _rodar("Etapa 2 — QSAR (painel de classificadores)", cmd)
        manifesto["etapas"]["qsar"] = {"codigo_saida": rc, "segundos": round(seg, 1),
                                       "python": py, "pasta": str(saida_qsar),
                                       "afinidade": str(tabela_aff) if usar_aff else None}
        if rc != 0:
            print(f"\nQSAR terminou com erro (código {rc}); o gerador não foi iniciado.", flush=True)
            _gravar()
            return rc
        candidato = saida_qsar / "modelo_qsar.joblib"
        if candidato.exists():
            modelo_qsar = str(candidato)

    if fazer_gerador:
        py = python_da_etapa("gerador")
        cmd = [py, str(GERADOR), "--saida", str(saida_ger),
               "--semente", str(args.semente), "--dispositivo", args.dispositivo,
               *_recursos(args)]
        if modelo_qsar:
            cmd += ["--qsar-modelo", modelo_qsar]
        if usar_aff and modelo_aff and Path(modelo_aff).exists():
            cmd += ["--afinidade-modelo", str(modelo_aff), "--peso-afinidade", str(args.peso_afinidade)]
        if args.pular_rl:
            cmd.append("--pular-rl")
        cmd += extras_gerador
        rc, seg = _rodar("Etapa 3 — gerador de derivados (linguagem + RL)", cmd)
        manifesto["etapas"]["gerador"] = {"codigo_saida": rc, "segundos": round(seg, 1),
                                          "python": py, "pasta": str(saida_ger),
                                          "oraculo_qsar": modelo_qsar or "floresta/XGBoost sobre ECFP4",
                                          "afinidade_modelo": modelo_aff if usar_aff else None}
        if rc != 0:
            print(f"\nGerador terminou com erro (código {rc}).", flush=True)
            _gravar()
            return rc

    (args.saida / "manifesto_treino.json").write_text(json.dumps(manifesto, indent=2, ensure_ascii=False))
    print(f"\nTreino concluído. Manifesto: {args.saida / 'manifesto_treino.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
