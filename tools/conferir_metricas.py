#!/usr/bin/env python3
"""Confere se métricas de desempenho de um classificador binário são
mutuamente consistentes.

Dadas n, acurácia, sensibilidade, especificidade e VPP (valor preditivo
positivo), procura matrizes de confusão com números INTEIROS (VP, FN, VN, FP)
que reproduzam as métricas, arredondadas ao número de casas informado. Se não
existir, as métricas não podem vir da mesma matriz (erro de transcrição,
arredondamento ou n diferente) e o script mostra a matriz mais próxima.

Uso:
  python tools/conferir_metricas.py --n 234 --acuracia 86.75 \
      --sensibilidade 84.61 --especificidade 87.93 --vpp 81.48
Valores em porcentagem. Não inventa dados: só testa consistência aritmética.
"""
from __future__ import annotations
import argparse, json, sys


def _arred(x: float, casas: int) -> float:
    return round(x, casas)


def conferir(n, acuracia=None, sensibilidade=None, especificidade=None,
             vpp=None, vpn=None, casas=2, topo=3):
    """Devolve dict com 'consistente', 'solucoes' (exatas) e 'mais_proximas'."""
    alvo = {"acuracia": acuracia, "sensibilidade": sensibilidade,
            "especificidade": especificidade, "vpp": vpp, "vpn": vpn}
    alvo = {k: v for k, v in alvo.items() if v is not None}
    candidatos = []
    for pos in range(0, n + 1):
        neg = n - pos
        for vp in range(0, pos + 1):
            fn = pos - vp
            for vn in range(0, neg + 1):
                fp = neg - vn
                m = {
                    "acuracia": 100 * (vp + vn) / n,
                    "sensibilidade": 100 * vp / pos if pos else None,
                    "especificidade": 100 * vn / neg if neg else None,
                    "vpp": 100 * vp / (vp + fp) if vp + fp else None,
                    "vpn": 100 * vn / (vn + fn) if vn + fn else None,
                }
                if any(m[k] is None for k in alvo):
                    continue
                erro = max(abs(m[k] - v) for k, v in alvo.items())
                candidatos.append((erro, vp, fn, vn, fp, m))
    candidatos.sort(key=lambda t: t[0])
    tol = 0.5 * 10 ** (-casas) + 1e-9
    def fmt(c):
        e, vp, fn, vn, fp, m = c
        return {"VP": vp, "FN": fn, "VN": vn, "FP": fp,
                "erro_max_pontos_percentuais": round(e, 4),
                "metricas": {k: round(v, 2) for k, v in m.items() if v is not None}}
    exatas = [fmt(c) for c in candidatos if c[0] <= tol]
    return {"n": n, "alvo": alvo, "casas_decimais": casas,
            "consistente": bool(exatas), "solucoes": exatas[:10],
            "mais_proximas": [fmt(c) for c in candidatos[:topo]]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--acuracia", type=float)
    ap.add_argument("--sensibilidade", type=float)
    ap.add_argument("--especificidade", type=float)
    ap.add_argument("--vpp", type=float)
    ap.add_argument("--vpn", type=float)
    ap.add_argument("--casas", type=int, default=2)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = conferir(a.n, a.acuracia, a.sensibilidade, a.especificidade, a.vpp, a.vpn, a.casas)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=2)); return 0 if r["consistente"] else 1
    print(f"n = {r['n']}; métricas informadas: {r['alvo']}")
    if r["consistente"]:
        print(f"CONSISTENTE: {len(r['solucoes'])} matriz(es) inteira(s) reproduzem tudo.")
        for s in r["solucoes"]: print("  ", s)
    else:
        print("INCONSISTENTE: nenhuma matriz de confusão inteira reproduz estas métricas "
              f"com {a.casas} casas. As mais próximas:")
        for s in r["mais_proximas"]: print("  ", s)
    return 0 if r["consistente"] else 1


if __name__ == "__main__":
    sys.exit(main())
