"""Draws fig_equations.png: the five equations of the derivative generator and ranking.
Usage: python fig_equations.py [output.png]   (needs matplotlib)
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "fig_equations.png"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "savefig.dpi": 400})
W, H = 6.5, 9.2
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
ph = 1.66; gap = 0.16; top = H - 0.1
P = [
 dict(c="#7B4FA3", bg="#F1EAF7", head="Route 2 · fragment enrichment", icon="puzzle", eqfs=10.5,
  eq=r"$E(f)=\dfrac{(a_f+1)/(N_a+2)}{(i_f+1)/(N_i+2)}$",
  leg=[r"$E(f)$: enrichment of fragment $f$ in actives", r"$N_a$ = 17,577 actives (AID 1063)", r"$a_f$, $i_f$: active / inactive molecules with $f$", r"$N_i$ = 177,778 inactives (AID 1063)", r"+1, +2: Laplace correction (avoids zero counts)"],
  src=["Origin: fragments from BRICS (Degen 2008; cf. RECAP, Lewell 1998);", "the ratio with Laplace correction was defined for GAIA."]),
 dict(c="#E8892B", bg="#FDF0E1", head="Pharmacokinetic index", icon="pill", eqfs=7.8,
  eq=r"$I_{pk}=0.35\,\mathrm{QED}+0.25\,(1-V_{Lip}/4)+0.20\,d(\mathrm{TPSA})+0.10\,d(\mathrm{rot})+0.10\,d(\log P)$",
  leg=[r"QED: quantitative estimate of drug-likeness (0–1)", r"$d(x)$: 1 inside the window, linear fall to 0 at the tolerance", r"$V_{Lip}$: number of Lipinski violations (0–4)", r"windows: TPSA 20–130 Å², rot 0–10, log $P$ −0.4 to 5.6", r"tolerances: TPSA 60, rot 6, log $P$ 2.5"],
  src=["Origin: QED (Bickerton 2012), Lipinski 1997, Derringer–Suich 1980; windows from", "Veber 2002, Ghose 1999, Ertl 2000. The weights are project choices."]),
 dict(c="#2F6DB5", bg="#E6EFFA", head="Route 3 · REINFORCE tuning", icon="net", eqfs=9,
  eq=r"$b\leftarrow 0.9\,b+0.1\,\bar{r},\qquad A=r-b,\qquad L=-\left\langle A\,\sum_t\log\pi(a_t\mid a_{<t})\right\rangle$",
  leg=[r"$b$: moving baseline;  $\bar{r}$: mean reward of the batch", r"$\pi$: SMILES language-model policy", r"$A$: advantage (reward minus baseline)", r"$a_t$: character $t$ of the SMILES", r"$L$: loss ($\langle\cdot\rangle$ = batch mean); gradient clipped at 5.0"],
  src=["Origin: REINFORCE (Williams 1992) with a moving baseline,", "as in REINVENT (Olivecrona 2017)."]),
 dict(c="#3E9B4F", bg="#E5F4E8", head="Reinforcement reward", icon="target", eqfs=9.5,
  eq=r"$r=\left[0.6\,P(\mathrm{active})+0.4\,I_{pk}\right]\times m\;+\;0.25\,g(\Delta G)$",
  leg=[r"$P$(active): probability from the QSAR oracle", r"$m$ = 0.5 outside 150–700 Da, otherwise 1", r"$I_{pk}$: pharmacokinetic index (panel 2)", r"$g$: optional affinity term (5USF surrogate),", r"$r$ lies in [0, 1]", r"0 at −5 and 1 at −11 kcal/mol"],
  src=["Origin: project design; the 0.6/0.4 split is the code default recorded", "in the generator manifest. The weights are choices, not results."]),
 dict(c="#1B8F8A", bg="#E1F4F3", head="Final score and gain", icon="podium", eqfs=7.8,
  eq=r"$\mathrm{score}=0.45\,\mathrm{rank}(P)+0.30\,I_{pk}+0.25\,T_{start}+0\cdot\max T_{actives},\quad \Delta=P_{cand}-P_{start}$",
  leg=[r"rank($P$): percentile of $P$(active) among candidates", r"weights 0.45 / 0.30 / 0.25 / 0: defaults (normalised)", r"$T$: Tanimoto similarity (to start / to known actives)", r"$\Delta$: gain in $P$(active) over the starting molecule"],
  src=["Origin: design correction. Raw P was swamped by the other terms (paracetamol", "test), so the percentile rank(P) was adopted."]),
]

def icon(kind, x, y, c):
    if kind == "puzzle":
        ax.add_patch(Rectangle((x-.2, y-.14), .2, .2, fc=c, ec="none")); ax.add_patch(Rectangle((x, y), .2, .2, fc="#A98AC8", ec="none"))
        ax.add_patch(Circle((x+.1, y-.02), .05, fc=c, ec="none")); ax.add_patch(Circle((x-.1, y+.06), .05, fc="#A98AC8", ec="none"))
    elif kind == "pill":
        ax.add_patch(FancyBboxPatch((x-.24, y-.09), .24, .18, boxstyle="round,pad=0,rounding_size=.09", fc=c, ec="none"))
        ax.add_patch(FancyBboxPatch((x, y-.09), .24, .18, boxstyle="round,pad=0,rounding_size=.09", fc="#F7C58B", ec="none"))
    elif kind == "net":
        pts = [(x-.22, y+.1), (x-.22, y), (x-.22, y-.1), (x, y+.14), (x, y+.04), (x, y-.06), (x, y-.16), (x+.22, y+.05), (x+.22, y-.05)]
        for i in range(3):
            for j in range(3, 7): ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], c="#8FB1DD", lw=.5, zorder=1)
        for j in range(3, 7):
            for k in (7, 8): ax.plot([pts[j][0], pts[k][0]], [pts[j][1], pts[k][1]], c="#8FB1DD", lw=.5, zorder=1)
        for p in pts: ax.add_patch(Circle(p, .04, fc=c, ec="none", zorder=2))
    elif kind == "target":
        for r, col in ((.19, c), (.13, "white"), (.07, c)): ax.add_patch(Circle((x, y), r, fc=col, ec="none"))
    elif kind == "podium":
        for dx, h, col in ((-.19, .15, "#7FCFCB"), (0, .26, c), (.19, .1, "#7FCFCB")):
            ax.add_patch(Rectangle((x+dx-.08, y-.14), .16, h, fc=col, ec="none"))

y = top
for n, p in enumerate(P, 1):
    y0 = y - ph
    ax.add_patch(FancyBboxPatch((.12, y0), W-.24, ph, boxstyle="round,pad=0,rounding_size=.08", fc=p["bg"], ec=p["c"], lw=1.2))
    ax.add_patch(Circle((.42, y-.22), .14, fc=p["c"], ec="none")); ax.text(.42, y-.225, str(n), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    ax.text(.66, y-.22, p["head"], ha="left", va="center", fontsize=9.5, fontweight="bold", color=p["c"])
    icon(p["icon"], W-.6, y-.25, p["c"])
    ax.text(W/2, y-.58, p["eq"], ha="center", va="center", fontsize=p["eqfs"], color="#1a1a1a")
    for i, t in enumerate(p["leg"]):
        ax.text(.3+(i % 2)*3.1, y-.93-(i//2)*.15, t, ha="left", va="center", fontsize=7, color="#222")
    for k, t in enumerate(p["src"]):
        ax.text(.3, y0+.18-k*.125, t, ha="left", va="center", fontsize=7, style="italic", color=p["c"])
    if n < 5:
        ax.add_patch(FancyArrowPatch((W/2, y0), (W/2, y0-gap+.02), arrowstyle="-|>", mutation_scale=7, color="#666", lw=1))
    y = y0 - gap
fig.savefig(OUT, dpi=400)
