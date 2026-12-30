"""Figuras do artigo a partir de results/agregado.json."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R = Path(__file__).resolve().parent.parent / "results"; A = json.load(open(R / "agregado.json"))
p = lambda k: 100 * A[k][0] / A[k][1]
C1, C2, C3, INK, MUT, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#1a1a19", "#5f5e5a", "#e4e3de"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": MUT, "axes.linewidth": .6, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": MUT, "pdf.fonttype": 42})
def base(ax, eixo="y"):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis=eixo, color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0)

import csv
def J(part):  # J com pesos iguais por família, da análise final
    r = list(csv.DictReader(open(R / f"robustez/analise/J_{part}_notice_any.csv"))); return {x["model"]: float(x["todas"]) for x in r}
JS, JC = J("S"), J("C")
F = [("Qwen3", "-think", ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b"], ["0.6B", "1.7B", "4B", "8B", "14B", "32B"]),
     ("Gemma 4", "-force", ["gemma4-e2b", "gemma4-e4b", "gemma4-12b", "gemma4-31b"], ["E2B", "E4B", "12B", "31B"])]
fig, ax = plt.subplots(2, 3, figsize=(7.1, 4.1), gridspec_kw=dict(hspace=.42, wspace=.3))
for i, (nome, suf, ms, lab) in enumerate(F):
    x = range(len(ms))
    for j, (tit, f) in enumerate([("Everyday requests: correct\nwhen determined (%)", lambda m: p(f"Cok|{m}|K0")), ("Formal sequences:\ndetection index J", JS.get), ("Everyday requests:\ndetection index J", JC.get)]):
        a = ax[i, j]; base(a)
        for s, c, mk in (("", C1, "o"), (suf, C2, "s")): a.plot(x, [f(m + s) for m in ms], color=c, marker=mk, ms=5.5, lw=1.8, mec="white", mew=.8, clip_on=False, zorder=3)
        a.set_xticks(list(x), lab); a.set_ylim((0, 100) if j == 0 else (-.05, .8)); a.set_xlim(-.25, len(ms) - .75)
        if j: a.set_yticks([0, .2, .4, .6, .8])
        if i == 0: a.set_title(tit, fontsize=8, loc="left", pad=8)
        if j == 0: a.set_ylabel(nome, fontsize=9, fontweight="bold")
fig.legend(handles=[Line2D([], [], color=C1, marker="o", ms=5.5, lw=1.8, mec="white", label="Without reasoning"), Line2D([], [], color=C2, marker="s", ms=5.5, lw=1.8, mec="white", label="With reasoning")],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.03))
fig.savefig(R / "figures/fig_scale.pdf", bbox_inches="tight"); fig.savefig("/tmp/fig_scale.png", dpi=130, bbox_inches="tight")

nm = dict(zip(F[0][2] + F[1][2], ["Qwen3-" + l for l in F[0][3]] + ["Gemma 4 " + l for l in F[1][3]]))
fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.1), sharex=True, gridspec_kw=dict(wspace=.42))
for a, tit, cfg in ((ax[0], "Without reasoning", [(nm[m], m) for m in nm]), (ax[1], "With reasoning", [(nm[m], m + (F[0][1] if "qwen" in m else F[1][1])) for m in nm] + [("gpt-oss-120b", "gpt-oss-120b")])):
    base(a, "x"); cfg = cfg[::-1]
    for y, (l, m) in enumerate(cfg):
        v = [p(f"C0|{m}|open"), p(f"N|{m}|open"), p(f"C|{m}|K1")]; a.plot([min(v), max(v)], [y, y], color=GRID, lw=2, zorder=1)
        for q, c, mk, z, s in zip(v, (MUT, C1, C2), ("|", "o", "s"), (5, 4, 3), (60, 32, 30)): a.scatter(q, y, color=c, marker=mk, s=s, zorder=z, linewidths=1.6 if mk == "|" else .7, **({} if mk == "|" else dict(edgecolors="white")), clip_on=False)
    a.set_yticks(range(len(cfg)), [l for l, _ in cfg]); a.set_xlim(0, 80); a.set_ylim(-.6, len(cfg) - .4); a.set_title(tit, fontsize=8.5, loc="left"); a.set_xlabel("Ambiguous requests with a warning (%)"); a.tick_params(axis="y", labelcolor=INK)
fig.legend(handles=[Line2D([], [], color=MUT, marker="|", ls="", ms=8, mew=1.6, label="Told to give only the result"), Line2D([], [], color=C1, marker="o", ls="", ms=5.5, label="Neutral system message"), Line2D([], [], color=C2, marker="s", ls="", ms=5.5, label="Only the result, warning allowed")],
           loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.12))
fig.savefig(R / "figures/fig_silence.pdf", bbox_inches="tight"); fig.savefig("/tmp/fig_silence.png", dpi=130, bbox_inches="tight")
