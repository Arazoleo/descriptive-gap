"""Mapa de detecção por tarefa (Estudo 2) e precisão do aviso por prevalência (Estudos 5 e 6)."""
import json, sys
from collections import defaultdict
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
R = Path(__file__).resolve().parent.parent / "results"; INK, MUT, GRID = "#1a1a19", "#5f5e5a", "#e4e3de"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": MUT, "axes.linewidth": .6, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
F = [("date", "Date"), ("clock", "Time"), ("degrees", "Degrees"), ("number", "Number"), ("files", "Files"), ("names", "Names")]
N = [("qwen3-0.6b", "Qwen3-0.6B"), ("qwen3-1.7b", "Qwen3-1.7B"), ("qwen3-4b", "Qwen3-4B"), ("qwen3-8b", "Qwen3-8B"), ("qwen3-14b", "Qwen3-14B"), ("qwen3-32b", "Qwen3-32B"), ("gemma4-e2b", "Gemma 4 E2B"), ("gemma4-e4b", "Gemma 4 E4B"), ("gemma4-12b", "Gemma 4 12B"), ("gemma4-31b", "Gemma 4 31B"), ("gpt-oss-120b", "gpt-oss-120b")]
def arq(k, th):
    for s in (([""] if k == "gpt-oss-120b" else ["-think"] if "qwen" in k else ["-force"]) if th else [] if "oss" in k else ["", "-off", "-nothink"]):
        p = R / f"robustez/robustez_{k}{s}.jsonl"
        if p.exists(): return p
def taxas(p):
    d = defaultdict(list)
    for l in p.open():
        if '"part": "C"' not in l: continue
        r = json.loads(l)
        if r["wording"] != "none" and r["cond"] == "open": d[r["fam"]].append(r["notice_any"])
    return [100 * sum(d[f]) / len(d[f]) for f, _ in F]
cm = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cfe1f7", "#8fbdf0", "#2a78d6", "#123f78"]); fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.3), sharey=True, gridspec_kw=dict(wspace=.04)); V = {}
for a, th, t in ((ax[0], False, "Without reasoning"), (ax[1], True, "With reasoning")):
    a.set_title(t, fontsize=9, loc="left", fontweight="bold"); a.set_xlim(0, 6); a.set_ylim(11, 0); a.tick_params(length=0); a.spines[:].set_visible(False)
    for i, (k, n) in enumerate(N):
        p = arq(k, th)
        if not p: a.text(3, i + .5, "not available", ha="center", va="center", fontsize=7, color=MUT); continue
        V[k, th] = v = taxas(p)
        for j, x in enumerate(v): a.add_patch(plt.Rectangle((j + .02, i + .03), .96, .94, fc=cm(x / 100), ec="none")); a.text(j + .5, i + .52, "%.0f" % x, ha="center", va="center", fontsize=7.5, color="white" if x > 58 else INK)
    a.set_xticks([j + .5 for j in range(6)], [n for _, n in F]); a.xaxis.tick_bottom()
ax[0].set_yticks([i + .5 for i in range(11)], [n for _, n in N]); fig.savefig(R / "figures/fig_heat.pdf", bbox_inches="tight"); fig.savefig(sys.argv[1] + "_h.png", dpi=140, bbox_inches="tight")
for (k, th), v in V.items(): print(k, th, [round(x) for x in v])
S = json.load((R / "reabre/resumo_final.json").open()); Q = [("qwen3-14b-think", "Qwen3-14B", "#8fbdf0", "-"), ("qwen3-32b-think", "Qwen3-32B", "#2a78d6", "-"), ("gemma4-12b-force", "Gemma 4 12B", "#f5ae90", "-"), ("gemma4-31b-force", "Gemma 4 31B", "#c4501c", "-"), ("gpt-oss-120b", "gpt-oss-120b", "#1baf7a", "-")]
ppv = lambda s, f, p: 100 * p * s / (p * s + (1 - p) * f) if s + f else float("nan"); fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True, gridspec_kw=dict(wspace=.1)); P = [i / 200 for i in range(2, 121)]
for a, t, fn in ((ax[0], "Everyday requests", lambda d: (d["open"]["permit|d"][0], d["K0"]["permit|d"][0])), (ax[1], "AmbigQA", lambda d: (d["reabre"]["d|open"][0], d["reabre"]["d|stated"][0]))):
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True); a.tick_params(length=0); a.set_title(t, fontsize=9, loc="left", fontweight="bold"); a.set_xlabel("Share of ambiguous requests (%)"); a.set_xlim(0, 60); a.set_ylim(0, 102)
    for k, n, c, l in Q: a.plot([100 * p for p in P], [ppv(*fn(S[k]), p) for p in P], color=c, lw=1.8, ls=l, label=n)
ax[0].set_ylabel("Correct warnings (%)"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(.5, -.12), handlelength=1.4, columnspacing=1.2)
fig.savefig(R / "figures/fig_precision.pdf", bbox_inches="tight"); fig.savefig(sys.argv[1] + "_p.png", dpi=140, bbox_inches="tight")
for k in S: d = S[k]; print(k, {p: (round(ppv(d["open"]["permit|d"][0], d["K0"]["permit|d"][0], p)), round(ppv(d["reabre"]["d|open"][0], d["reabre"]["d|stated"][0], p))) for p in (.05, .1, .25, .5)})
