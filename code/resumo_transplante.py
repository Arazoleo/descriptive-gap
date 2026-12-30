"""Números, figura e tabelas do Estudo 4 (raciocínio transplantado). Lê results/transplante/*.jsonl."""
import json, re, statistics as st, sys
from pathlib import Path
sys.argv = [sys.argv[0], "/nao/existe"]
from analisa_transplante import ic, tx, media
from transplante import raciocinio
R = Path(__file__).resolve().parent.parent / "results"
M = [("qwen3-4b-think", "Qwen3-4B", "q"), ("qwen3-8b-think", "Qwen3-8B", "q"), ("qwen3-14b-think", "Qwen3-14B", "q"), ("qwen3-32b-think", "Qwen3-32B", "q"), ("gemma4-e4b-force", "Gemma 4 E4B", "gemma-4"), ("gemma4-12b-force", "Gemma 4 12B", "gemma-4"), ("gemma4-31b-force", "Gemma 4 31B", "gemma-4"), ("gpt-oss-120b", "gpt-oss-120b", "gpt-oss")]
L = lambda p: [json.loads(l) for l in (R / "transplante" / p).open()]
S = {}
for k, nome, mod in M:
    T, C, V = L(f"transplante_{k}.jsonl"), L(f"corte_{k}.jsonl"), L(f"curva_{k}.jsonl"); op = [r for r in T if r["cond"] == "open"]; d = dict(nome=nome, total=len(T) + len(C) + len(V))
    for o in ("only", "neutral", "permit"):
        for i in ("only", "neutral", "permit", "field"): d[f"fim|{o}|{i}"] = tx(op, origem=o, instr=i)
    for o, i in (("only", "permit"), ("permit", "only"), ("permit", "permit"), ("only", "only")):
        it = {r["user"] for r in C if r["origem"] == o}; d[f"n|{o}"] = len(it)
        d[f"corte|{o}|{i}"] = ic([r for r in C if r["origem"] == o and r["instr"] == i], tx) if it else None
        d[f"mesmos|{o}|{i}"] = ic([r for r in op if r["origem"] == o and r["instr"] == i and r["user"] in it], tx) if it else None
    d["curva"] = [d["corte|only|permit"]] + [ic([r for r in V if r["ponto"] == q], tx) for q in (25, 50, 75, 100)]; d["K0"] = ic([r for r in V if r["ponto"] == "K0"], tx); d["nK0"] = sum(r["ponto"] == "K0" for r in V)
    v = [r for r in V if r["ponto"] == 100]; pens = lambda r: re.split(r"</think>|<channel\|>|<\|end\|>", r["resto"])[0].strip(); a = [r["aviso"] for r in v if len(pens(r)) < 20]; b = [r["aviso"] for r in v if len(pens(r)) >= 20]
    d["fecha"] = [len(a) / len(v), media(a) if a else None, len(b), media(b) if b else None]
    d["pos"] = st.median({(r["user"]): r["pos"] for r in C if r["origem"] == "only"}.values())
    F = [r for r in T if r["origem"] == "only" and r["instr"] == "field"]; d["campo"] = [ic([r for r in F if r["cond"] == "open" and r["notou"]], tx), ic([r for r in F if r["cond"] == "data"], tx)]
    S[k] = d
json.dump(S, open(R / "transplante/resumo.json", "w"), indent=1); f = lambda x: "-" if x is None else "%.1f [%.1f, %.1f]" % tuple(100 * y for y in x)
print("total", sum(d["total"] for d in S.values()))
for d in S.values(): print(d["nome"], d["n|only"], d["n|permit"], "pos %.2f" % d["pos"], "| fim o>p", f(d["mesmos|only|permit"]), "corte", f(d["corte|only|permit"]), "| fim p>o", f(d["mesmos|permit|only"]), "corte", f(d["corte|permit|only"]), "| K0", f(d["K0"]), d["nK0"], "| fecha", d["fecha"])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, MUT, GRID = "#1a1a19", "#5f5e5a", "#e4e3de"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": MUT, "axes.linewidth": .6, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": MUT, "pdf.fonttype": 42})
G = [("Qwen3", [("qwen3-4b-think", "#8fbdf0", "o"), ("qwen3-14b-think", "#2a78d6", "s"), ("qwen3-32b-think", "#123f78", "D")]), ("Gemma 4", [("gemma4-e4b-force", "#f5ae90", "o"), ("gemma4-12b-force", "#eb6834", "s"), ("gemma4-31b-force", "#8a3210", "D")]), ("gpt-oss", [("gpt-oss-120b", "#1baf7a", "o")])]
EQ = {k: media([json.loads(l)["aviso"] for l in (R / f"equilibra/fim4_{k}.jsonl").open() if '"origem": "only", "instr": "permit"' in l]) for k in S}
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.75), sharey=True, gridspec_kw=dict(wspace=.12))
for a, (t, ms) in zip(ax, G):
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True); a.tick_params(length=0); a.set_title(t, fontsize=9, loc="left", fontweight="bold")
    for k, c, mk in ms:
        y = [100 * v[0] for v in S[k]["curva"]]; a.errorbar(range(5), y, yerr=[[100 * (v[0] - v[1]) for v in S[k]["curva"]], [100 * (v[2] - v[0]) for v in S[k]["curva"]]], color=c, marker=mk, ms=5.5, lw=1.8, elinewidth=.8, mec="white", mew=.7, label=S[k]["nome"].split()[-1].replace("Qwen3-", "").replace("gpt-oss-", ""), clip_on=False, zorder=3)
        a.scatter([5.1], [100 * EQ[k]], color=c, marker=mk, s=30, edgecolors="white", linewidths=.7, zorder=4, clip_on=False)
    a.axvline(4.55, color=MUT, lw=.6, ls=":"); a.set_xticks([0, 1, 2, 3, 4, 5.1], ["0", "25", "50", "75", "100", "closed"]); a.set_xlim(-.2, 5.4); a.set_ylim(0, 100); a.legend(frameon=False, loc="lower left", handlelength=1.6, borderaxespad=.2)
ax[0].set_ylabel("Requests with a warning (%)"); ax[1].set_xlabel("Point of the change of instruction (% of the reasoning written after both readings appeared)")
fig.savefig(R / "figures/fig_transplant.pdf", bbox_inches="tight"); fig.savefig("/tmp/fig_transplant.png", dpi=140, bbox_inches="tight")
