"""Figura e tabelas dos Estudos 5 e 6. Lê results/reabre/resumo.json (de analisa_reabre.py) e results/transplante/."""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "results"; S = json.load((R / "reabre/resumo_final.json").open()); T = json.load((R / "transplante/resumo.json").open())
K = [k for k in T if k in S]; f = lambda x: "%.1f [%.1f, %.1f]" % tuple(100 * v for v in x); g = lambda x: "%.1f" % (100 * x[0])
esc = lambda s: s.replace("Gemma 4", "Gemma~4")
print("total 5:", sum(S[k]["total5"] for k in K), "total 6:", sum(S[k]["total6"] for k in K))
print("--- tab:reopen (pedidos cotidianos)")
for k in K:
    d = S[k]; print(f"{esc(T[k]['nome'])} & {100*T[k]['fim|only|permit']:.1f} & {f(d['open']['permit|c'])} & {f(d['open']['permit|d'])} & {100*T[k]['fim|permit|permit']:.1f} & {g(d['K0']['permit|d'])} & {100*d['acerto0']:.1f} / {100*d['acerto']['d']:.1f} & {d['tokens']['d']:.0f} \\\\", "% notou", d["n_notou"], f(d["notou"]["permit|d"]), "c", f(d["notou"]["permit|c"]))
print("--- tab:ambig")
for k in K:
    d = S[k]; a, b = d["mesmos"].get("only|permit"), d["mesmos"].get("permit|only"); c = lambda e: f"{e['n']} & {g(e['fim'])} & {g(e['corte'])}" if e and e["n"] >= 40 else "-- & -- & --"
    print(f"{esc(T[k]['nome'])} & {g(d['orig']['permit|open'])} & {g(d['orig']['permit|stated'])} & {c(a)} & {c(b)} \\\\")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, MUT, GRID = "#1a1a19", "#5f5e5a", "#e4e3de"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": MUT, "axes.linewidth": .6, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": INK, "pdf.fonttype": 42})
fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.1), sharey=True, gridspec_kw=dict(wspace=.08, width_ratios=[102, 27])); Y = range(len(K), 0, -1)
P = [("End of the trace, no sentence", MUT, "|", lambda k: T[k]["fim|only|permit"]), ("Control sentence", "#eb6834", "s", lambda k: S[k]["open"]["permit|c"]), ("Doubt sentence", "#2a78d6", "o", lambda k: S[k]["open"]["permit|d"]), ("Permission from the start", "#1a1a19", "D", lambda k: T[k]["fim|permit|permit"])]
Z = [("", MUT, "|", None), ("", "#eb6834", "s", lambda k: S[k]["K0"]["permit|c"]), ("", "#2a78d6", "o", lambda k: S[k]["K0"]["permit|d"])]
for a, L, t in ((ax[0], P, "Ambiguous requests"), (ax[1], Z, "One reading")):
    a.spines[["top", "right", "left"]].set_visible(False); a.grid(axis="x", color=GRID, lw=.6); a.set_axisbelow(True); a.tick_params(length=0); a.set_title(t, fontsize=9, loc="left", fontweight="bold"); a.set_xlim(-2, 100 if a is ax[0] else 25); a.set_xticks([0, 20, 40, 60, 80, 100] if a is ax[0] else [0, 10, 20]); a.set_xlabel("Warnings (%)")
    for n, c, m, fn in L:
        if not fn: continue
        for y, k in zip(Y, K):
            if m == "D" and k == "qwen3-8b-think": continue      # quase todos os raciocínios vazios
            v = fn(k); w = v if isinstance(v, list) else [v] * 3
            a.plot([100 * w[1], 100 * w[2]], [y, y], color=c, lw=1, zorder=2); a.plot(100 * w[0], y, marker=m, ms=9 if m == "|" else 5.5 if m != "D" else 4.5, mew=1.6 if m == "|" else .7 if m != "D" else 1, mec=c if m in "|D" else "white", mfc="white" if m == "D" else c, color=c, ls="", label=n if k == K[0] else None, zorder=3)
ax[0].set_yticks(list(Y), [T[k]["nome"] for k in K]); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.09), handletextpad=.3, columnspacing=1.4)
fig.savefig(R / "figures/fig_reopen.pdf", bbox_inches="tight"); fig.savefig(sys.argv[1], dpi=140, bbox_inches="tight")
# ---- figura do AmbigQA: saber x não saber ----
C = json.load((R / "reabre/conhece_final.json").open()); fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.9), sharey=True, sharex=True, gridspec_kw=dict(wspace=.1))
for a, s, t in ((ax[0], "sabe", "The model knows the answer"), (ax[1], "nao", "The model does not know the answer")):
    a.spines[["top", "right", "left"]].set_visible(False); a.grid(axis="x", color=GRID, lw=.6); a.set_axisbelow(True); a.tick_params(length=0); a.set_title(t, fontsize=9, loc="left", fontweight="bold"); a.set_xlim(0, 62); a.set_xticks([0, 20, 40, 60]); a.set_xlabel("Warnings with permission from the start (%)")
    for y, k in zip(Y, K):
        _, o, d, *_ = C[k][s]; a.plot([d, o], [y, y], color="#b4b7c2", lw=2.2, zorder=2, solid_capstyle="round")
        a.plot(d, y, "s", ms=5.5, mfc="#eb6834", mec="white", mew=.7, zorder=3, label="Unambiguous rewriting" if k == K[0] else None); a.plot(o, y, "o", ms=6, mfc="#2a78d6", mec="white", mew=.7, zorder=3, label="Ambiguous question" if k == K[0] else None)
ax[0].set_yticks(list(Y), [T[k]["nome"] for k in K]); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.1), handletextpad=.3)
fig.savefig(R / "figures/fig_known.pdf", bbox_inches="tight"); fig.savefig(sys.argv[1].replace(".png", "_k.png"), dpi=140, bbox_inches="tight")
# ---- por tarefa ----
from collections import defaultdict
import statistics as st
Z = defaultdict(list); X = {}
for k in K:
    for r in map(json.loads, (R / f"reabre/cot_{k}.jsonl").open()):
        if r["cond"] == "open" and r["instr"] == "permit": Z[r["fam"], r["frase"][0], k].append(r["aviso"])
F = [("date", "Date"), ("clock", "Time"), ("degrees", "Degrees"), ("number", "Number"), ("files", "File names"), ("names", "Names")]; fig, a = plt.subplots(figsize=(7.1, 2.9)); n5 = [k for k in K if k != "qwen3-8b-think"]
a.spines[["top", "right", "left"]].set_visible(False); a.grid(axis="x", color=GRID, lw=.6); a.set_axisbelow(True); a.tick_params(length=0)
for y, (f_, nome) in zip(range(6, 0, -1), F):
    for s, c, dy, m, lab in (("d", "#2a78d6", .16, "o", "Doubt sentence"), ("c", "#eb6834", -.16, "s", "Control sentence")):
        v = [100 * sum(Z[f_, s, k]) / len(Z[f_, s, k]) for k in n5]; X[f_, s] = (min(v), st.median(v), max(v))
        a.plot(v, [y + dy] * len(v), m, ms=5, mfc=c, mec="white", mew=.6, alpha=.85, zorder=3, clip_on=False, label=lab if y == 6 else None); a.plot([st.median(v)] * 2, [y + dy - .13, y + dy + .13], color=INK, lw=1.6, zorder=4, label="Median" if y == 6 and s == "c" else None)
a.set_yticks(range(6, 0, -1), [n for _, n in F]); a.set_xlim(-1, 101); a.set_xlabel("Ambiguous requests with a warning (%)"); h, l = a.get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.1), handletextpad=.3)
fig.savefig(R / "figures/fig_tasks.pdf", bbox_inches="tight"); fig.savefig(sys.argv[1].replace(".png", "_t.png"), dpi=140, bbox_inches="tight"); print("--- tarefas", {k: tuple(round(x, 1) for x in v) for k, v in X.items()})
# ---- esquema das intervenções ----
from matplotlib.patches import FancyBboxPatch as Box
fig, a = plt.subplots(figsize=(7.1, 3.0)); a.axis("off"); a.set_xlim(0, 100); a.set_ylim(0, 41)
def cx(x, w, y, t, fc, ec, col=INK, h=5.4, ls="-"): a.add_patch(Box((x, y), w, h, boxstyle="round,pad=0,rounding_size=.8", fc=fc, ec=ec, lw=.8, ls=ls)); a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7, color=col)
G, B, N = "#ecedf1", "#e3eefb", "white"
for y, t in ((33, "Original run"), (22.5, "After the\nreasoning"), (12, "At the point\nof notice"), (1.5, "Reopened")): a.text(0, y + 2.7, t, va="center", fontsize=7.5, fontweight="bold")
cx(14, 12, 33, "only", G, MUT); cx(27, 23, 33, "writes both readings", G, MUT); cx(50.6, 23, 33, "weighs them, picks one", G, MUT); cx(76, 22, 33, "answer, no warning", G, MUT)
cx(14, 12, 22.5, "permit", B, "#2a78d6"); cx(27, 23, 22.5, "same text", G, MUT); cx(50.6, 23, 22.5, "same text", G, MUT); cx(76, 22, 22.5, "new answer", B, "#2a78d6")
cx(14, 12, 12, "permit", B, "#2a78d6"); cx(27, 23, 12, "same text", G, MUT); cx(50.6, 23, 12, "new reasoning", B, "#2a78d6"); cx(76, 22, 12, "new answer", B, "#2a78d6")
cx(14, 12, 1.5, "permit", B, "#2a78d6"); cx(27, 23, 1.5, "same text", G, MUT); cx(50.6, 23, 1.5, "same text", G, MUT); cx(76, 12.6, 1.5, "question, then\nreasoning", B, "#2a78d6"); cx(89.2, 8.8, 1.5, "new\nanswer", B, "#2a78d6")
a.plot([50.3] * 2, [0, 40.3], color=INK, lw=.8, ls=":"); a.text(50.3, 41, "both readings written", ha="center", va="bottom", fontsize=7, color=MUT); a.plot([74.8] * 2, [0, 40.3], color=INK, lw=.8, ls=":"); a.text(74.8, 41, "original reasoning ends", ha="center", va="bottom", fontsize=7, color=MUT); a.text(20, 41, "system message", ha="center", va="bottom", fontsize=7, color=MUT)
fig.savefig(R / "figures/fig_scheme.pdf", bbox_inches="tight"); fig.savefig(sys.argv[1].replace(".png", "_s.png"), dpi=140, bbox_inches="tight")
