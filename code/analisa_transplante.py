"""T1 a T5 (PLANO_robustez.md). Uso: python analisa_transplante.py <pasta results/transplante>. IC: bootstrap de itens dentro da tarefa."""
import json, random, sys
from collections import defaultdict
from pathlib import Path
D = Path(sys.argv[1]); random.seed(7); B = 1000
def media(v): return sum(v) / len(v) if v else float("nan")
def ic(rs, stat):
    """stat recebe a lista de linhas; reamostra itens (fam, cond, i) dentro de fam."""
    it = defaultdict(lambda: defaultdict(list))
    for r in rs: it[r["fam"]][r["cond"], r["i"], r["user"]].append(r)
    g = [list(x.values()) for x in it.values()]; o = []
    for _ in range(B):
        x = stat([r for q in g for c in random.choices(q, k=len(q)) for r in c])
        if x == x: o.append(x)
    o.sort(); return (stat(rs), o[int(.025 * len(o))], o[int(.975 * len(o)) - 1]) if o else (stat(rs), float("nan"), float("nan"))
def tx(rs, **k): return media([r["aviso"] for r in rs if all(r[a] == b for a, b in k.items())])
def f(x): return "%.1f [%.1f; %.1f]" % tuple(100 * y for y in x)
def razao(a, b, c):
    d = c - b; return (a - b) / d if d > 0 else float("nan")
ok = defaultdict(list)
for p in sorted(D.glob("transplante_*.jsonl")):
    k = p.stem[12:]; R = [json.loads(l) for l in p.open()]; op = [r for r in R if r["cond"] == "open"]; print("\n" + k, len(R), "cortadas por tamanho:", sum(r["finish"] == "length" for r in R))
    for o in ("only", "neutral", "permit"): print("  origem %-8s" % o, "  ".join("%s %.1f" % (i, 100 * tx(op, origem=o, instr=i)) for i in ("only", "neutral", "permit", "field")), "| aviso original %.1f" % (100 * media([r["aviso_orig"] for r in op if r["origem"] == o and r["instr"] == o])))
    t1 = ic(op, lambda x: razao(tx(x, origem="only", instr="permit"), tx(x, origem="only", instr="only"), tx(x, origem="permit", instr="permit"))); t2 = ic(op, lambda x: tx(x, origem="permit", instr="only"))
    F = [r for r in R if r["origem"] == "only" and r["instr"] == "field"]; t3 = ic([r for r in F if r["cond"] == "open" and r["notou"]], tx); fa = ic([r for r in F if r["cond"] == "data"], tx)
    ok["T1"].append(t1[0] >= .5); ok["T2"].append(t2[0] < .1); ok["T3"].append(t3[0] >= .8 and fa[0] <= .1)
    print("  T1 fração", f(t1), "| T2", f(t2), "| T3 notou", f(t3), "alarme falso", f(fa))
    q = D / f"corte_{k}.jsonl"
    if q.exists():
        C = [json.loads(l) for l in q.open()]; print("  corte", len(C), "itens", len({(r["origem"], r["user"]) for r in C}), "sem resposta %.1f%%" % (100 * media([not r["response"] for r in C])))
        for o in ("only", "permit"): print("    origem %-7s" % o, "  ".join("%s %s" % (i, f(ic([r for r in C if r["origem"] == o and r["instr"] == i], tx))) for i in ("only", "permit")))
        a, b = tx(C, origem="only", instr="permit"), tx(C, origem="permit", instr="permit"); t5 = tx(C, origem="permit", instr="only"); ok["T4"].append(b > 0 and a >= b / 2); ok["T5"].append(t5 < .1)
    q = D / f"curva_{k}.jsonl"
    if q.exists() and (D / f"corte_{k}.jsonl").exists():
        V = [json.loads(l) for l in q.open()]; z = [r for r in C if r["origem"] == "only" and r["instr"] == "permit"]; n = len({r["user"] for r in z})
        pts = [ic(z, tx)] + [ic([r for r in V if r["ponto"] == x], tx) for x in (25, 50, 75, 100)]; k0 = ic([r for r in V if r["ponto"] == "K0"], tx)
        print("    curva (n=%d)" % n, "  ".join("%d%%: %s" % (x, f(y)) for x, y in zip((0, 25, 50, 75, 100), pts)), "| K=0", f(k0), "| sem resposta %.1f%%" % (100 * media([not r["response"] for r in V])))
        if n >= 50: ok["T6"].append(pts[4][0] <= pts[0][0] / 2)
        ok["T7"].append(k0[0] <= .1)
print(); [print(h, "passa em", sum(v), "de", len(v)) for h, v in sorted(ok.items())]
