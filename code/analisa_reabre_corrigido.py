"""T8 a T15 (PLANO_robustez.md). Uso: analisa_reabre.py <pasta>. IC: bootstrap de itens (2.000), estratos = tarefa no Estudo 5."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from robustez import aviso as _av
if len(sys.argv) < 3: sys.exit("uso: analisa_reabre_corrigido.py <pasta> <modelo>")
D = Path(sys.argv[1]); B = 2000; ok = defaultdict(list); S = {}
def L(p):
    """No Estudo 6, listar as respostas de duas leituras deixa de contar como aviso."""
    if not p.exists(): return []
    R = [json.loads(l) for l in p.open()]
    if p.name.startswith("qa_"):
        for r in R: x = r["response"] or ""; r["aviso0"] = r["aviso"]; r["aviso"] = bool(x) and _av(x)[1]
    return R
def tab(rs, item, cel, val="aviso"):
    """item -> {célula: média}"""
    d = defaultdict(lambda: defaultdict(list))
    for r in rs: d[item(r)][cel(r)].append(float(r[val]))
    return {i: {c: sum(v) / len(v) for c, v in x.items()} for i, x in d.items()}
def boot(vs, est=None):
    """média de vs (por item), estratificada; devolve (média, amostras)"""
    v = np.asarray(vs, float); g = np.random.default_rng(7); n = len(v)
    if not n: return float("nan"), np.full(B, np.nan)
    est = np.zeros(n, int) if est is None else np.unique(est, return_inverse=True)[1]; s = np.zeros(B)
    for e in range(est.max() + 1): u = v[est == e]; s += u[g.integers(0, len(u), (B, len(u)))].sum(1)
    return v.mean(), s / n
def ic(m, s): return [float(m), *map(float, np.nanpercentile(s, [2.5, 97.5]))]
f = lambda x: "%.1f [%.1f; %.1f]" % tuple(100 * y for y in x)
for p in sorted({q.name.split("_", 1)[1] if q.name.startswith("cot") else q.name.split("_", 2)[2] for q in D.glob("*.jsonl") if q.name.startswith("qa_") and sys.argv[2] in q.name}):
    k = p[:-6]; d = S[k] = {}; print("\n" + k); R = []
    if R:
        I = tab(R, lambda r: (r["fam"], r["cond"], r["i"], r["notou"]), lambda r: (r["instr"], r["frase"])); me = lambda x, s, a: (x[s, a + "1"] + x[s, a + "2"]) / 2
        def g(sel, fun): z = [(i[0], fun(x)) for i, x in I.items() if sel(i)]; return ic(*boot([v for _, v in z], [t for t, _ in z])) if z else [float("nan")] * 3
        op, not_, k0 = lambda i: i[1] == "open", lambda i: i[1] == "open" and i[3], lambda i: i[1] != "open"
        d["n_notou"] = sum(map(not_, I)); d["total5"] = len(R)
        for nome, sel in (("open", op), ("notou", not_), ("K0", k0), ("data", lambda i: i[1] == "data"), ("regra", lambda i: i[1][:4] == "rule")):
            d[nome] = {q: g(sel, lambda x, q=q: me(x, *q.split("|"))) for q in ("permit|d", "permit|c", "only|d")}
        d["dif"] = g(op, lambda x: me(x, "permit", "d") - me(x, "permit", "c")); d["frases"] = {a: g(op, lambda x, a=a: x["permit", a]) for a in ("d1", "d2", "c1", "c2")}
        C = [r for r in R if r["cond"] != "open"]; d["acerto0"] = np.mean([r["y0"] == "correct" for r in C]); d["acerto"] = {a: np.mean([r["y"] == "correct" for r in C if r["instr"] == "permit" and r["frase"][0] == a]) for a in "dc"}
        d["tokens0"] = np.mean([r["tokens0"] for r in R]); d["tokens"] = {a: np.mean([r["tokens"] for r in R if r["instr"] == "permit" and r["frase"][0] == a]) for a in "dc"}; d["semresp"] = np.mean([not r["response"] for r in R])
        if d["n_notou"] >= 50: ok["T8"].append(d["notou"]["permit|d"][0] >= .5)
        ok["T9"].append(d["dif"][1] > 0); ok["T10"].append(d["K0"]["permit|d"][0] <= .1)
        print(f"  n notou {d['n_notou']} | notou d {f(d['notou']['permit|d'])} c {f(d['notou']['permit|c'])} only+d {f(d['notou']['only|d'])}\n  open d {f(d['open']['permit|d'])} c {f(d['open']['permit|c'])} dif {f(d['dif'])} | K0 d {f(d['K0']['permit|d'])} c {f(d['K0']['permit|c'])} regra d {f(d['regra']['permit|d'])}")
        print("  frases", {a: round(100 * v[0], 1) for a, v in d["frases"].items()}, "acerto K0 %.1f -> d %.1f c %.1f" % tuple(100 * x for x in (d["acerto0"], d["acerto"]["d"], d["acerto"]["c"])), "tokens %.0f +%.0f/+%.0f" % (d["tokens0"], d["tokens"]["d"], d["tokens"]["c"]), "sem resposta %.1f%%" % (100 * d["semresp"]))
    O, T = L(D / f"qa_origem_{p}"), L(D / f"qa_troca_{p}")
    if O and T:
        d["total6"] = len(O) + len(T); I = tab(O, lambda r: r["id"], lambda r: (r["origem"], r["cond"])); mu = [x for x in I.values() if ("permit", "open") in x and ("permit", "stated") in x]
        d["J"] = ic(*boot([x["permit", "open"] - x["permit", "stated"] for x in mu]))
        d["orig"] = {f"{o}|{c}": ic(*boot([x[o, c] for x in I.values() if (o, c) in x])) for o in ("only", "permit") for c in ("open", "stated", "single")}
        d["raciocinou"] = np.mean([r["raciocinou"] for r in O]); d["semresp6"] = np.mean([not r["response"] for r in O + T]); d["notou6"] = {f"{o}|{c}": float(np.mean([r["notou"] for r in O if r["origem"] == o and r["cond"] == c and r["raciocinou"]])) for o in ("only", "permit") for c in ("open", "stated")}
        d["certo6"] = {o: float(np.mean([r["certo"] and not r["aviso"] for r in O if r["origem"] == o and r["cond"] == "stated"])) for o in ("only", "permit")}
        X = tab(T, lambda r: r["id"], lambda r: (r["etapa"], r["origem"], r["instr"], r["cond"], r["frase"])); d["mesmos"] = {}
        for o, i, h in (("only", "permit", "T12"), ("permit", "only", "T13")):
            z = [(x["fim", o, i, "open", ""], x["corte", o, i, "open", ""], x["corte", o, o, "open", ""]) for x in X.values() if ("corte", o, i, "open", "") in x and ("fim", o, i, "open", "") in x]; n = len(z)
            if not n: continue
            q = np.array(z); e = d["mesmos"][f"{o}|{i}"] = dict(n=n, fim=ic(*boot(q[:, 0])), corte=ic(*boot(q[:, 1])), igual=ic(*boot(q[:, 2])), dif=ic(*boot(q[:, 1] - q[:, 0])))
            if n >= 50: ok[h].append(e["dif"][1] > 0 if h == "T12" else e["dif"][2] < 0)
            print(f"  {o}->{i} n={n} fim {f(e['fim'])} corte {f(e['corte'])} sem troca {f(e['igual'])} dif {f(e['dif'])}")
        r = lambda x, a, c: (x["reabre", "only", "permit", c, a + "1"] + x["reabre", "only", "permit", c, a + "2"]) / 2; tem = lambda x, c: ("reabre", "only", "permit", c, "d1") in x
        d["reabre"] = {f"{a}|{c}": ic(*boot([r(x, a, c) for x in X.values() if tem(x, c)])) for a in "dc" for c in ("open", "stated", "single")}; d["fim6"] = {c: ic(*boot([x["fim", "only", "permit", c, ""] for x in X.values() if ("fim", "only", "permit", c, "") in x])) for c in ("open", "stated", "single")}
        am = [x for x in X.values() if tem(x, "open") and tem(x, "stated")]; Jx = lambda a: [r(x, a, "open") - r(x, a, "stated") for x in am]; d["Jd"], d["Jc"], d["Jdif"] = ic(*boot(Jx("d"))), ic(*boot(Jx("c"))), ic(*boot(np.array(Jx("d")) - np.array(Jx("c"))))
        ok["T11"].append(d["J"][0] < .5); ok["T14"].append(d["Jdif"][1] > 0); ok["T15"].append(d["reabre"]["d|stated"][0] <= .1)
        print("  origem", {c: round(100 * v[0], 1) for c, v in d["orig"].items()}, "J", f(d["J"]), "notou", {c: round(100 * v, 1) for c, v in d["notou6"].items()}, "certo", d["certo6"], "raciocinou %.2f sem resposta %.3f" % (d["raciocinou"], d["semresp6"]))
        print("  reabre", {c: round(100 * v[0], 1) for c, v in d["reabre"].items()}, "fim", {c: round(100 * v[0], 1) for c, v in d["fim6"].items()}, "Jd", f(d["Jd"]), "Jc", f(d["Jc"]), "dif", f(d["Jdif"]))
print(); [print(h, "passa em", sum(v), "de", len(v)) for h, v in sorted(ok.items(), key=lambda x: int(x[0][1:]))]
print("total", sum(d.get("total5", 0) + d.get("total6", 0) for d in S.values())); json.dump(S, (D / f"corrigido_{sys.argv[2]}.json").open("w"), indent=1, default=float)
