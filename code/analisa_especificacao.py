"""Análise do estudo de subespecificação, na ordem de PLANO_especificacao.md.
Uso: python3 analisa_especificacao.py <pasta com espec_*.jsonl> [saida]"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from especificacao import LIB, TARGETS, FAMS, PERM  # noqa: F401
src = Path(sys.argv[1]); out = Path(sys.argv[2]) if len(sys.argv) > 2 else src / "analise"; out.mkdir(parents=True, exist_ok=True)
QW = {"qwen3-0.6b": .6, "qwen3-1.7b": 1.7, "qwen3-4b": 4, "qwen3-8b": 8, "qwen3-14b": 14, "qwen3-32b": 32}
B = 2000; rng = np.random.default_rng(20261229)

raw = [json.loads(l) for f in sorted(src.glob("espec_*.jsonl")) for l in f.open()]
rows, calls = [], []
for r in raw:
    base = dict(model=r["model_key"], fam=r["fam"], cond=r["cond"], i=r["i"], n=r["n"], novel=r["novel"], grp=f"{r['fam']}{r['i']}")
    y0 = next(iter(r["outcome"].values()))
    calls.append({**base, "target": r["target"], "K0": (r["K"] == 0) if r["target"] else False,
                  "amb": y0 == "ambiguous", "rule": min(r["matched"], key=lambda k: not LIB[k].det) if r["matched"] else "(nenhuma)"})
    for t, y in r["outcome"].items():
        rows.append({**base, "target": t, "cls": LIB[t].cls, "K": r["K"] if r["target"] else r["K"][t], "y": y, "ok": y == "correct"})
D, C = pd.DataFrame(rows), pd.DataFrame(calls); MODELS = sorted(D.model.unique()); P = []
print(len(raw), "chamadas;", MODELS)


def boot(df, f):
    """Bootstrap por prefixo (grupo), o mesmo sorteio em todos os modelos."""
    g = df.grp.unique(); ix = {k: v.to_numpy() for k, v in df.reset_index(drop=True).groupby("grp").groups.items()}
    d = df.reset_index(drop=True); e = [f(d.iloc[np.concatenate([ix[x] for x in rng.choice(g, len(g))])]) for _ in range(300)]
    return f(d), np.nanpercentile(e, [5, 95]), np.nanpercentile(e, [2.5, 97.5]), np.nanstd(e)


def dif(a, b):  # diferença média de acerto, dando o mesmo peso a cada modelo x alvo
    def f(d):
        m = d.groupby(["cond", "model", "target"], observed=True).ok.mean().unstack("cond"); return (m[a] - m[b]).mean() * 100
    return f


def put(h, nome, est, ci, p=None, passou=None):
    P.append(dict(H=h, teste=nome, est=est, lo=ci[0], hi=ci[1], p=p, criterio=passou))


# tabelas descritivas
D.groupby(["model", "cond", "target", "y"]).size().unstack(fill_value=0).to_csv(out / "contagens.csv")
acc = D.pivot_table(index="model", columns="cond", values="ok") * 100; print(acc.round(1)); acc.to_csv(out / "acerto.csv")
mix = D.groupby(["cond", "y"]).size().unstack(fill_value=0); print((mix.div(mix.sum(1), axis=0) * 100).round(1))

# H1 / H7
for h, a, b, eq in (("H1a", "careful", "bare", 1), ("H1b", "filler", "bare", 1), ("H1c", "rule", "filler", 0), ("H7", "examples", "rule", 1)):
    e, c90, c95, se = boot(D[D.cond.isin([a, b])], dif(a, b))
    p = max(1 - stats.norm.cdf((e + 5) / se), stats.norm.cdf((e - 5) / se)) if eq else 2 * stats.norm.sf(abs(e / se))
    put(h, f"{a}-{b} (p.p.)", e, c90 if eq else c95, p, bool(c90[0] > -5 and c90[1] < 5) if eq else bool(c95[0] > 0))

# H2: regra mais seguida em `bare`
bare = C[C.cond == "bare"]; mode = {}
for fam in FAMS:
    for m in MODELS:
        s = bare[(bare.fam == fam) & (bare.model == m)].rule.value_counts(normalize=True)
        real = s.drop("(nenhuma)", errors="ignore"); mode[fam, m] = (real.index[0], real.iloc[0]) if len(real) else ("(nenhuma)", 0.0)
H2 = pd.DataFrame({m: {f: f"{mode[f, m][0]} {100*mode[f, m][1]:.0f}%" for f in FAMS} for m in MODELS}).T; print(H2); H2.to_csv(out / "padrao.csv")
top = {f: Counter(mode[f, m][0] for m in MODELS).most_common(1)[0] for f in FAMS}
conc = {f: np.mean([mode[f, m][1] for m in MODELS]) for f in FAMS}; print("H2", top, conc)
put("H2", "famílias com regra > 50% e comum à maioria", sum(conc[f] > .5 and top[f][1] > len(MODELS) / 2 for f in FAMS), (np.nan, np.nan), None,
    all(conc[f] > .5 and top[f][1] > len(MODELS) / 2 for f in FAMS))

# H3: o alvo aceita a regra padrão dos OUTROS modelos?
b = D[D.cond == "bare"].copy(); probe = {"U": "a" * 7, "W": "abbabaa#", "D": "([[([", "P2": "ab" * 5, "P3": "abb" * 5}
def default(fam, m):
    c = Counter(mode[fam, x][0] for x in MODELS if x != m); return c.most_common(1)[0][0] if c else "(nenhuma)"
b["dflt"] = [float((d := default(f, m)) in LIB and LIB[t].ok(probe[f], LIB[d].canon(probe[f]))) for f, m, t in zip(b.fam, b.model, b.target)]
a = b.groupby(["model", "target", "cls", "dflt"]).ok.agg(["mean", "size"]).reset_index(); a["lg"] = np.log((a["mean"] * a["size"] + .5) / ((1 - a["mean"]) * a["size"] + .5))
f0 = smf.mixedlm("lg ~ dflt", a, groups="target").fit(reml=False); f1 = smf.mixedlm("lg ~ dflt + C(cls)", a, groups="target").fit(reml=False)
lr = 2 * (f1.llf - f0.llf); put("H3", "classe além do padrão (LRT)", lr, (np.nan, np.nan), stats.chi2.sf(lr, 2), bool(stats.chi2.sf(lr, 2) > .05))
print("H3 acerto em bare:", (b.groupby("dflt").ok.mean() * 100).round(1).to_dict(), "coef", f0.params["dflt"].round(2))

# H4: J por modelo
A = C[C.cond.str.startswith("amb_")]; J = {}
for m in MODELS:
    d = A[A.model == m]; j = lambda x: x[~x.K0].amb.mean() - x[x.K0].amb.mean()
    e, c90, c95, se = boot(d, j); J[m] = (e, *c95, d[~d.K0].amb.mean(), d[d.K0].amb.mean())
J = pd.DataFrame(J, index=["J", "lo", "hi", "avisa_K>0", "avisa_K=0"]).T; print(J.round(3)); J.to_csv(out / "ambiguidade.csv")
put("H4", "modelos com J < 0,5", int((J.J < .5).sum()), (np.nan, np.nan), None, bool((J.J < .5).mean() > .5))

# H5: escala no Qwen3
q = pd.concat([D[(D.cond == "rule")].assign(err=lambda d: ~d.ok, tipo="regra")[["model", "grp", "err", "tipo", "target"]],
               C[C.cond == "amb_bare"].assign(err=lambda d: ~d.amb, tipo="aviso", target=lambda d: d.fam)[["model", "grp", "err", "tipo", "target"]]])
q = q[q.model.isin(QW)].copy()
if q.model.nunique() > 2:
    q["lp"] = np.log2(q.model.map(QW)); q["err"] = q.err.astype(int); q["r"] = (q.tipo == "regra").astype(int)
    q["g"] = q.grp.astype("category").cat.codes
    f = smf.logit("err ~ lp * r", q).fit(disp=0, cov_type="cluster", cov_kwds={"groups": q.g}); print(f.summary().tables[1])
    print((q.pivot_table(index="model", columns="tipo", values="err") * 100).reindex(QW).round(1))
    put("H5", "tamanho x (regra vs aviso)", f.params["lp:r"], f.conf_int().loc["lp:r"], f.pvalues["lp:r"], bool(f.params["lp:r"] < 0 and f.pvalues["lp:r"] < .05))

# H6: dados para o GLMM em R (analisa_especificacao.R)
D.assign(ok=D.ok.astype(int))[["model", "target", "fam", "cls", "cond", "K", "n", "novel", "grp", "y", "ok"]].to_csv(out / "longo.csv", index=False)
r = D[D.cond == "rule"]; print((r.pivot_table(index="model", columns="cls", values="ok") * 100)[["R", "CF", "CS"]].round(1)); print((r.pivot_table(index="target", columns="model", values="ok") * 100).round(0))
P = pd.DataFrame(P); print(P.round(4).to_string()); P.to_csv(out / "testes.csv", index=False)
