"""Análises exploratórias (NÃO previstas no plano)."""
import sys, json, glob, random
import pandas as pd
from especificacao import *
pd.set_option("display.width", 220, "display.max_columns", 30)
src = sys.argv[1]
D = pd.read_csv(f"{src}/analise/longo.csv"); D["trunc"] = D.y == "truncated"
M = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b", "qwen3-32b-think", "gemma4-31b", "gpt-oss-120b"]
M = [m for m in M if m in set(D.model)]
def t(d, i, c, v="ok"): return (d.pivot_table(index=i, columns=c, values=v) * 100).round(0)
print("acerto bare\n", t(D[D.cond == "bare"], "target", "model")[M]); print("acerto rule\n", t(D[D.cond == "rule"], "target", "model")[M])
x = D[D.cond.isin(["examples", "rule"])]; print("exemplos - regra\n", (t(x[x.cond == "examples"], "target", "model") - t(x[x.cond == "rule"], "target", "model"))[M])
print("truncadas em exemplos\n", t(x[x.cond == "examples"], "target", "model", "trunc")[M])
g = x[~x.trunc].groupby(["cond", "model", "target"]).ok.mean().unstack("cond"); print("H7 sem truncadas", round(100 * (g.examples - g.rule).mean(), 1))
print("tipo de erro, rule\n", (pd.crosstab([D[D.cond == "rule"].cls, D[D.cond == "rule"].model], D[D.cond == "rule"].y, normalize="index") * 100).round(0))
print("simbolos/n em rule\n", t(D[D.cond == "rule"], "model", "novel").loc[M], t(D[(D.cond == "rule") & (D.cls != "R")].assign(f=lambda d: pd.cut(d.n, [2, 7, 12, 17, 22])), "model", "f").loc[M])
A = D[D.cond.isin(["amb_partial", "amb_rule", "partial", "rule"]) & (D.cls != "R")]; print("custo da permissão\n", t(A, "model", "cond").loc[M])
A = D[D.cond.isin(["amb_bare", "amb_partial", "amb_rule"])].assign(av=lambda d: d.y == "ambiguous"); print("aviso por família\n", t(A, ["cond", "fam"], "model", "av")[M])
random.seed(4)
for f in sorted(glob.glob(f"{src}/espec_*.jsonl")):
    R = [json.loads(l) for l in open(f)]
    for c in ("bare", "rule"):
        o = [r for r in R if r["cond"] == c and "other" in r["outcome"].values()]
        for r in random.sample(o, min(4, len(o))): print(r["model_key"], c, r["target"], tr(r["prefix"], r["map"]), "->", repr(r["response"][:70]))
