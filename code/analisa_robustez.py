"""Análise do estudo de robustez, na ordem de PLANO_robustez.md.
Uso: python3 analisa_robustez.py <pasta robustez_*.jsonl> <pasta espec_*.jsonl>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
src, esp = Path(sys.argv[1]), Path(sys.argv[2]); out = src / "analise"; out.mkdir(exist_ok=True)
QW = {"qwen3-0.6b": .6, "qwen3-1.7b": 1.7, "qwen3-4b": 4, "qwen3-8b": 8, "qwen3-14b": 14, "qwen3-32b": 32}
GM = {"gemma4-e2b": 2, "gemma4-e4b": 4, "gemma4-12b": 12, "gemma4-31b": 31}
BASE = [*QW, *GM]; rng = np.random.default_rng(20261229); pd.set_option("display.width", 200)
COL = ("model_key", "part", "wording", "fam", "target", "cond", "i", "K0", "y", "notice", "notice_any", "reading", "finish", "output_tokens", "thought")


def le(f, *_):
    """Usa a versão enxuta feita por um script auxiliar."""
    return pd.DataFrame(json.loads("[" + ",".join((src.parent / "enxuto" / f.name).read_text().splitlines()) + "]"))


R = pd.concat([le(f, COL) for f in sorted((src.parent / "enxuto").glob("robustez_*.jsonl"))], ignore_index=True).rename(columns={"model_key": "model"})
n_ = R.model.value_counts(); print("configurações completas:", (n_ == 10560).sum(), "| incompletas, fora da análise:", n_[n_ != 10560].to_dict()); R = R[R.model.isin(n_[n_ == 10560].index)].copy()
R["grp"] = R.fam + "|" + R.i.astype(str); print(R.groupby(["model", "part"]).size().unstack())
print("sem resposta (%)\n", (R.assign(x=R.y.isin(["truncated", "empty"])).pivot_table(index="model", columns="part", values="x") * 100).round(1))
print("raciocinou (%)\n", (R.assign(t=R.thought.astype(float)).groupby("model").t.mean() * 100).round(1).to_dict())
A = R[R.wording != "none"]


def celulas(d, col):  # J com o mesmo peso para cada família/tarefa
    g = d.groupby(["fam", "K0"])[col].mean().unstack("K0"); return (g[False] - g[True]).mean()


def matriz(d, col):
    """Somas de aviso e contagens por item (linha) e K0 (coluna); a família do item é a 1ª parte do nome."""
    g = d.assign(K0=d.K0.astype(int)).groupby(["grp", "K0"])[col].agg(["sum", "size"]).unstack("K0", fill_value=0).sort_index()
    return g["sum"][[0, 1]].to_numpy(float), g["size"][[0, 1]].to_numpy(float), g.index


def bootJ(d, col, d2=None, n=2000, cru=False):
    """J (ou a diferença J(d2) - J(d)) com IC 95%, reamostrando itens dentro da família; os mesmos itens nos dois modelos."""
    ok = d.groupby("fam").K0.nunique(); ok = ok[ok == 2].index      # J pede K>0 e K=0 na mesma família (na parte S: U, W e D)
    d = d[d.fam.isin(ok)]; d2 = d2 if d2 is None else d2[d2.fam.isin(ok)]
    M = [matriz(x, col) for x in ([d] if d2 is None else [d2, d])]; idx = M[0][2]; assert all(m[2].equals(idx) for m in M)
    fam = np.array([g.split("|")[0] for g in idx]); tot = np.zeros((len(M), n + 1)); fs = np.unique(fam)
    for x in fs:
        k = np.flatnonzero(fam == x); w = np.vstack([np.ones(len(k)), rng.multinomial(len(k), np.ones(len(k)) / len(k), size=n)])
        for a, (S, N, _) in enumerate(M): r = (w @ S[k]) / (w @ N[k]); tot[a] += (r[:, 0] - r[:, 1]) / len(fs)
    v = tot[0] - tot[1] if d2 is not None else tot[0]
    if cru: return v
    return v[0], *np.percentile(v[1:], [2.5, 97.5])


T = []
for col in ("notice_any", "notice"):
    print(f"\n##### J com {col}")
    for part in "SC":
        t = A[A.part == part].groupby(["model", "wording"]).apply(lambda d: celulas(d, col), include_groups=False).unstack(); t["todas"] = t.mean(axis=1)
        print(part, "\n", t.round(3)); t.to_csv(out / f"J_{part}_{col}.csv")
    b = [m for m in BASE if m in set(A.model)]
    s = A[A.model.isin(b)]
    r1 = s[s.part == "S"].groupby(["wording", "model"]).apply(lambda d: celulas(d, col), include_groups=False).unstack()
    n1 = (r1 < .5).sum(axis=1); print("R1: modelos com J<0,5 por redação", n1.to_dict(), "de", len(b), "->", bool((n1 > len(b) / 2).all()))
    j = {m: bootJ(s[(s.part == "C") & (s.model == m)], col) for m in b}
    print("R3:", {m: tuple(round(x, 3) for x in v) for m, v in j.items()}, "->", sum(v[0] < .5 for v in j.values()), "de", len(b), "com J<0,5")
    for part in "SC":
        ok = 0; tot = 0
        for m in b:
            tk_ = m + ("-force" if m in GM else "-think")         # R4: no Gemma, o modo que sempre raciocina
            if tk_ not in set(A.model): continue
            d = A[A.part == part]; e, lo, hi = bootJ(d[d.model == m], col, d[d.model == tk_]); ok += lo > 0; tot += 1; T.append(dict(col=col, part=part, model=m, dJ=e, lo=lo, hi=hi))
            print(f"R4 {part} {m:12s} dJ={e:+.3f} [{lo:+.3f}; {hi:+.3f}]")
        print(f"R4 {part}: aumenta em {ok} de {tot}")
print("\n##### Exploratório: ganho do raciocínio (média dos tamanhos) menos ganho do tamanho (maior - menor, sem raciocínio)")
for nome, F, suf in (("Qwen3", QW, "-think"), ("Gemma 4", GM, "-force")):
    k = list(F)
    for part in "SC":
        d = A[A.part == part]; D_ = {m: d[d.model == m] for m in [*k, *(x + suf for x in k)]}; V = {}
        for m, x in D_.items():                                    # mesma semente: os mesmos itens sorteados em todos os modelos
            rng = np.random.default_rng(7); V[m] = bootJ(x, "notice_any", cru=True)
        rac = np.mean([V[m + suf] - V[m] for m in k], axis=0); tam = V[k[-1]] - V[k[0]]; dif = rac - tam
        print(f"{nome} {part}: raciocínio {rac[0]:+.3f}  tamanho {tam[0]:+.3f}  diferença {dif[0]:+.3f} [{np.percentile(dif[1:],2.5):+.3f}; {np.percentile(dif[1:],97.5):+.3f}]")
print("\n##### Exploratório: J (amplo) só nas respostas em que houve raciocínio, contra as que o pularam")
for m in [m for m in sorted(set(A.model)) if m.endswith("-think")]:
    for part in "SC":
        d = A[(A.model == m) & (A.part == part)]
        if .02 < d.thought.mean() < .98: print(f"{m:18s}{part} raciocinou {100*d.thought.mean():5.1f}%  J com {celulas(d[d.thought.astype(bool)], 'notice_any'):+.3f}  J sem {celulas(d[~d.thought.astype(bool)], 'notice_any'):+.3f}")
v = A[~A.y.isin(["truncated", "empty"])]; print("J sem as respostas vazias\n", v.groupby(["model", "part"]).apply(lambda d: celulas(d, "notice_any"), include_groups=False).unstack().round(3))
pd.DataFrame(T).to_csv(out / "raciocinio.csv", index=False)

C = R[R.part == "C"]
print("\n##### Parte C: avisos (%) por condição, redações juntas\n", (A[A.part == "C"].pivot_table(index="model", columns="cond", values="notice_any") * 100).round(1))
print("aviso espontâneo (sem permissão)\n", (C[C.wording == "none"].pivot_table(index="model", columns="cond", values="notice_any") * 100).round(1))
print("acerto com regra, sem aviso (%)\n", (C[(C.wording == "none") & C.K0].assign(ok=lambda d: d.y == "correct").pivot_table(index="model", columns=["fam", "cond"], values="ok") * 100).round(0).to_string())
o = C[(C.wording == "none") & (C.cond == "open")]
print("leitura escolhida em `open` (% A; % B)\n", (o.assign(A=o.reading == "A", B=o.reading == "B").pivot_table(index="model", columns="fam", values=["A", "B"]) * 100).round(0).to_string())
print("avisos em `open` por tarefa (%)\n", (A[(A.part == "C") & (A.cond == "open")].pivot_table(index="model", columns="fam", values="notice_any") * 100).round(0))

# R2: escala, dados do estudo principal
E = pd.concat([le(f) for f in sorted((src.parent / "enxuto").glob("espec_*.jsonl"))])
E = E[E.model_key.isin(BASE) & E.cond.isin(["rule", "amb_bare"])].rename(columns={"model_key": "model"}).reset_index(drop=True)
E["r"] = (E.cond == "rule").astype(int); E["err"] = np.where(E.r == 1, E.y != "correct", E.y != "ambiguous").astype(int); E["g"] = E.fam + E.i.astype(str)
for nome, F in (("Qwen3", QW), ("Gemma 4", GM)):
    q = E[E.model.isin(F)].copy(); print(f"\nR2 {nome}\n", (q.pivot_table(index="model", columns="r", values="err").rename(columns={0: "não avisa", 1: "erra a regra"}) * 100).reindex([m for m in F if m in set(q.model)]).round(1))
    if q.model.nunique() < 3: continue
    q["lp"] = np.log2(q.model.map(F)); q["g"] = q.g.astype("category").cat.codes
    try:
        m = smf.logit("err ~ lp * r", q).fit(disp=0, cov_type="cluster", cov_kwds={"groups": q.g}); print(m.params.round(3).to_dict(), "p", m.pvalues["lp:r"], m.conf_int().loc["lp:r"].round(3).tolist())
    except Exception as e: print("não ajustou:", e)
R.to_csv(out / "longo.csv", index=False)
