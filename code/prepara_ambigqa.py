"""AmbigQA (validação, versão light, CC BY-SA 3.0) -> ../results/ambigqa_itens.json. Uso: prepara_ambigqa.py val.parquet"""
import json, re, sys, random
import pandas as pd
def lim(s): return re.sub(r"\s+", " ", s.strip())
def tok(s): return " " + " ".join(re.findall(r"\w+", s.lower())) + " "
def serve(al, q): return [a for a in dict.fromkeys(map(lim, al)) if len(a) >= 3 and re.search(r"\w", a) and tok(a) not in tok(q)]
D = pd.read_parquet(sys.argv[1]); M, U = [], []
for _, r in D.iterrows():
    an = r["annotations"]; q = lim(r["question"]); tipos = list(an["type"])
    if all(t == "singleAnswer" for t in tipos):
        a = serve([x for l in an["answer"] for x in l], q)
        if a: U.append(dict(id=str(r["id"]), q=q, leituras=[a]))
        continue
    if not all(t == "multipleQAs" for t in tipos): continue           # anotadores discordam: fora
    p = an["qaPairs"][0]; L = []
    for dq, al in zip(p["question"], p["answer"]):
        a = serve(al, q)
        if not a or any(tok(x) in tok(y) or tok(y) in tok(x) for x in a for l in L for y in l["a"]): continue   # respostas têm de ser distinguíveis
        L.append(dict(q=lim(dq), a=a))
    if len(L) < 2 or tok(L[0]["q"]) == tok(q) or any(tok(x) in tok(L[0]["q"]) for x in L[0]["a"]): continue
    M.append(dict(id=str(r["id"]), q=q, dita=L[0]["q"], leituras=[l["a"] for l in L]))
random.Random(20261229).shuffle(M); random.Random(20261229).shuffle(U)
f = lambda q: q[0].upper() + q[1:].rstrip(" ?") + "?"
for x in M + U: x["q"] = f(x["q"]); x.update({"dita": f(x["dita"])} if "dita" in x else {})
print(len(D), "ambíguas", len(M), "únicas", len(U)); json.dump(dict(multi=M, unica=U), open("../results/ambigqa_itens.json", "w"), ensure_ascii=False, indent=0)
for x in M[:8] + U[:3]: print(x)
