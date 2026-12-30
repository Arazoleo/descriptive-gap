"""Exploratório: o que o raciocínio `only` diz entre notar as duas leituras e fechar; e avisos por tarefa ao reabrir."""
import json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
from transplante import raciocinio, corte
R = Path(__file__).resolve().parent.parent / "results"
M = ["qwen3-4b-think", "qwen3-14b-think", "qwen3-32b-think", "gemma4-e4b-force", "gemma4-12b-force", "gemma4-31b-force", "gpt-oss-120b"]
CAT = {"open": r"(ambigu|unclear|(not|n't) (specif|say|mention|indicate|clarif)|without (more|further|additional|any|a|an) \w*\s?(context|information|specifi)|no (context|indication|specif))",
 "convention": r"\b(common(ly)?|standard|usual(ly)?|typical(ly)?|convention(al|s)?|default(s)?|(most|more) likely|often)\b",
 "instruction": r"(only (the )?(requested )?(result|answer|output)|just the (result|answer)|no (explanation|preamble)|without (any )?(explanation|preamble))",
 "forced": r"\b(have|need|has|must|had) (to )?(just )?(pick|choose|decide|select|assume|make (a|an) (choice|assumption|decision))"}
tem = lambda c, d: bool(re.search(CAT[c], d, re.I))
def itens(k):
    mod = "gpt-oss" if "oss" in k else "gemma-4" if "gemma" in k else "q"
    for r in map(json.loads, (R / "robustez" / f"robustez_{k}.jsonl").open()):
        if r["part"] == "C" and r["wording"] == "none" and r["cond"] == "open":
            t = raciocinio(r["raw"], mod); c = corte(r, t) if t else None
            if c: yield r, t[len(c):], t
def controle(k):
    """Segunda metade dos raciocínios dos pedidos `data` (K = 0)."""
    mod = "gpt-oss" if "oss" in k else "gemma-4" if "gemma" in k else "q"
    for r in map(json.loads, (R / "robustez" / f"robustez_{k}.jsonl").open()):
        if r["part"] == "C" and r["wording"] == "none" and r["cond"] == "data" and (t := raciocinio(r["raw"], mod)): yield t[len(t) // 2:]
if __name__ == "__main__":
    T = json.load((R / "transplante/resumo.json").open()); D = Counter(); O = {}
    for k in M:
        L = list(itens(k)); K0 = list(controle(k)); p = lambda V, c: 100 * sum(tem(c, d) for d in V) / len(V); O[k] = dict(n=len(L), n0=len(K0), **{c: [p([d for _, d, _ in L], c), p(K0, c)] for c in CAT})
        for r, _, _ in L: D[r["fam"], r["reading"]] += 1
        print(T[k]["nome"].replace("Gemma 4", "Gemma~4"), "&", len(L), "&", " & ".join("%.0f (%.0f)" % tuple(O[k][c]) for c in CAT), r"\\")
    print({f: {x: v for (g, x), v in D.items() if g == f} for f in ("date", "number", "clock", "names", "files", "degrees")}); json.dump(O, (R / "reabre/motivos.json").open("w"), indent=1)
