"""Conferências do desenho antes de rodar qualquer modelo."""
from collections import Counter, defaultdict
from especificacao import *
W = worklist(100); print(len(W), "chamadas por modelo;", len({(w['system'], w['user']) for w in W}), "prompts distintos")
assert len({w["key"] for w in W}) == len(W)
assert Counter(LIB[t].cls for t in TARGETS) == {"R": 4, "CF": 4, "CS": 4}, Counter(LIB[t].cls for t in TARGETS)
K = defaultdict(set)
for w in W:
    p, m = w["prefix"], w["map"]
    ts = [w["target"]] if w["target"] else [t for t in TARGETS if LIB[t].fam == w["fam"]]
    for t in ts:
        k = w["K"][t] if w["target"] is None else w["K"]; K[t, w["cond"]].add(k)
        c = LIB[t].canon(p)
        # resposta canônica exibida (com e sem eco do prefixo) tem de ser lida como correta
        for txt in (tr(c, m), tr(p + c, m), " ".join(tr(c, m))):
            assert outcome(t, p, normalize(txt, p, m), txt, "stop") == "correct", (t, p, txt, normalize(txt, p, m))
        for r in library(w["fam"]):                         # cada rival é lido como outra regra ou deslize
            if r != t and not LIB[t].ok(p, LIB[r].canon(p)):
                txt = tr(LIB[r].canon(p), m); y = outcome(t, p, normalize(txt, p, m), txt, "stop")
                assert y in ("other_rule", "slip"), (t, r, p, y)
print(f"{'alvo':9s} cls " + " ".join(f"{c:>9s}" for c in ("bare", "partial", "examples", "rule")))
for t in TARGETS:
    v = [sorted(K[t, c]) for c in ("bare", "partial", "examples", "rule")]
    print(f"{t:9s} {LIB[t].cls:3s} " + " ".join(f"{str(x):>9s}" for x in v))
    assert v[2] == [0] and v[3] == [0] and min(v[1]) >= 1 and max(v[1]) < min(v[0]), t
print("tudo certo")
for c in ("bare", "partial", "examples", "rule", "amb_rule"):
    w = next(w for w in W if w["cond"] == c and w["fam"] == "W" and w["novel"]); print(f"--- {c} {w['target']}\n{w['user']}")
