"""Parte N: avisos espontâneos sem a ordem de dar só o resultado."""
import json, random, sys
from pathlib import Path
from collections import defaultdict
P = Path(__file__).resolve().parent.parent / "results/neutra"; T = ["date", "number", "clock", "names", "files", "degrees"]
random.seed(3); am = {(a, b): [] for a in (0, 1) for b in (0, 1)}; n50 = 0; tot = 0
print(f"{'modelo':18s} N   open  ambigu*  data ruleA ruleB vazias% notou&calou | open por tarefa", *T)
for f in sorted(P.glob("*.jsonl")):
    R = [json.loads(l) for l in f.open()]; m = lambda x, k="notice_any": 100 * sum(r[k] for r in x) / max(1, len(x)); by = defaultdict(list)
    for r in R:
        by[r["cond"]].append(r); by[r["cond"], r["fam"]].append(r)
        am[int(r["cond"] == "open"), int(r["notice_any"])].append((r["model_key"], r["key"], r["response"][:420]))
    o = by["open"]; tot += 1; n50 += m(o) < 50
    cal = [r for r in o if r["thought"] and "ambigu" in r["raw"][:max(r["raw"].rfind("</think>"), r["raw"].rfind("<channel|>"), r["raw"].rfind("<|channel|>final"), 0)].lower()]
    print(f"{f.stem[9:]:18s}{len(R)} {m(o):5.1f} {m(o,'notice'):6.1f}  {m(by['data']):5.1f} {m(by['ruleA']):5.1f} {m(by['ruleB']):5.1f}  {100*sum(r['y'] in('empty','truncated') for r in R)/len(R):4.1f}  {len(cal):3d}/{sum(not r['notice_any'] for r in cal):3d} |", *(f"{m(by['open', t]):4.0f}" for t in T))
print("N1: abaixo de 50% em", n50, "de", tot)
if len(sys.argv) > 1:
    for k, v in am.items(): print("\n=====", "K>0" if k[0] else "K=0", "marcado aviso" if k[1] else "marcado sem aviso", len(v)); [print("-", *x[:2], repr(x[2])) for x in random.sample(v, min(len(v), int(sys.argv[1])))]
