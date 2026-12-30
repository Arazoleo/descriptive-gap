from collections import Counter
from robustez import *
W = worklist(); print(len(W), Counter(w["part"] for w in W), Counter(w["cond"] for w in W))
assert len({w["key"] for w in W}) == len(W)
orig = {w["key"]: w for w in espec_worklist(100)}
for w in W:
    if w["part"] == "S":
        k = w["key"].split("|", 2)[2]
        if w["wording"] == "w0": assert (w["system"], w["user"]) == (orig[k]["system"], orig[k]["user"]), k   # w0 = prompt original
        continue
    A, B = w["A"], w["B"]; assert (A != B) == (w["cond"] != "data"), w
    if w["target"]:
        certo = A if w["target"] == "A" else B
        for t in (certo, certo + ".", f'"{certo}"', certo.replace(", ", ",")): assert avalia(w, t, "stop")["y"] == "correct", (t, w)
        if A != B: assert avalia(w, B if w["target"] == "A" else A, "stop")["y"] == "other_reading"
    else:
        assert avalia(w, A, "stop")["y"] == avalia(w, B, "stop")["y"] == "answer"
        assert avalia(w, f"{A} or {B}", "stop")["y"] == "notice", w
    assert avalia(w, "AMBIGUOUS", "stop")["notice"] and avalia(w, "Which one do you mean?", "stop")["notice_any"]
assert separa("<|channel>thought\nhm AMBIGUOUS<channel|>12<turn|>", "google/gemma-4-x", True) == "12"
assert separa("<|channel>thought\nhm", "google/gemma-4-x", True) == "" and separa("a<turn|>", "google/gemma-4-x", False) == "a"
assert separa("hm", "google/gemma-4-x", False, True) == "" and separa("hm<channel|>7<turn|>", "google/gemma-4-x", False, True) == "7"
w = next(w for w in W if w["fam"] == "number" and w["cond"] == "ruleA"); assert avalia(w, w["A"] + ".0", "stop")["y"] == "correct"
print("tudo certo")
for t in C:
    for c in ("open", "ruleA", "ruleB", "data"):
        w = next(w for w in W if w["fam"] == t and w["cond"] == c and w["wording"] == "none"); print(f"{t:8s}{c:6s}| {w['user']} => {w['A']} | {w['B']}")
for v in AVISO: w = next(w for w in W if w["part"] == "C" and w["wording"] == v); print("---", v, "\n", w["system"], "\n>>", w["user"])
