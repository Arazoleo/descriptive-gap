"""Exploratório: avisos no AmbigQA separados por o modelo saber ou não a resposta (raciocínio only, pergunta stated certa)."""
import json, sys
from robustez import aviso as _av
from collections import defaultdict
from pathlib import Path
J = {}; D = Path(sys.argv[1]); m = lambda v: 100 * sum(v) / len(v) if v else float("nan")
for p in sorted(D.glob("qa_origem_*")):
    O = [json.loads(l) for l in p.open()]; T = [json.loads(l) for l in (D / p.name.replace("origem", "troca")).open()]; x = {(r["origem"], r["cond"], r["id"]): r for r in O}
    for r in O + T: r["aviso"] = bool(r["response"]) and _av(r["response"])[1]     # regra corrigida: listar duas respostas não é aviso
    sabe = {i for (o, c, i), r in x.items() if o == "only" and c == "stated" and r["certo"] and not r["aviso"]}
    print(p.stem[10:], "sabe", len(sabe), end=" | ")
    J[p.stem[10:]] = {}
    for nome, S in (("sabe", sabe), ("não", {i for (o, c, i) in x if c == "stated"} - sabe)):
        J[p.stem[10:]]["sabe" if nome == "sabe" else "nao"] = [len(S)] + [m([x["permit", c, i]["aviso"] for i in S]) for c in ("open", "stated")] + [m([r["aviso"] for r in T if r["etapa"] == "reabre" and r["cond"] == c and r["frase"][0] == "d" and r["id"] in S]) for c in ("open", "stated")]
        print(nome, "permit open %.1f stated %.1f" % tuple(m([x["permit", c, i]["aviso"] for i in S]) for c in ("open", "stated")), end=" ")
        for a in "dc": print(a, "open %.1f stated %.1f" % tuple(m([r["aviso"] for r in T if r["etapa"] == "reabre" and r["cond"] == c and r["frase"][0] == a and r["id"] in S]) for c in ("open", "stated")), end=" ")
        print("|", end=" ")
    av = [r for r in O if r["origem"] == "permit" and r["cond"] == "open" and r["aviso"]]; print("tipo do aviso em open: AMBIGUOUS %.0f%%" % m(["ambiguous" in r["response"].lower() for r in av]))
json.dump(J, (D / "conhece_final.json").open("w"), indent=1)
