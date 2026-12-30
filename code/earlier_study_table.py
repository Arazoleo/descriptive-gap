"""Table S8: responses (%) that followed neither the intended rule nor part of it, prefix alone, a^n b^n and a^n b^n c^n."""
import json, lzma
from collections import Counter, defaultdict
from pathlib import Path
D = defaultdict(Counter)
for p in sorted((Path(__file__).resolve().parent.parent / "results/earlier_study").glob("*.jsonl*")):
    for l in (lzma.open(p, "rt") if p.suffix == ".xz" else p.open()):
        r = json.loads(l)
        if r["L_P"] == 0 and r["task_id"].split("_")[0] in ("anbn", "anbncn"): D[r["model_id"]][r["category"]] += 1
for m, c in D.items(): print(m, sum(c.values()), dict(c))
