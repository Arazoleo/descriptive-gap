"""Agreement between the two annotators and with the program (Section 4.8)."""
import csv, random
from pathlib import Path
R = list(csv.DictReader((Path(__file__).resolve().parent.parent / "results/annotation/labels.csv").open(encoding="utf-8")))
w = lambda r, c: r[c] == "warning"
def kappa(v, x="annotator_1", y="annotator_2"):
    n = len(v); po = sum(w(r, x) == w(r, y) for r in v) / n; p, q = (sum(w(r, c) for r in v) / n for c in (x, y)); pe = p * q + (1 - p) * (1 - q)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")
rd = random.Random(1); B = sorted(kappa([rd.choice(R) for _ in R]) for _ in range(4000))
print(f"agreement {sum(w(r, 'annotator_1') == w(r, 'annotator_2') for r in R)} of {len(R)}, kappa {kappa(R):.2f} [{B[100]:.2f}, {B[3899]:.2f}]")
for s in ("2", "3", "4-5", "6"):
    v = [r for r in R if r["study"] == s]; P = [r for r in v if w(r, "program_planned_rule")]; both = [r for r in v if w(r, "annotator_1") and w(r, "annotator_2")]
    print(f"study {s}: n {len(v)}, program agrees with 1/2: {sum(w(r, 'program_planned_rule') == w(r, 'annotator_1') for r in v)}/{sum(w(r, 'program_planned_rule') == w(r, 'annotator_2') for r in v)};",
          f"warnings by both {len(both)}, found by program {sum(w(r, 'program_planned_rule') for r in both)}; flagged {len(P)}, neither saw one {sum(not w(r, 'annotator_1') and not w(r, 'annotator_2') for r in P)}")
