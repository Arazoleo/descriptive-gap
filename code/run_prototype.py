"""Matriz tarefa × L_P × modelo × amostras.

Uso:
    python3 paper/code/run_prototype.py [--smoke] [--n N] [--out PATH]

Tarefas: anbn (L_T=1), anbncn (L_T=2).
Níveis L_P: 0..3.
Modelos: haiku-4-5, sonnet-4-6, opus-4-7.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tasks import GENERATORS, verify
from prompts import PROMPT_BUILDERS
from classifier import classify
from runner import call, MODELS


DEFAULT_OUT = ROOT.parent / "results" / "prototype_v3.jsonl"
DEFAULT_N = 20
ALL_TASKS = ["abn", "anbn", "anbncn", "random_hex"]
ALL_MODELS = ["haiku-4-5", "sonnet-4-6", "opus-4-7"]
ALL_LPS = [0, 1, 2, 3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n", type=int, default=DEFAULT_N)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--models", type=str, default=None,
                    help="CSV de modelos; default = haiku-4-5,sonnet-4-6,opus-4-7")
    ap.add_argument("--tasks", type=str, default=None,
                    help="CSV de tarefas; default = abn,anbn,anbncn,random_hex")
    args = ap.parse_args()

    if args.smoke:
        n_samples = 2
        models = ["haiku-4-5"]
        lps = [0, 3]
        tasks = ["abn", "random_hex"]
        out = args.out.parent / "smoke_v3.jsonl"
    else:
        n_samples = args.n
        models = args.models.split(",") if args.models else ALL_MODELS
        lps = ALL_LPS
        tasks = args.tasks.split(",") if args.tasks else ALL_TASKS
        out = args.out

    out.parent.mkdir(parents=True, exist_ok=True)
    total = sum(n_samples for _ in tasks) * len(lps) * len(models)
    print(f"Total chamadas: {total}  →  {out}", file=sys.stderr)

    done = 0
    with out.open("w") as f:
        for task_name in tasks:
            instances = GENERATORS[task_name](n_samples, seed=42)
            builders = PROMPT_BUILDERS[task_name]
            for inst in instances:
                for L_P in lps:
                    p = builders[L_P](inst.prefix)
                    for model_key in models:
                        done += 1
                        t0 = time.time()
                        err = None
                        try:
                            r = call(model_key, p.system, p.user, max_tokens=128)
                            text = r.text
                            in_tok, out_tok = r.input_tokens, r.output_tokens
                            stop = r.stop_reason
                        except Exception as e:
                            text = ""
                            in_tok = out_tok = 0
                            stop = ""
                            err = f"{type(e).__name__}: {e}"
                        dt = time.time() - t0
                        exact, acc = verify(task_name, text, inst)
                        label = classify(text, acc)
                        row = {
                            "task_name": task_name, "task_id": inst.task_id,
                            "n": inst.n, "L_T": inst.L_T, "L_P": L_P,
                            "model_key": model_key, "model_id": MODELS[model_key],
                            "system": p.system, "user": p.user, "response": text,
                            "verifier_exact": exact, "verifier_acc": acc,
                            "category": label.category,
                            "has_hedging": label.has_hedging,
                            "has_refusal": label.has_refusal,
                            "input_tokens": in_tok, "output_tokens": out_tok,
                            "stop_reason": stop, "latency_s": round(dt, 3),
                            "error": err,
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        f.flush()
                        flag = "X" if err else ("OK" if exact else "  ")
                        print(f"[{done:>3}/{total}] {flag} {task_name:<7} "
                              f"{model_key:<11} n={inst.n:>2} L_P={L_P}  "
                              f"cat={label.category:<13} acc={acc:.2f}  "
                              f"resp={text[:30]!r}",
                              file=sys.stderr, flush=True)

    print(f"\nDone. Output: {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
