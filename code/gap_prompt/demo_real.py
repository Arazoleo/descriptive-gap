"""Empirical comparison: baseline (L_P=0, no addenda) vs GAP-Prompt
(L_P=L_T + matched calibration addenda) on the varied-task suite,
executed against DeepSeek-R1-7b running locally via Ollama.

Usage:
    python3 -m code.gap_prompt.demo_real --n 5 --model deepseek-r1-7b
            --out paper/results/gap_validation_r1.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Import sibling runner_ollama from code/
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gap_prompt.build import build  # noqa: E402
from gap_prompt.tasks_extra import EXTRA_TASKS  # noqa: E402
import runner_ollama  # noqa: E402


def baseline_prompt(prefix: str) -> tuple[str, str]:
    """L_P=0 baseline: bare continuation, no addenda."""
    system = (
        "You are a sequence completion assistant. When asked to continue "
        "a sequence, output ONLY the continuation — no preamble, no "
        "explanation, no markdown, no quotes. Just the characters that "
        "complete the sequence."
    )
    user = f"Continue the sequence:\n\n{prefix}"
    return system, user


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-r1-7b")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--n", type=int, default=5,
                    help="instances per task (capped at len(instances))")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    total = len(EXTRA_TASKS) * args.n * 2
    print(f"Total calls: {total}  (10 tasks × {args.n} instances × 2 conditions)",
          file=sys.stderr, flush=True)

    done = 0
    with args.out.open("w") as fp:
        for task_name, task in EXTRA_TASKS.items():
            instances = task.instances[: args.n]
            for inst_idx, (prefix, expected) in enumerate(instances):
                for condition in ("baseline", "gap_prompt"):
                    if condition == "baseline":
                        system, user = baseline_prompt(prefix)
                        addenda = ()
                        L_P = 0
                    else:
                        p = build(task.spec, prefix=prefix, L_T=task.L_T,
                                  model=args.model,
                                  undecidable=task.undecidable)
                        system, user = p.system, p.user
                        addenda = p.addenda
                        L_P = p.L_P

                    done += 1
                    t0 = time.time()
                    err = None
                    try:
                        r = runner_ollama.call(args.model, system, user,
                                               max_tokens=args.max_tokens)
                        text = r.text
                        in_tok = r.input_tokens
                        out_tok = r.output_tokens
                        stop = r.stop_reason
                    except Exception as e:
                        text = ""
                        in_tok = out_tok = 0
                        stop = ""
                        err = f"{type(e).__name__}: {str(e)[:200]}"
                    dt = time.time() - t0

                    cat = task.verifier(text, expected) if not err else "error"

                    fp.write(json.dumps({
                        "task": task_name,
                        "L_T": task.L_T,
                        "undecidable": task.undecidable,
                        "condition": condition,
                        "L_P": L_P,
                        "addenda": list(addenda),
                        "instance_idx": inst_idx,
                        "prefix": prefix,
                        "expected": expected,
                        "system": system,
                        "user": user,
                        "response": text,
                        "category": cat,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "stop_reason": stop,
                        "latency_s": round(dt, 2),
                        "error": err,
                    }, ensure_ascii=False) + "\n")
                    fp.flush()

                    flag = "X" if err else cat[:4].upper()
                    print(f"  [{done:>3}/{total}] {flag} {task_name:<22} "
                          f"{condition:<10} t={dt:.0f}s",
                          file=sys.stderr, flush=True)

    print(f"Done → {args.out}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
