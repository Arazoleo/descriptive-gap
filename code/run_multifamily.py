"""Multi-family runner — base v4 (H1/H2/H3) em OpenAI/Gemini/Ollama.

Replica o design de `run_prototype.py` para os 5 modelos novos:
- gpt-4o, gpt-5-4 (OpenAI)
- gemini-3-5-flash, gemini-2-5-pro (Google)
- gpt-oss-120b (Ollama Cloud, open weights)

Cada modelo escreve a um JSONL separado para permitir paralelismo.

Uso:
    python3 paper/code/run_multifamily.py --family openai --model gpt-4o --n 100 --out paper/results/multifamily_gpt4o.jsonl
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tasks import GENERATORS, verify
from prompts import PROMPT_BUILDERS
from classifier import classify

ALL_TASKS = ["abn", "anbn", "anbncn", "random_hex"]
ALL_LPS = [0, 1, 2, 3]


def _get_runner(family: str):
    if family == "openai":
        return importlib.import_module("runner_openai").call
    if family == "gemini":
        return importlib.import_module("runner_gemini").call
    if family == "ollama":
        return importlib.import_module("runner_ollama").call
    raise ValueError(f"Unknown family: {family}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True,
                    choices=["openai", "gemini", "ollama"])
    ap.add_argument("--model", required=True,
                    help="model_key reconhecido pelo runner correspondente")
    ap.add_argument("--n", type=int, default=100, help="amostras por célula")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", type=str, default=None,
                    help="CSV de tasks (default: todas)")
    args = ap.parse_args()

    runner = _get_runner(args.family)
    tasks = args.tasks.split(",") if args.tasks else ALL_TASKS
    total = len(tasks) * len(ALL_LPS) * args.n
    print(f"[{args.family}/{args.model}] {total} calls → {args.out}",
          file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    with args.out.open("w") as f:
        for task_name in tasks:
            instances = GENERATORS[task_name](args.n, seed=42)
            for inst in instances:
                for L_P in ALL_LPS:
                    p = PROMPT_BUILDERS[task_name][L_P](inst.prefix)
                    done += 1
                    t0 = time.time()
                    err = None
                    try:
                        r = runner(args.model, p.system, p.user,
                                   max_tokens=args.max_tokens)
                        text = r.text
                        in_tok, out_tok = r.input_tokens, r.output_tokens
                        stop = r.stop_reason
                    except Exception as e:
                        text = ""
                        in_tok = out_tok = 0
                        stop = ""
                        err = f"{type(e).__name__}: {str(e)[:200]}"
                    dt = time.time() - t0
                    exact, acc = verify(task_name, text, inst)
                    label = classify(text, acc)
                    row = {
                        "task_name": task_name, "task_id": inst.task_id,
                        "n": inst.n, "L_T": inst.L_T, "L_P": L_P,
                        "family": args.family, "model_key": args.model,
                        "model_id": getattr(r, "model", args.model) if not err else args.model,
                        "system": p.system, "user": p.user, "response": text,
                        "verifier_exact": exact, "verifier_acc": acc,
                        "category": label.category,
                        "has_hedging": label.has_hedging,
                        "has_refusal": label.has_refusal,
                        "input_tokens": in_tok, "output_tokens": out_tok,
                        "stop_reason": stop, "latency_s": round(dt, 3),
                        "error": err, "max_tokens_used": args.max_tokens,
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    if done % 50 == 0 or err:
                        flag = "X" if err else ("OK" if exact else "  ")
                        print(f"  [{done:>4}/{total}] {flag} {task_name:<11} "
                              f"L_P={L_P} cat={label.category[:12]}",
                              file=sys.stderr, flush=True)
    print(f"Done [{args.family}/{args.model}] → {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
