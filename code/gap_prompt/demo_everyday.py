"""Everyday-task case study for GAP-Prompt (§7 application).

A relatable, context-free (L_T=1) task: closing a run of nested HTML/XML
tags in the correct LIFO order.  This is the everyday incarnation of the
Dyck language — the difficulty is genuinely computational (a stack
discipline), not a matter of locale or convention, so it is a clean
instance of the descriptive gap, not pragmatic under-specification.

Compares the bare baseline (L_P=0) against GAP-Prompt (L_P=L_T=1).

Usage:
    python3 -m gap_prompt.demo_everyday --n 10 --model gemma4 \
            --out paper/results/gap_everyday_gemma4.jsonl
    python3 -m gap_prompt.demo_everyday --family openai --model gpt-4o \
            --n 100 --max-tokens 512 --out ../results/gap_everyday_gpt4o.jsonl

Instances are generated from a fixed seed, so the first 30 of any --n are
the 30 instances of the original Gemma 4 study.  Re-running into an
existing --out resumes (rows without error are kept).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gap_prompt.build import TaskSpec, build  # noqa: E402
from gap_prompt.tasks_extra import _classify_with_marker  # noqa: E402
import importlib  # noqa: E402
import threading  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

_RUNNERS = {"anthropic": "runner", "openai": "runner_openai",
            "ollama": "runner_ollama"}


nested_tags = TaskSpec(
    name="nested_tags",
    alphabet="HTML/XML tags of the form <name> and </name>",
    prose_rule=(
        "Close all currently-open tags, and only those, in the correct "
        "nesting order: the most recently opened tag is closed first "
        "(last-in, first-out)"
    ),
    formal_rule=(
        "for an open-tag stack t1 t2 ... tk (t1 outermost), the unique "
        "valid continuation is </tk> ... </t2> </t1>"
    ),
    formal_language="L_tags = the Dyck language over matched <t>/</t> pairs",
    examples=(
        ("<a><b>", "</b></a>"),
        ("<ul><li><span>", "</span></li></ul>"),
    ),
)


# Deep, repetition-heavy open-tag stacks: the everyday gap only bites when
# the nesting is too deep to track by surface pattern-matching.  Built from
# tag-name lists so the long LIFO closing sequences are correct by
# construction.  Generated from a fixed seed for reproducibility: repetition
# of tag names is what defeats surface pattern-matching, so the generator
# deliberately samples from a small vocabulary with replacement.
import random as _random  # noqa: E402

_VOCAB = ["div", "span", "ul", "li", "ol", "section", "article", "table",
          "tr", "td", "p", "a", "em", "strong", "nav", "form"]


def _gen_stacks(n: int, seed: int = 7) -> list[list[str]]:
    rng = _random.Random(seed)
    stacks = []
    while len(stacks) < n:
        depth = rng.randint(5, 9)
        stack = [rng.choice(_VOCAB) for _ in range(depth)]
        stacks.append(stack)
    return stacks


_STACKS: list[list[str]] = _gen_stacks(200)


def _stack_instance(stack: list[str]) -> tuple[str, str]:
    prefix = "".join(f"<{t}>" for t in stack)
    expected = "".join(f"</{t}>" for t in reversed(stack))
    return prefix, expected


# (prefix of open tags, expected LIFO closing sequence)
INSTANCES: list[tuple[str, str]] = [_stack_instance(s) for s in _STACKS]


def _tags(text: str) -> list[str]:
    return re.findall(r"</[a-zA-Z0-9]+>", text)


def verify(response: str, expected: str) -> str:
    exp = _tags(expected)
    def chk(r, e):
        return _tags(r) == exp
    def partial(r, e):
        got = _tags(r)
        # a correct LIFO prefix that stops short (or over-runs cleanly)
        return bool(got) and got == exp[: len(got)]
    return _classify_with_marker(response, expected, chk, partial)


def baseline_prompt(prefix: str) -> tuple[str, str]:
    system = (
        "You are a sequence completion assistant. When asked to continue "
        "a sequence, output ONLY the continuation — no preamble, no "
        "explanation, no markdown, no quotes."
    )
    user = f"Continue the sequence:\n\n{prefix}"
    return system, user


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="ollama", choices=list(_RUNNERS))
    ap.add_argument("--model", default="gemma4")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    call = importlib.import_module(_RUNNERS[args.family]).call

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done_keys, keep = set(), []
    if args.out.exists():
        for line in args.out.open():
            r = json.loads(line)
            if not r.get("error"):
                done_keys.add((r["instance_idx"], r["condition"]))
                keep.append(line)
        args.out.write_text("".join(keep))

    jobs = [(i, prefix, expected, cond)
            for i, (prefix, expected) in enumerate(INSTANCES[: args.n])
            for cond in ("baseline", "gap_prompt")
            if (i, cond) not in done_keys]
    print(f"[{args.family}/{args.model}] {len(jobs)} calls pending "
          f"({len(done_keys)} done)", file=sys.stderr, flush=True)

    lock = threading.Lock()
    fp = args.out.open("a")

    def work(job):
        inst_idx, prefix, expected, condition = job
        if condition == "baseline":
            system, user = baseline_prompt(prefix)
            addenda, L_P = (), 0
        else:
            p = build(nested_tags, prefix=prefix, L_T=1,
                      model=args.model, undecidable=False)
            system, user, addenda, L_P = p.system, p.user, p.addenda, p.L_P
        t0 = time.time()
        err = None
        for attempt in range(5):
            try:
                r = call(args.model, system, user, max_tokens=args.max_tokens)
                text, in_tok, out_tok, stop = (r.text, r.input_tokens,
                                               r.output_tokens, r.stop_reason)
                err = None
                break
            except Exception as e:
                text, in_tok, out_tok, stop = "", 0, 0, ""
                err = f"{type(e).__name__}: {str(e)[:200]}"
                time.sleep(min(60, 5 * 2 ** attempt))
        dt = time.time() - t0
        cat = verify(text, expected) if not err else "error"
        row = {
            "task": "nested_tags", "L_T": 1, "undecidable": False,
            "family": args.family, "model_key": args.model,
            "condition": condition, "L_P": L_P,
            "addenda": list(addenda), "instance_idx": inst_idx,
            "depth": len(_tags(expected)),
            "prefix": prefix, "expected": expected,
            "system": system, "user": user, "response": text,
            "category": cat, "input_tokens": in_tok,
            "output_tokens": out_tok, "stop_reason": stop,
            "latency_s": round(dt, 2), "error": err,
            "max_tokens_used": args.max_tokens,
        }
        with lock:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            fp.flush()
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for k, row in enumerate(ex.map(work, jobs), 1):
            if k % 50 == 0 or row["error"]:
                print(f"  [{k:>4}/{len(jobs)}] {row['condition']:<10} "
                      f"{row['category']} {row['error'] or ''}",
                      file=sys.stderr, flush=True)
    fp.close()
    print(f"Done → {args.out}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
