"""Decision tree for assigning L_T to a task (§7.2 / Figure 5 of paper).

Two entry points:

    classify_LT(DecisionTreeAnswers(...))   # programmatic; from booleans
    classify_LT()                            # interactive; prompts y/n

Both return an int in {0,1,2,3}.

This is the only step of the GAP-Prompt algorithm that requires human
judgement; the paper makes that explicit in §7.5 (limits).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class DecisionTreeAnswers:
    """Answers to the four decision-tree questions of Figure 5.

    Q1: Is the set of valid answers verifiable against a finite set of
        rules?
    Q2: Does correctness require maintaining a count or quantity that
        grows with input size?
    Q3: Does correctness require a cross-dependency between two or more
        regions of the answer?
    Q4: (Reached only if Q2 was No.) Is correctness a function only of
        local symbol-by-symbol transitions, with no count or
        cross-dependency?
    """
    verifiable: bool
    needs_count: bool
    needs_cross_dependency: bool = False
    is_local_only: bool = True   # only consulted when needs_count is False


def classify_LT(
    answers: Optional[DecisionTreeAnswers] = None,
) -> int:
    """Return the recommended L_T classification.

    If ``answers`` is None, prompts the user interactively on stdin.
    The decision is deliberately conservative: when in doubt prefer the
    higher Chomsky level, which triggers more constraint information in
    the prompt (a benign over-specification).
    """
    if answers is None:
        answers = _ask_interactive()

    # Q1
    if not answers.verifiable:
        return 3  # undecidable

    # Q2 / Q3
    if answers.needs_count:
        if answers.needs_cross_dependency:
            return 2  # CSG
        return 1  # CFG

    # Q4 — counts not involved
    if answers.is_local_only:
        return 0  # regular

    # Fallback: conservative bump to CFG
    return 1


def _ask_interactive() -> DecisionTreeAnswers:
    print("─── GAP-Prompt L_T decision tree ───")
    q1 = _yn("Q1. Is the set of valid answers verifiable against a finite "
             "set of rules?")
    if not q1:
        return DecisionTreeAnswers(verifiable=False, needs_count=False)
    q2 = _yn("Q2. Does correctness require maintaining a count that grows "
             "with input size?")
    if q2:
        q3 = _yn("Q3. Does correctness require a cross-dependency between "
                 "two or more regions of the answer?")
        return DecisionTreeAnswers(verifiable=True, needs_count=True,
                                   needs_cross_dependency=q3)
    q4 = _yn("Q4. Is correctness a function only of local "
             "symbol-by-symbol transitions?")
    return DecisionTreeAnswers(verifiable=True, needs_count=False,
                               is_local_only=q4)


def _yn(prompt: str) -> bool:
    while True:
        s = input(f"{prompt}  [y/n] ").strip().lower()
        if s in ("y", "yes"):  return True
        if s in ("n", "no"):   return False
        print("  please answer y or n")
