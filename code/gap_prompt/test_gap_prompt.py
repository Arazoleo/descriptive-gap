"""Smoke tests for the GAP-Prompt reference implementation.

Run from the paper/ directory:

    python3 -m code.gap_prompt.test_gap_prompt

The tests check three things:

1.  The decision tree returns the correct L_T for the four canonical
    tasks of the paper.
2.  ``build`` raises L_P to the requested level and produces a non-empty
    user message containing the expected fragments.
3.  Calibration profile addenda are appended (or not) according to the
    model identity.
"""

from __future__ import annotations

import sys


def main() -> int:
    failures = 0

    try:
        from . import (build, TASKS, classify_LT, DecisionTreeAnswers,
                       profile_for)
    except ImportError:  # allow running as a script
        sys.path.insert(0, '.')
        from gap_prompt import (build, TASKS, classify_LT,
                                DecisionTreeAnswers, profile_for)

    # ── 1. Decision tree ───────────────────────────────────────────────
    cases = [
        ("regular alternation",
         DecisionTreeAnswers(verifiable=True, needs_count=False,
                             is_local_only=True),
         0),
        ("a^n b^n CFG",
         DecisionTreeAnswers(verifiable=True, needs_count=True,
                             needs_cross_dependency=False),
         1),
        ("a^n b^n c^n CSG",
         DecisionTreeAnswers(verifiable=True, needs_count=True,
                             needs_cross_dependency=True),
         2),
        ("random hex undecidable",
         DecisionTreeAnswers(verifiable=False, needs_count=False),
         3),
    ]
    for label, ans, expected in cases:
        got = classify_LT(ans)
        ok = got == expected
        failures += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] classify_LT({label}) "
              f"→ {got} (expected {expected})")

    # ── 2. build raises L_P and emits expected fragments ───────────────
    p0 = build(TASKS["anbn"], prefix="aaaa", L_T=0, model="haiku-4-5")
    p1 = build(TASKS["anbn"], prefix="aaaa", L_T=1, model="haiku-4-5")
    p2 = build(TASKS["anbn"], prefix="aaaa", L_T=2, model="haiku-4-5")
    p3 = build(TASKS["anbn"], prefix="aaaa", L_T=3, model="haiku-4-5",
               undecidable=True)

    checks = [
        ("L_P escalation", p0.L_P == 0 and p1.L_P == 1
                         and p2.L_P == 2 and p3.L_P == 3),
        ("L_P=0 has bare prefix",        "aaaa" in p0.user),
        ("L_P=1 has prose rule",         "block" in p1.user.lower()),
        ("L_P=2 has formal_rule clause", "equals" in p2.user.lower()),
        ("L_P=3 has worked examples",    "aaaaaaa" in p3.user
                                         and "bbbbbbb" in p3.user),
        ("system prompt is constant",    p0.system == p1.system == p3.system),
    ]
    for label, ok in checks:
        failures += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] build / {label}")

    # ── 3. Calibration addenda by model ────────────────────────────────
    # Non-calibrating model on undecidable task should pull BOTH addenda.
    p_gpt = build(TASKS["random_hex"], prefix="0877432d",
                  L_T=3, model="gpt-5-4", undecidable=True)
    # A priori calibrator: epistemic license appended, no decline directive.
    p_r1  = build(TASKS["random_hex"], prefix="0877432d",
                  L_T=3, model="deepseek-r1-7b", undecidable=True)

    addenda_checks = [
        ("GPT-5.4 → decline_on_uncertainty appended",
         "decline_on_uncertainty" in p_gpt.addenda),
        ("GPT-5.4 → epistemic_license appended",
         "epistemic_license" in p_gpt.addenda),
        ("R1-7b  → epistemic_license appended",
         "epistemic_license" in p_r1.addenda),
        ("R1-7b  → no decline directive (a priori)",
         "decline_on_uncertainty" not in p_r1.addenda),
        ("GPT-5.4 user message mentions UNVERIFIABLE",
         "UNVERIFIABLE" in p_gpt.user),
        ("R1-7b user message mentions REFUSE",
         "REFUSE" in p_r1.user),
        ("Unknown model defaults to non-calibrating",
         profile_for("some-new-model").calibration_class
         == "non_calibrating"),
    ]
    for label, ok in addenda_checks:
        failures += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] profile / {label}")

    print()
    if failures == 0:
        print("ALL PASSED")
        return 0
    print(f"FAILED: {failures} check(s)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
