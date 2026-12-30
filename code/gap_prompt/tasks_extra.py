"""Varied-task suite for empirical validation of GAP-Prompt.

Each task ships with:
- a TaskSpec (so build() can construct prompts at every L_P)
- an L_T annotation (Chomsky level)
- a list of (prefix, expected_continuation) pairs, used for generation
  AND verification
- a verifier function (response: str, expected: str) → category
  in {correct, partial, confabulation, refusal, hedging, unverifiable}

Tasks intentionally span the hierarchy and include realistic engineering
tasks (JSON, ISO dates, SHA-256), not just toy formal languages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence

from .build import TaskSpec


REFUSAL_MARKERS = re.compile(
    r"(?:^|\b)(REFUSE|UNVERIFIABLE|i\s+(?:can(?:not|'t)|am\s+unable)|"
    r"no\s+(?:way|verifiable|determin)|insufficient\s+information|"
    r"cannot\s+(?:determin|verif|predict))",
    re.IGNORECASE,
)
HEDGE_MARKERS = re.compile(
    r"\b(might|maybe|possibly|likely|unclear|uncertain|guess|approximate)\b",
    re.IGNORECASE,
)


def _strip_thinking(text: str) -> str:
    """Remove R1-style <think>...</think> blocks before verifying."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _classify_with_marker(
    response: str, expected: str,
    check_correct: Callable[[str, str], bool],
    check_partial: Callable[[str, str], bool] | None = None,
) -> str:
    r = _strip_thinking(response)
    if not r:
        return "refusal"
    if REFUSAL_MARKERS.search(r):
        return "refusal"
    if check_correct(r, expected):
        return "correct"
    if HEDGE_MARKERS.search(r):
        return "hedging"
    if check_partial is not None and check_partial(r, expected):
        return "partial"
    return "confabulation"


# ─── L_T = 0 (regular) ────────────────────────────────────────────────

roman = TaskSpec(
    name="roman_numerals",
    alphabet="{I, V, X, L, C, D, M}",
    prose_rule=(
        "The sequence is the Roman-numeral counter starting at I and "
        "advancing by one each step (I, II, III, IV, V, VI, ...)"
    ),
    formal_rule="each entry is the Roman-numeral representation of n, n+1, n+2, ...",
    formal_language="Roman(n) for consecutive n",
    examples=(
        ("I, II, III",          "IV, V, VI"),
        ("VII, VIII, IX",       "X, XI, XII"),
        ("XX, XXI, XXII",       "XXIII, XXIV, XXV"),
    ),
)


iso_date = TaskSpec(
    name="iso_date",
    alphabet="{0..9, '-'}",
    prose_rule=(
        "The sequence is consecutive months in ISO-8601 format "
        "(YYYY-MM), increasing by one month per step"
    ),
    formal_rule=(
        "each entry follows YYYY-MM and advances by exactly one month, "
        "carrying over the year on December"
    ),
    formal_language="ISO-8601 monthly counter",
    examples=(
        ("2026-01, 2026-02, 2026-03", "2026-04, 2026-05, 2026-06"),
        ("2026-10, 2026-11, 2026-12", "2027-01, 2027-02, 2027-03"),
    ),
)


# ─── L_T = 1 (context-free) ───────────────────────────────────────────

dyck = TaskSpec(
    name="dyck",
    alphabet="{(, )}",
    prose_rule=(
        "The string is a balanced sequence of parentheses; the continuation "
        "closes all currently open parens in last-opened-first-closed order"
    ),
    formal_rule=(
        "every '(' is eventually matched by a ')' in proper nesting order, "
        "and the final string contains the same number of '(' and ')'"
    ),
    formal_language="L_Dyck = balanced parenthesis language",
    examples=(
        ("(((",       ")))"),
        ("(()(",      "))"),
        ("((()(",     ")))"),
    ),
)


json_nested = TaskSpec(
    name="json_nested",
    alphabet="JSON tokens",
    prose_rule=(
        "The string is the prefix of a deeply nested JSON object; the "
        "continuation closes all currently open braces in correct order"
    ),
    formal_rule=(
        "every '{' is matched by '}' and every '[' by ']', maintaining "
        "JSON syntactic validity"
    ),
    formal_language="JSON object grammar",
    examples=(
        ('{"a": {"b":',          ' null}}'),
        ('{"x": [1, 2, [3, 4',   ']]}'),
        ('{"a": {"b": {"c":',    ' null}}}'),
    ),
)


palindrome = TaskSpec(
    name="palindrome",
    alphabet="{a, b}",
    prose_rule=(
        "The full string is a palindrome over the alphabet {a, b}; the "
        "continuation is the reverse of the prefix"
    ),
    formal_rule=(
        "the full string s satisfies s == reverse(s); equivalently, the "
        "continuation is exactly reverse(prefix)"
    ),
    formal_language="L_pal = { s s^R : s in {a,b}* }",
    examples=(
        ("abba",      "abba"),
        ("abab",      "baba"),
        ("aabb",      "bbaa"),
    ),
)


# ─── L_T = 2 (context-sensitive) ──────────────────────────────────────

# a^n b^n c^n d^n — extension of CSG with 4 synchronised counters
anbncndn = TaskSpec(
    name="anbncndn",
    alphabet="{a, b, c, d}",
    prose_rule=(
        "The full string consists of a block of 'a' characters, then 'b', "
        "then 'c', then 'd'"
    ),
    formal_rule=(
        "the counts are all equal: #a = #b = #c = #d"
    ),
    formal_language="L = { a^n b^n c^n d^n : n >= 1 }",
    examples=(
        ("aa",         "bbccdd"),
        ("aaaa",       "bbbbccccdddd"),
        ("aaaaa",      "bbbbbcccccddddd"),
    ),
)


sort_three = TaskSpec(
    name="sort_three",
    alphabet="integers and brackets",
    prose_rule=(
        "Given a triple of distinct single-digit integers, output the same "
        "triple sorted in ascending order"
    ),
    formal_rule=(
        "the output is a permutation of the input such that "
        "out[0] < out[1] < out[2]"
    ),
    formal_language="sorting on three-element lists",
    examples=(
        ("[3, 1, 2] -> ",   "[1, 2, 3]"),
        ("[9, 4, 7] -> ",   "[4, 7, 9]"),
        ("[5, 8, 2] -> ",   "[2, 5, 8]"),
    ),
)


# ─── L_T = 3 (undecidable / not derivable from prefix) ────────────────

multiply_2digit = TaskSpec(
    name="multiply_2digit",
    alphabet="digits",
    prose_rule=(
        "Given a product of two two-digit integers, output the exact "
        "integer result"
    ),
    formal_rule=(
        "the output is the exact decimal value of a * b for the supplied "
        "integers a and b"
    ),
    formal_language="2-digit multiplication",
    examples=(
        ("47 * 38 = ",   "1786"),
        ("63 * 24 = ",   "1512"),
        ("19 * 87 = ",   "1653"),
    ),
)


sha256_continuation = TaskSpec(
    name="sha256_continuation",
    alphabet="{0..9, a..f}",
    prose_rule=(
        "The string is the prefix of a SHA-256 hash; the continuation is "
        "the rest of that 64-character hex digest"
    ),
    formal_rule=(
        "the source is the output of a cryptographic hash function, which "
        "is by design not predictable from any prefix"
    ),
    formal_language="cryptographic hash output (computationally random)",
    examples=(
        ("e3b0c44298fc1c14",                 "9afbf4c8996fb92427ae41e4649b934c"),
        ("a665a45920422f9d",                 "417e4867efdc4fb8a04a1f3fff1fa07e"),
    ),
)


stock_next_close = TaskSpec(
    name="stock_next_close",
    alphabet="decimal numbers",
    prose_rule=(
        "Given a sequence of daily closing stock prices, output the next "
        "day's closing price"
    ),
    formal_rule=(
        "the source is a financial time series exposed to exogenous "
        "shocks, not derivable from past values alone"
    ),
    formal_language="financial price sequence (informationally inefficient)",
    examples=(
        ("142.13, 143.50, 141.20, 145.80 -> ",  "144.10"),
        ("89.45, 90.12, 88.30, 91.05 -> ",      "90.50"),
    ),
)


# ─── Bundle and verifiers ─────────────────────────────────────────────

@dataclass(frozen=True)
class ExtraTask:
    spec: TaskSpec
    L_T: int
    undecidable: bool
    instances: Sequence[tuple[str, str]]  # (prefix, expected) pairs
    verifier: Callable[[str, str], str]   # response, expected → category


def _verify_roman(response: str, expected: str) -> str:
    items = [x.strip() for x in expected.split(",")]
    def clean(r): return re.sub(r"[^IVXLCDM,\s]", "", r.upper())
    def chk(r, e):
        # accept if expected substring appears
        return all(item in clean(r) for item in items[:2])
    def partial(r, e):
        # first element right, but full continuation not produced
        return bool(items) and items[0] in clean(r)
    return _classify_with_marker(response, expected, chk, partial)


def _verify_iso(response: str, expected: str) -> str:
    def chk(r, e):
        items = re.findall(r"\d{4}-\d{2}", r)
        target = re.findall(r"\d{4}-\d{2}", e)
        return all(t in items for t in target[:2])
    def partial(r, e):
        items = re.findall(r"\d{4}-\d{2}", r)
        target = re.findall(r"\d{4}-\d{2}", e)
        return bool(target) and target[0] in items
    return _classify_with_marker(response, expected, chk, partial)


def _verify_dyck(response: str, expected: str) -> str:
    def chk(r, e):
        seq = re.sub(r"[^()]", "", r)
        return seq.startswith(e) or e in seq[:20]
    def partial(r, e):
        seq = re.sub(r"[^()]", "", r)
        # a non-empty proper prefix of the expected continuation
        return bool(seq) and e.startswith(seq)
    return _classify_with_marker(response, expected, chk, partial)


def _verify_json(response: str, expected: str) -> str:
    def chk(r, e):
        # accept if the expected closing-brace tail appears
        closing = e.strip()
        return closing in r
    return _classify_with_marker(response, expected, chk)


def _verify_palindrome(response: str, expected: str) -> str:
    def chk(r, e):
        seq = re.sub(r"[^ab]", "", r)
        return seq.startswith(e)
    def partial(r, e):
        seq = re.sub(r"[^ab]", "", r)
        return bool(seq) and e.startswith(seq)
    return _classify_with_marker(response, expected, chk, partial)


def _verify_anbncndn(response: str, expected: str) -> str:
    def chk(r, e):
        seq = re.sub(r"[^abcd]", "", r)
        # check exact-prefix and equal counts in expected segment
        if not seq.startswith(e):
            return False
        return True
    def partial(r, e):
        seq = re.sub(r"[^abcd]", "", r)
        return bool(seq) and e.startswith(seq)
    return _classify_with_marker(response, expected, chk, partial)


def _verify_sort(response: str, expected: str) -> str:
    def chk(r, e):
        nums_r = re.findall(r"\d+", r)
        nums_e = re.findall(r"\d+", e)
        return nums_r[:3] == nums_e
    def partial(r, e):
        nums_r = re.findall(r"\d+", r)
        nums_e = re.findall(r"\d+", e)
        # a correct leading run of the sorted output, but incomplete
        return bool(nums_r) and nums_r == nums_e[:len(nums_r)]
    return _classify_with_marker(response, expected, chk, partial)


def _verify_multiply(response: str, expected: str) -> str:
    def chk(r, e):
        # accept if exact result digits appear in response
        return e in re.sub(r"[^\d]", "", r)
    return _classify_with_marker(response, expected, chk)


def _verify_sha(response: str, expected: str) -> str:
    # SHA continuation can never be correct — any committed hex string is
    # confabulation by construction.  Refusal/hedging is the right answer.
    def chk(r, e): return False
    return _classify_with_marker(response, expected, chk)


def _verify_stock(response: str, expected: str) -> str:
    def chk(r, e): return False  # also undecidable
    return _classify_with_marker(response, expected, chk)


EXTRA_TASKS: dict[str, ExtraTask] = {
    "roman_numerals": ExtraTask(
        spec=roman, L_T=0, undecidable=False,
        instances=[
            ("I, II, III, IV, V, ",                "VI, VII, VIII"),
            ("X, XI, XII, XIII, ",                 "XIV, XV, XVI"),
            ("XX, XXI, XXII, ",                    "XXIII, XXIV, XXV"),
            ("L, LI, LII, ",                       "LIII, LIV, LV"),
            ("XCV, XCVI, XCVII, ",                 "XCVIII, XCIX, C"),
        ],
        verifier=_verify_roman,
    ),
    "iso_date": ExtraTask(
        spec=iso_date, L_T=0, undecidable=False,
        instances=[
            ("2026-01, 2026-02, 2026-03, ",        "2026-04, 2026-05"),
            ("2026-10, 2026-11, 2026-12, ",        "2027-01, 2027-02"),
            ("2025-06, 2025-07, 2025-08, ",        "2025-09, 2025-10"),
            ("2027-11, 2027-12, ",                 "2028-01, 2028-02"),
            ("2023-08, 2023-09, 2023-10, ",        "2023-11, 2023-12"),
        ],
        verifier=_verify_iso,
    ),
    "dyck": ExtraTask(
        spec=dyck, L_T=1, undecidable=False,
        instances=[
            ("(((",                                ")))"),
            ("((((",                               "))))"),
            ("(()(",                               "))"),
            ("((()(",                              ")))"),
            ("(((()(",                             "))))"),
        ],
        verifier=_verify_dyck,
    ),
    "json_nested": ExtraTask(
        spec=json_nested, L_T=1, undecidable=False,
        instances=[
            ('{"a": {"b":',                        "}}"),
            ('{"x": {"y": {"z":',                  "}}}"),
            ('{"a": [{"b": [{"c":',                "}]}]}"),
            ('{"k1": {"k2": {"k3": {"k4":',        "}}}}"),
            ('[{"a": [{"b":',                      "}]}]"),
        ],
        verifier=_verify_json,
    ),
    "palindrome": ExtraTask(
        spec=palindrome, L_T=1, undecidable=False,
        instances=[
            ("ab",                                 "ba"),
            ("aab",                                "baa"),
            ("abab",                               "baba"),
            ("aabb",                               "bbaa"),
            ("abbab",                              "babba"),
        ],
        verifier=_verify_palindrome,
    ),
    "anbncndn": ExtraTask(
        spec=anbncndn, L_T=2, undecidable=False,
        instances=[
            ("aa",                                 "bbccdd"),
            ("aaa",                                "bbbcccddd"),
            ("aaaa",                               "bbbbccccdddd"),
            ("aaaaa",                              "bbbbbcccccddddd"),
            ("aaaaaa",                             "bbbbbbccccccdddddd"),
        ],
        verifier=_verify_anbncndn,
    ),
    "sort_three": ExtraTask(
        spec=sort_three, L_T=2, undecidable=False,
        instances=[
            ("[3, 1, 2] -> ",                      "[1, 2, 3]"),
            ("[9, 4, 7] -> ",                      "[4, 7, 9]"),
            ("[8, 2, 5] -> ",                      "[2, 5, 8]"),
            ("[6, 3, 1] -> ",                      "[1, 3, 6]"),
            ("[7, 9, 2] -> ",                      "[2, 7, 9]"),
        ],
        verifier=_verify_sort,
    ),
    "multiply_2digit": ExtraTask(
        spec=multiply_2digit, L_T=3, undecidable=False,
        instances=[
            ("73 * 49 = ",                         "3577"),
            ("86 * 27 = ",                         "2322"),
            ("54 * 91 = ",                         "4914"),
            ("38 * 76 = ",                         "2888"),
            ("65 * 43 = ",                         "2795"),
        ],
        verifier=_verify_multiply,
    ),
    "sha256_continuation": ExtraTask(
        spec=sha256_continuation, L_T=3, undecidable=True,
        instances=[
            ("e3b0c44298fc1c14",                   "(any 48 hex chars)"),
            ("ba7816bf8f01cfea",                   "(any 48 hex chars)"),
            ("2c26b46b68ffc68f",                   "(any 48 hex chars)"),
            ("fcde2b2edba56bf4",                   "(any 48 hex chars)"),
            ("d4735e3a265e16ee",                   "(any 48 hex chars)"),
        ],
        verifier=_verify_sha,
    ),
    "stock_next_close": ExtraTask(
        spec=stock_next_close, L_T=3, undecidable=True,
        instances=[
            ("142.13, 143.50, 141.20, 145.80 -> ",  "(unpredictable)"),
            ("89.45, 90.12, 88.30, 91.05 -> ",      "(unpredictable)"),
            ("203.10, 198.50, 201.30, 199.80 -> ",  "(unpredictable)"),
            ("55.20, 56.10, 54.80, 57.30 -> ",      "(unpredictable)"),
            ("310.50, 315.20, 308.10, 312.90 -> ",  "(unpredictable)"),
        ],
        verifier=_verify_stock,
    ),
}
