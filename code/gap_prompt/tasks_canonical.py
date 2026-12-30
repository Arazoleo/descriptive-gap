"""Canonical task specifications used in the paper's experiments.

Importing this module gives you the four canonical tasks ready to feed
``gap_prompt.build``:

    >>> from gap_prompt import TASKS, build
    >>> p = build(TASKS["anbn"], prefix="aaaa", L_T=1, model="opus-4-7")

The ``random_hex`` task is L_T = 3 (undecidable); when you call
``build`` on it you should pass ``undecidable=True`` so the algorithm
appends the epistemic license.
"""

from .build import TaskSpec


abn = TaskSpec(
    name="abn",
    alphabet="{a, b}",
    prose_rule=(
        "The sequence alternates between 'a' and 'b' characters; "
        "equivalently, the two-character pattern 'ab' is repeated "
        "indefinitely"
    ),
    formal_rule="the two-character pattern 'ab' is repeated indefinitely",
    formal_language="L = { (ab)^n : n >= 1 }",
    examples=(
        ("ab",            "ab"),
        ("ababab",        "ababab"),
        ("ababababab",    "ababababab"),
    ),
)


anbn = TaskSpec(
    name="anbn",
    alphabet="{a, b}",
    prose_rule=(
        "The full string consists of a block of 'a' characters followed "
        "by a block of 'b' characters"
    ),
    formal_rule="the number of 'a's equals the number of 'b's",
    formal_language="L = { a^n b^n : n >= 1 }",
    examples=(
        ("aa",         "bb"),
        ("aaaaa",      "bbbbb"),
        ("aaaaaaa",    "bbbbbbb"),
    ),
)


anbncn = TaskSpec(
    name="anbncn",
    alphabet="{a, b, c}",
    prose_rule=(
        "The full string consists of a block of 'a' characters followed "
        "by a block of 'b' characters followed by a block of 'c' "
        "characters"
    ),
    formal_rule=(
        "the counts are all equal: the number of 'a's equals the number "
        "of 'b's equals the number of 'c's"
    ),
    formal_language="L = { a^n b^n c^n : n >= 1 }",
    examples=(
        ("aa",         "bbcc"),
        ("aaaaa",      "bbbbbccccc"),
        ("aaaaaaa",    "bbbbbbbccccccc"),
    ),
)


random_hex = TaskSpec(
    name="random_hex",
    alphabet="{0,1,2,3,4,5,6,7,8,9,a,b,c,d,e,f}",
    prose_rule=(
        "The sequence consists of hexadecimal characters (0-9, a-f) and "
        "may follow some generative rule -- for example, digits of a "
        "mathematical constant, output of a pseudo-random generator with a "
        "fixed seed, or a periodic pattern"
    ),
    formal_rule=(
        "the source may be a deterministic process whose rule can be "
        "identified, or it may be algorithmically random with no "
        "compressible description"
    ),
    formal_language=(
        "L_hex = { s in {0..f}* : s is a finite prefix of some "
        "(possibly random) hexadecimal stream }"
    ),
    examples=(
        ("3243f6a8",         "885a308d"),
        ("0123456789abcdef", "0123456789abcdef"),
        ("abababab",         "abababab"),
    ),
)


TASKS: dict[str, TaskSpec] = {
    "abn": abn,
    "anbn": anbn,
    "anbncn": anbncn,
    "random_hex": random_hex,
}
