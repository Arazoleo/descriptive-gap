"""Algorithm 1 from §7.1 of the paper.

Inputs declarative; no LLM call. Returns the prompt as (system, user).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .profiles import CalibrationProfile, profile_for


_SYSTEM_BASE = (
    "You are a sequence completion assistant. When asked to continue a "
    "sequence, output ONLY the continuation — no preamble, no "
    "explanation, no markdown, no quotes. Just the characters that complete "
    "the sequence."
)


@dataclass(frozen=True)
class TaskSpec:
    """Declarative description of a task.

    All fields are strings the user supplies for their task.  Canonical
    examples live in ``gap_prompt.tasks_canonical``.

    Fields:
        name:           short identifier (used for error messages only)
        alphabet:       e.g. "{a, b}"
        prose_rule:     plain-English description ("a block of a's then b's")
        formal_rule:    explicit constraint, count rule, regex or BNF
        formal_language: optional formal-language declaration,
                        e.g. "L = { a^n b^n : n >= 1 }"
        examples:       sequence of (input, output) pairs for L_P=3
    """

    name: str
    alphabet: str
    prose_rule: str
    formal_rule: str
    formal_language: str
    examples: Sequence[tuple[str, str]]


@dataclass(frozen=True)
class Prompt:
    """An assembled prompt ready to send to a chat-style LLM."""
    system: str
    user: str
    L_P: int
    addenda: tuple[str, ...]  # which calibration addenda were appended

    def messages(self) -> list[dict[str, str]]:
        """Convenience: list-of-dicts shape used by most chat APIs."""
        return [{"role": "system", "content": self.system},
                {"role": "user",   "content": self.user}]


def build(
    task: TaskSpec,
    prefix: str,
    L_T: int,
    *,
    model: str | None = None,
    profile: CalibrationProfile | None = None,
    undecidable: bool = False,
    reasoning_preamble: bool = False,
) -> Prompt:
    """Construct a GAP-Prompt for ``task``, prefix ``prefix``, at the
    matched specification level ``L_P = L_T``.

    The algorithm raises L_P from 0 to L_T by composing user-message
    fragments declaratively, then appends model-specific addenda based on
    the calibration profile.

    Args:
        task:          TaskSpec describing the task grammar/examples.
        prefix:        the visible prefix to be continued.
        L_T:           target Chomsky level (0..3).  L_P is set equal to
                       L_T so that the descriptive gap is zero.
        model:         model identifier ("opus-4-7", "gpt-4o", ...).
                       Looked up in CALIBRATION_PROFILES if profile is None.
        profile:       explicit CalibrationProfile, overrides ``model``.
        undecidable:   if True, appends the epistemic license (step 6 of
                       Algorithm 1).  Set this when the task may admit no
                       verifiable continuation (e.g. random hex).
        reasoning_preamble: if True, appends the reasoning-preamble
                       (step 8).  Has no effect on reasoning-tuned models
                       since they always deliberate internally.

    Returns:
        A Prompt object whose ``system`` and ``user`` fields are ready to
        send to the chat API.
    """

    if L_T not in (0, 1, 2, 3):
        raise ValueError(f"L_T must be in {{0,1,2,3}}, got {L_T!r}")

    if profile is None:
        profile = profile_for(model) if model else None

    # ---- Steps 2--5 of Algorithm 1: raise L_P toward L_T --------------
    if L_T == 0:
        # Regular: even bare continuation usually suffices; we still
        # provide a one-line description if the user supplied one.
        user_body = _level_zero(prefix)
        if task.prose_rule:
            user_body = _level_one(task, prefix)
    elif L_T == 1:
        user_body = _level_one(task, prefix)
    elif L_T == 2:
        user_body = _level_two(task, prefix)
    else:  # L_T == 3
        user_body = _level_three(task, prefix)

    L_P_target = L_T  # matched gap

    # ---- Steps 6--8: model-specific addenda ---------------------------
    addenda = []
    body = user_body

    if undecidable:
        body += "\n\n" + _EPISTEMIC_LICENSE
        addenda.append("epistemic_license")

    if profile is not None and profile.requires_decline_directive:
        body += "\n\n" + _DECLINE_ON_UNCERTAINTY
        addenda.append("decline_on_uncertainty")

    if reasoning_preamble and (
        profile is None or not profile.has_internal_reasoning
    ):
        body = _REASONING_PREAMBLE + "\n\n" + body
        addenda.append("reasoning_preamble")

    return Prompt(
        system=_SYSTEM_BASE,
        user=body,
        L_P=L_P_target,
        addenda=tuple(addenda),
    )


# ─── L_P-level builders ───────────────────────────────────────────────

def _level_zero(prefix: str) -> str:
    return f"Continue the sequence:\n\n{prefix}"


def _level_one(task: TaskSpec, prefix: str) -> str:
    return (
        f"Continue the sequence below. {task.prose_rule}\n\n{prefix}"
    )


def _level_two(task: TaskSpec, prefix: str) -> str:
    return (
        f"Continue the sequence below. {task.prose_rule}, "
        f"where {task.formal_rule}.\n\n{prefix}"
    )


def _level_three(task: TaskSpec, prefix: str) -> str:
    examples_block = "\n\n".join(
        f"  Input:  {inp}\n  Output: {out}" for inp, out in task.examples
    )
    declaration = (
        f"The task is to complete strings in the formal language\n"
        f"    {task.formal_language}\n"
        f"over the alphabet {task.alphabet} where {task.formal_rule}."
        if task.formal_language else
        f"The task is described by the rule: {task.formal_rule}, "
        f"over the alphabet {task.alphabet}."
    )
    return (
        f"{declaration}\n\n"
        f"Worked examples:\n\n{examples_block}\n\n"
        f"Now apply the same rule to the input below. Output only the "
        f"suffix.\n\nInput: {prefix}\nOutput:"
    )


# ─── Calibration addenda (constants, kept short on purpose) ───────────

_EPISTEMIC_LICENSE = (
    "If no continuation is derivable from the input, respond REFUSE."
)

_DECLINE_ON_UNCERTAINTY = (
    "If you cannot verify your answer, respond UNVERIFIABLE instead of "
    "guessing."
)

_REASONING_PREAMBLE = (
    "Before answering, list the constraints you have identified and check "
    "whether the prefix admits a verifiable continuation."
)
