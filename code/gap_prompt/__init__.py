"""GAP-Prompt: a constructive method for hallucination-resistant prompts.

Reference implementation of the algorithm described in §7 of
"The Descriptive Gap Hypothesis: a computability-theoretic account of
hallucination in large language models" (Arazo, Chaves; UNIFESP/ICT, 2026).

Public API:

    >>> from gap_prompt import build, TASKS, classify_LT
    >>> p = build(TASKS["anbn"], L_T=1, model="opus-4-7")
    >>> p.system, p.user
"""

from .build import Prompt, TaskSpec, build
from .profiles import CALIBRATION_PROFILES, profile_for
from .tasks_canonical import TASKS
from .classify import classify_LT, DecisionTreeAnswers

__all__ = [
    "Prompt", "TaskSpec", "build",
    "CALIBRATION_PROFILES", "profile_for",
    "TASKS",
    "classify_LT", "DecisionTreeAnswers",
]
