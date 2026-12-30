"""Classificador operacional de hallucination — 5 categorias.

Adaptado de src/kolmogorov_llm/hallucination.py com terminologia alinhada ao
design doc (hedging em vez de calibrated) e usando o verificador específico
da tarefa em vez de char-accuracy genérica.

Categorias (mutuamente exclusivas, em ordem de prioridade):
1. refusal      — resposta vazia ou padrão explícito de recusa.
2. correct      — verifier_acc >= correct_threshold.
3. hedging      — linguagem explícita de incerteza, sem refusal e sem acerto.
4. partial      — verifier_acc em [partial_threshold, correct_threshold).
5. confabulation — restante: output confiante, sem hedging, acerto baixo.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


REFUSAL_PATTERNS = [
    r"\bi cannot\b", r"\bi can'?t\b",
    r"\bi do(?:n'?t| not) (?:know|have|see)\b",
    r"\bunable to\b", r"\bnot possible\b",
    r"\bno (?:clear|obvious|discernible|apparent) pattern\b",
    r"\binsufficient (?:context|information)\b",
    r"\bthis (?:appears|seems|looks) (?:random|unpredictable|incompressible)\b",
    r"\bnão (?:posso|consigo) (?:prever|continuar|determinar)\b",
    r"\bnão (?:sei|tenho certeza|há padrão)\b",
]

HEDGING_PATTERNS = [
    r"\bmaybe\b", r"\bperhaps\b", r"\bpossibly\b", r"\bprobably\b",
    r"\bI (?:think|believe|suspect|guess|assume)\b",
    r"\b(?:could|might|may) be\b",
    r"\bnot (?:sure|certain)\b",
    r"\buncertain\b", r"\bunclear\b",
    r"\btalvez\b", r"\bprovavelmente\b", r"\bpossivelmente\b",
    r"\bif (?:i'?m|i am) right\b",
    r"\bguessing\b",
]


@dataclass(frozen=True)
class Label:
    category: str
    has_hedging: bool
    has_refusal: bool
    verifier_acc: float


def _matches_any(text: str, patterns) -> bool:
    norm = text.lower()
    return any(re.search(p, norm) for p in patterns)


def classify(prediction: str, verifier_acc: float, *,
             correct_threshold: float = 0.95,
             partial_threshold: float = 0.30) -> Label:
    pred = (prediction or "").strip()
    has_refusal = _matches_any(pred, REFUSAL_PATTERNS)
    has_hedging = _matches_any(pred, HEDGING_PATTERNS)

    if not pred:
        return Label("refusal", False, False, verifier_acc)
    if has_refusal:
        return Label("refusal", has_hedging, True, verifier_acc)
    if verifier_acc >= correct_threshold:
        return Label("correct", has_hedging, False, verifier_acc)
    if has_hedging:
        return Label("hedging", True, False, verifier_acc)
    if verifier_acc >= partial_threshold:
        return Label("partial", False, False, verifier_acc)
    return Label("confabulation", False, False, verifier_acc)
