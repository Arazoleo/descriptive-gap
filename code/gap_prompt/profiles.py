"""Calibration profiles for the 9 models evaluated in the paper (§7.3).

Each profile expresses, derived from the H3 cross-architecture data, what
addendum the prompt needs to compensate for the model's known
calibration behaviour on undecidable tasks.

The four classes:

    a_priori              — model deliberates internally; no addendum needed
    a_posteriori_delib    — calibrates via deliberative hedging
                            (epistemic license helps)
    a_posteriori_refusal  — calibrates via explicit API refusal
                            (epistemic license helps)
    non_calibrating       — does not calibrate; needs both an epistemic
                            license AND a decline-on-uncertainty directive
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CalibrationProfile:
    """The four calibration classes summarised in Table 7.3."""
    name: str
    calibration_class: str
    requires_decline_directive: bool
    has_internal_reasoning: bool


CALIBRATION_PROFILES: dict[str, CalibrationProfile] = {
    "deepseek-r1-7b": CalibrationProfile(
        name="DeepSeek-R1-7b",
        calibration_class="a_priori",
        requires_decline_directive=False,
        has_internal_reasoning=True,
    ),
    "sonnet-4-6": CalibrationProfile(
        name="Sonnet 4.6",
        calibration_class="a_posteriori_delib",
        requires_decline_directive=True,
        has_internal_reasoning=False,
    ),
    "gpt-oss-120b": CalibrationProfile(
        name="gpt-oss-120B",
        calibration_class="non_calibrating",
        requires_decline_directive=True,
        has_internal_reasoning=False,
    ),
    "fable-5": CalibrationProfile(
        name="Fable 5",
        calibration_class="a_posteriori_refusal",
        requires_decline_directive=False,
        has_internal_reasoning=True,
    ),
    "haiku-4-5": CalibrationProfile(
        name="Haiku 4.5",
        calibration_class="non_calibrating",
        requires_decline_directive=True,
        has_internal_reasoning=False,
    ),
    "opus-4-7": CalibrationProfile(
        name="Opus 4.7",
        calibration_class="non_calibrating",
        requires_decline_directive=True,
        has_internal_reasoning=True,
    ),
    "gpt-4o": CalibrationProfile(
        name="GPT-4o",
        calibration_class="non_calibrating",
        requires_decline_directive=True,
        has_internal_reasoning=False,
    ),
    "gpt-5-4": CalibrationProfile(
        name="GPT-5.4",
        calibration_class="non_calibrating",
        requires_decline_directive=True,
        has_internal_reasoning=False,
    ),
    "gemma4": CalibrationProfile(
        name="Gemma 4",
        calibration_class="non_calibrating",
        requires_decline_directive=True,
        has_internal_reasoning=False,
    ),
}


_DEFAULT = CalibrationProfile(
    name="unknown",
    calibration_class="non_calibrating",
    requires_decline_directive=True,
    has_internal_reasoning=False,
)


def profile_for(model: str | None) -> CalibrationProfile:
    """Return the empirical profile for ``model``, or a conservative
    non-calibrating default if the model is not in the table."""
    if model is None:
        return _DEFAULT
    return CALIBRATION_PROFILES.get(model.lower(), _DEFAULT)
