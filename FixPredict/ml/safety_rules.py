"""Independent rule-based safety override layer.

Runs BEFORE and independently of the ML model. Any severe complaint or
emergency keyword triggers an immediate human review flag regardless of the
model's predicted probability.
"""
from __future__ import annotations

import re
from typing import Dict, List

EMERGENCY_KEYWORD_PATTERNS: List[tuple[str, str]] = [
    (r"\bgas\s+leak\b|\bsmell\s+of\s+gas\b|\blpg\s+leak\b", "Gas leak indicator"),
    (r"\bfire\b|\bflames?\b|\bburning\s+smell\b|\bsmoke\b", "Fire / smoke hazard"),
    (r"\bsparking\b|\bsparks?\b|\bshort\s+circuit\b|\belectric\s+shock\b|\belectrocution\b|\blive\s+wire\b|\bexposed\s+wire\b", "Electrical hazard"),
    (r"\blift\s+stuck\b|\belevator\s+stuck\b|\btrapped\b|\bstuck\s+inside\b", "Person trapped / lift emergency"),
    (r"\bflooding\b|\bflooded\b|\bburst\s+pipe\b|\bmajor\s+leak\b", "Active flooding / burst pipe"),
    (r"\bceiling\s+collapse\b|\bwall\s+collapse\b|\bcollapse\b|\bcrack\s+in\s+(?:wall|beam|pillar|ceiling)\b|\bstructural\s+crack\b", "Structural collapse / major crack"),
    (r"\bsewage\s+overflow\b|\bsewer\s+overflow\b|\braw\s+sewage\b", "Sewage overflow biohazard"),
]

COMPILED_PATTERNS = [
    (re.compile(pattern, re.IGNORECASE), label)
    for pattern, label in EMERGENCY_KEYWORD_PATTERNS
]


def evaluate_safety_rules(
    description: str | None,
    reported_severity: str | None = None,
    verified_severity: str | None = None,
) -> Dict[str, object]:
    """Evaluate deterministic safety overrides independently of ML risk scores.

    Parameters
    ----------
    description:
        Complaint text description.
    reported_severity:
        Severity originally selected by the resident.
    verified_severity:
        Severity verified by an admin, if set.

    Returns
    -------
    dict with keys:
        - is_emergency (bool)
        - safety_label (str)
        - matched_rules (list[str])
    """
    matched_rules: List[str] = []
    effective_severity = (verified_severity or reported_severity or "").strip().title()

    if effective_severity == "Severe":
        matched_rules.append("Severity is Severe")

    text = (description or "").strip()
    if text:
        for regex, label in COMPILED_PATTERNS:
            if regex.search(text):
                matched_rules.append(f"Keyword match: {label}")

    is_emergency = len(matched_rules) > 0
    return {
        "is_emergency": is_emergency,
        "safety_label": "EMERGENCY - immediate human review" if is_emergency else "Standard Review",
        "matched_rules": matched_rules,
    }
