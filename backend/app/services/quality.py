"""Quality score (0-100) used to pick between the outputs of Model A and Model B.

Built from signals the pipeline already computes. It is a heuristic for ranking two
candidates, not a measurement of true quality. Whether a candidate may replace the
original prompt is still decided by the acceptance engine.
"""

from __future__ import annotations

from app.services.rule_validator import ValidationResult
from app.services.token_counter import TokenStats

WEIGHTS = {"meaning": 0.30, "completeness": 0.25, "instructions": 0.25, "clarity": 0.10, "conciseness": 0.10}
COMPLETENESS_CHECKS = ("requirement_preservation", "technical_term_preservation", "number_preservation")
INSTRUCTION_CHECKS = ("intent_preservation", "constraint_preservation", "negative_instruction_preservation",
                      "output_format_preservation", "tone_and_style_preservation")
FULL_CONCISENESS_AT = 50.0  # a 50 % token reduction (or more) earns the full conciseness mark


def _pass_rate(validation: ValidationResult, names: tuple[str, ...]) -> float:
    checks = [c for c in validation.checks if c.name in names]
    return sum(c.passed for c in checks) / len(checks) if checks else 0.0


def _clarity(text: str) -> float:
    """1.0 for text without repeated word triples; lower the more the output repeats itself."""
    words = text.lower().split()
    triples = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return len(set(triples)) / len(triples) if triples else 1.0


def quality_score(text: str, validation: ValidationResult, tokens: TokenStats) -> float:
    if not text.strip():
        return 0.0
    parts = {
        "meaning": min(1.0, max(0.0, validation.semantic_score or 0.0)),
        "completeness": _pass_rate(validation, COMPLETENESS_CHECKS),
        "instructions": _pass_rate(validation, INSTRUCTION_CHECKS),
        "clarity": _clarity(text),
        "conciseness": min(1.0, max(0.0, tokens.reduction_percentage / FULL_CONCISENESS_AT)),
    }
    return round(100 * sum(WEIGHTS[k] * v for k, v in parts.items()), 1)
