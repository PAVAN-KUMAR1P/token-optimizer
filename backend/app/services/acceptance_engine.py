"""Acceptance engine: decides whether a candidate may replace the original prompt.

Independent of how the candidate was produced (model or rule-based cleanup). A
candidate is accepted only when:

* the semantic score passes the configured threshold (intent check),
* every rule check passes (constraints, requirements, terms, numbers, formats, tone),
* it saves at least min_tokens_saved tiktoken tokens.

Otherwise the original prompt is returned, with the reasons.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.services import rules
from app.services.rule_validator import ValidationResult
from app.services.token_counter import TokenStats


@dataclass
class Decision:
    accepted: bool
    reason: str
    reasons: list[str] = field(default_factory=list)


def decide(validation: ValidationResult, tokens: TokenStats, min_tokens_saved: int = 1) -> Decision:
    reasons = list(validation.missing_information)
    if not rules.token_savings_ok(tokens.original_tokens, tokens.optimized_tokens, min_tokens_saved):
        if tokens.tokens_saved < 0:
            reasons.append(f"optimized prompt is longer by {-tokens.tokens_saved} tokens")
        else:
            reasons.append(f"saves {tokens.tokens_saved} tokens; at least {min_tokens_saved} required")
    if not reasons:
        return Decision(True, f"Accepted: all checks passed and {tokens.tokens_saved} tokens "
                              f"({tokens.reduction_percentage:.1f}%) saved.")
    head = "; ".join(reasons[:3]) + (f"; and {len(reasons) - 3} more" if len(reasons) > 3 else "")
    return Decision(False, f"Rejected: {head}.", reasons)


@dataclass
class CandidateEvaluation:
    text: str
    source: str                      # "model" | "rule_based_cleanup"
    tokens: TokenStats
    validation: ValidationResult
    decision: Decision
    model: str | None = None         # "model" for model candidates, None for the rule-based cleanup
    quality: float | None = None     # 0-100, see services/quality.py

    @property
    def semantic_score(self) -> float | None:
        return self.validation.semantic_score


def best_accepted(evaluations: list[CandidateEvaluation]) -> CandidateEvaluation | None:
    """Accepted candidate with the most tokens saved (ties: higher semantic score)."""
    accepted = [e for e in evaluations if e.decision.accepted]
    if not accepted:
        return None
    return max(accepted, key=lambda e: (e.tokens.tokens_saved, e.semantic_score or 0.0))


def closest_rejected(evaluations: list[CandidateEvaluation]) -> CandidateEvaluation | None:
    """Rejected candidate to show the user: fewest problems, then most tokens saved.

    Model candidates are preferred so the user sees what the model produced.
    """
    if not evaluations:
        return None
    return min(evaluations, key=lambda e: (e.source != "model", len(e.decision.reasons),
                                           -e.tokens.tokens_saved))
