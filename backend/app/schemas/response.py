from __future__ import annotations

from pydantic import BaseModel, Field

from app.services.acceptance_engine import CandidateEvaluation
from app.services.prompt_optimizer import OptimizationOutcome
from app.services.rule_validator import ValidationResult


class CheckOut(BaseModel):
    name: str
    passed: bool
    description: str
    details: list[str]


class ValidationOut(BaseModel):
    passed: bool
    intent_preserved: bool
    constraints_preserved: bool
    requirements_preserved: bool
    missing_information: list[str]
    checks: list[CheckOut]

    @classmethod
    def from_result(cls, v: ValidationResult | None) -> "ValidationOut | None":
        if v is None:
            return None
        d = v.to_dict()
        d.pop("semantic_score")
        return cls(**d)


class CandidateOut(BaseModel):
    text: str
    source: str
    accepted: bool
    optimized_tokens: int
    tokens_saved: int
    reduction_percentage: float
    semantic_score: float | None
    reasons: list[str]

    @classmethod
    def from_eval(cls, e: CandidateEvaluation) -> "CandidateOut":
        return cls(text=e.text, source=e.source, accepted=e.decision.accepted,
                   optimized_tokens=e.tokens.optimized_tokens, tokens_saved=e.tokens.tokens_saved,
                   reduction_percentage=e.tokens.reduction_percentage, semantic_score=e.semantic_score,
                   reasons=e.decision.reasons)


class OptimizeResponse(BaseModel):
    original_prompt: str
    optimized_prompt: str = Field(description="Accepted optimization, or the original prompt if rejected.")
    original_tokens: int
    optimized_tokens: int
    tokens_saved: int
    reduction_percentage: float
    semantic_score: float | None = Field(description="Cosine similarity (MiniLM) of the accepted or closest "
                                                     "rejected candidate. A signal, not proof of equal meaning.")
    accepted: bool
    reason: str
    source: str = Field(description="model | rule_based_cleanup | original")
    token_encoding: str
    validation: ValidationOut | None
    rejection_reasons: list[str]
    best_candidate: CandidateOut | None = Field(description="The accepted candidate, or the closest rejected one.")
    candidates: list[CandidateOut]
    notes: list[str]
    timings_ms: dict[str, float]

    @classmethod
    def from_outcome(cls, o: OptimizationOutcome) -> "OptimizeResponse":
        return cls(
            original_prompt=o.original_prompt, optimized_prompt=o.optimized_prompt,
            original_tokens=o.tokens.original_tokens, optimized_tokens=o.tokens.optimized_tokens,
            tokens_saved=o.tokens.tokens_saved, reduction_percentage=o.tokens.reduction_percentage,
            semantic_score=o.semantic_score, accepted=o.accepted, reason=o.reason, source=o.source,
            token_encoding=o.tokens.encoding, validation=ValidationOut.from_result(o.validation),
            rejection_reasons=[] if o.accepted else o.rejection_reasons,
            best_candidate=CandidateOut.from_eval(o.best_candidate) if o.best_candidate else None,
            candidates=[CandidateOut.from_eval(e) for e in o.evaluations],
            notes=o.notes, timings_ms=o.timings_ms)


class HealthResponse(BaseModel):
    status: str = Field(description="ok | degraded")
    model_loaded: bool
    semantic_model_loaded: bool
    device: str
    semantic_device: str
    model_dir: str
    token_encoding: str
    semantic_threshold: float
    errors: list[str]
