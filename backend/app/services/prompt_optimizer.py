"""The optimization pipeline.

    prompt
      -> input checks (empty, too long, multi-line)
      -> rule-based pre-clean (rules.pre_clean)
      -> FLAN-T5 candidates (skipped if the text has characters T5 cannot represent)
      -> per candidate: tiktoken stats, semantic score, rule validation, decision
      -> best accepted candidate, or the original prompt with the reasons

The pipeline takes its compressor and evaluator as arguments so tests can pass fakes.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Protocol

from app.core.config import Settings
from app.services import rules
from app.services.acceptance_engine import CandidateEvaluation, best_accepted, closest_rejected, decide
from app.services.rule_validator import ValidationResult, validate
from app.services.token_counter import ESTIMATE_NOTE, TokenStats, compute_token_stats

logger = logging.getLogger(__name__)


class Compressor(Protocol):
    def generate(self, prompt: str): ...
    def unsupported_characters(self, text: str) -> set[str]: ...


class Evaluator(Protocol):
    def similarities(self, original: str, candidates: list[str]) -> list[float]: ...


class InvalidPromptError(ValueError):
    """The prompt cannot be optimized (empty or too long)."""


@dataclass
class OptimizationOutcome:
    original_prompt: str
    optimized_prompt: str               # the accepted candidate, or the original
    accepted: bool
    reason: str
    source: str                         # "model" | "rule_based_cleanup" | "original"
    tokens: TokenStats                  # original vs optimized_prompt
    semantic_score: float | None        # of the accepted candidate, or of the closest rejected one
    validation: ValidationResult | None
    rejection_reasons: list[str] = field(default_factory=list)
    best_candidate: CandidateEvaluation | None = None   # what was tried (shown when rejected)
    evaluations: list[CandidateEvaluation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)


class PromptOptimizer:
    def __init__(self, compressor: Compressor, evaluator: Evaluator, settings: Settings):
        self.compressor = compressor
        self.evaluator = evaluator
        self.settings = settings

    def _rejected(self, prompt: str, reason: str, notes: list[str], timings: dict,
                  evaluations: list[CandidateEvaluation] | None = None) -> OptimizationOutcome:
        evaluations = evaluations or []
        closest = closest_rejected(evaluations)
        return OptimizationOutcome(
            original_prompt=prompt, optimized_prompt=prompt, accepted=False, reason=reason,
            source="original", tokens=compute_token_stats(prompt, prompt, self.settings.token_encoding),
            semantic_score=closest.semantic_score if closest else None,
            validation=closest.validation if closest else None,
            rejection_reasons=closest.decision.reasons if closest else [reason],
            best_candidate=closest, evaluations=evaluations, notes=notes, timings_ms=timings)

    def optimize(self, prompt: str) -> OptimizationOutcome:
        s = self.settings
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        notes = [ESTIMATE_NOTE.format(encoding=s.token_encoding)]

        if not isinstance(prompt, str) or not prompt.strip():
            raise InvalidPromptError("Prompt is empty.")
        if len(prompt) > s.max_input_chars:
            raise InvalidPromptError(f"Prompt is longer than {s.max_input_chars} characters.")

        if rules.has_line_structure(prompt):
            return self._rejected(prompt, "Not optimized: the prompt uses line breaks (lists, code or "
                                  "templates), which the compression model would flatten.", notes, timings)

        original = rules.normalize_text(prompt)
        candidates: list[tuple[str, str]] = []   # (source, text)

        cleaned = rules.pre_clean(original)
        if cleaned.text and cleaned.text != original:
            candidates.append(("rule_based_cleanup", cleaned.text))
        model_input = cleaned.text or original

        unsupported = self.compressor.unsupported_characters(model_input)
        if unsupported:
            notes.append("Model skipped: the prompt contains characters the FLAN-T5 tokenizer cannot "
                         f"represent: {' '.join(sorted(unsupported))}")
        else:
            t = time.perf_counter()
            gen = self.compressor.generate(model_input)
            timings["generation"] = round((time.perf_counter() - t) * 1000, 1)
            notes.extend(gen.notes)
            for text in gen.candidates:
                if text and text not in (c for _, c in candidates):
                    candidates.append(("model", text))

        if not candidates:
            return self._rejected(prompt, "Rejected: no shorter candidate could be produced.", notes, timings)

        t = time.perf_counter()
        scores = self.evaluator.similarities(original, [c for _, c in candidates])
        timings["semantic"] = round((time.perf_counter() - t) * 1000, 1)

        t = time.perf_counter()
        evaluations = []
        for (source, text), score in zip(candidates, scores):
            validation = validate(original, text, score, semantic_threshold=s.semantic_threshold,
                                  min_coverage=s.requirement_min_coverage, strict_negation=s.strict_negation)
            tokens = compute_token_stats(prompt, text, s.token_encoding)
            evaluations.append(CandidateEvaluation(text, source, tokens, validation,
                                                   decide(validation, tokens, s.min_tokens_saved)))
        timings["validation"] = round((time.perf_counter() - t) * 1000, 1)
        timings["total"] = round((time.perf_counter() - t0) * 1000, 1)

        best = best_accepted(evaluations)
        if best is None:
            closest = closest_rejected(evaluations)
            outcome = self._rejected(prompt, closest.decision.reason, notes, timings, evaluations)
            logger.info("optimize: rejected %d candidates (%s)", len(evaluations), closest.decision.reason)
            return outcome

        logger.info("optimize: accepted %s candidate, %d tokens saved", best.source, best.tokens.tokens_saved)
        return OptimizationOutcome(
            original_prompt=prompt, optimized_prompt=best.text, accepted=True, reason=best.decision.reason,
            source=best.source, tokens=best.tokens, semantic_score=best.semantic_score,
            validation=best.validation, best_candidate=best, evaluations=evaluations,
            notes=notes, timings_ms=timings)
