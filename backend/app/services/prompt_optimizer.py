"""The optimization pipeline.

    prompt
      -> input checks (empty, too long, multi-line)
      -> rule-based pre-clean (rules.pre_clean)
      -> candidates from Model A and Model B, run in parallel (skipped if the text has
         characters T5 cannot represent); if one model fails, the other is used
      -> per candidate: tiktoken stats, semantic score, rule validation, decision
      -> quality score per candidate; the higher-scoring model wins
      -> best accepted candidate, or the original prompt with the reasons

The pipeline takes its compressor and evaluator as arguments so tests can pass fakes.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

from app.core.config import Settings
from app.services import rules
from app.services.acceptance_engine import CandidateEvaluation, closest_rejected, decide
from app.services.quality import quality_score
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
class ModelOutput:
    model: str                          # "A" | "B"
    text: str | None                    # this model's best candidate; None if it produced nothing
    quality: float | None
    accepted: bool
    error: str | None = None


def _rank(e: CandidateEvaluation) -> tuple:
    """Passing the checks beats not passing; then quality score, then tokens saved."""
    return (e.decision.accepted, e.quality or 0.0, e.tokens.tokens_saved)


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
    winner: str | None = None           # "A" | "B"; None if neither model produced output
    model_outputs: list[ModelOutput] = field(default_factory=list)


class PromptOptimizer:
    def __init__(self, compressor: Compressor | None, evaluator: Evaluator, settings: Settings,
                 compressor_b: Compressor | None = None):
        self.compressor = compressor
        self.compressor_b = compressor_b
        self.evaluator = evaluator
        self.settings = settings

    def _rejected(self, prompt: str, reason: str, notes: list[str], timings: dict,
                  evaluations: list[CandidateEvaluation] | None = None,
                  closest: CandidateEvaluation | None = None) -> OptimizationOutcome:
        evaluations = evaluations or []
        closest = closest or closest_rejected(evaluations)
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
        candidates: list[tuple[str, str | None, str]] = []   # (source, model, text)

        cleaned = rules.pre_clean(original)
        if cleaned.text and cleaned.text != original:
            candidates.append(("rule_based_cleanup", None, cleaned.text))
        model_input = cleaned.text or original      # both models receive this same text

        models = {k: m for k, m in (("A", self.compressor), ("B", self.compressor_b)) if m is not None}
        errors: dict[str, str] = {}
        runnable = {}
        for name, model in models.items():
            unsupported = model.unsupported_characters(model_input)
            if unsupported:
                errors[name] = "skipped: unsupported characters"
                note = ("Model skipped: the prompt contains characters the FLAN-T5 tokenizer cannot "
                        f"represent: {' '.join(sorted(unsupported))}")
                if note not in notes:
                    notes.append(note)
            else:
                runnable[name] = model

        if runnable:
            t = time.perf_counter()
            with ThreadPoolExecutor(max_workers=len(runnable)) as pool:
                futures = {name: pool.submit(m.generate, model_input) for name, m in runnable.items()}
            for name, future in futures.items():
                try:
                    gen = future.result()
                except Exception as exc:          # one model failing must not lose the other's output
                    logger.exception("Model %s failed", name)
                    errors[name] = f"failed: {type(exc).__name__}"
                    continue
                notes.extend(f"Model {name}: {n}" for n in gen.notes)
                texts = list(dict.fromkeys(t_ for t_ in gen.candidates if t_))
                candidates.extend(("model", name, text) for text in texts)
                if not texts:
                    errors[name] = "produced no output"
            timings["generation"] = round((time.perf_counter() - t) * 1000, 1)
        notes.extend(f"Model {name} {why}" for name, why in errors.items())

        if not candidates:
            outcome = self._rejected(prompt, "Rejected: no shorter candidate could be produced.", notes, timings)
            outcome.model_outputs = [ModelOutput(n, None, None, False, errors.get(n)) for n in models]
            return outcome

        t = time.perf_counter()
        scores = self.evaluator.similarities(original, [c for _, _, c in candidates])
        timings["semantic"] = round((time.perf_counter() - t) * 1000, 1)

        t = time.perf_counter()
        evaluations = []
        for (source, model, text), score in zip(candidates, scores):
            validation = validate(original, text, score, semantic_threshold=s.semantic_threshold,
                                  min_coverage=s.requirement_min_coverage, strict_negation=s.strict_negation)
            tokens = compute_token_stats(prompt, text, s.token_encoding)
            evaluations.append(CandidateEvaluation(text, source, tokens, validation,
                                                   decide(validation, tokens, s.min_tokens_saved),
                                                   model, quality_score(text, validation, tokens)))
        timings["validation"] = round((time.perf_counter() - t) * 1000, 1)
        timings["total"] = round((time.perf_counter() - t0) * 1000, 1)

        # Best candidate of each model, then the winner between them (a full tie goes to Model A).
        per_model: dict[str, CandidateEvaluation] = {}
        for e in evaluations:
            if e.model and (e.model not in per_model or _rank(e) > _rank(per_model[e.model])):
                per_model[e.model] = e
        winner = max(sorted(per_model), key=lambda n: _rank(per_model[n]), default=None)
        model_outputs = [ModelOutput(n, per_model[n].text, per_model[n].quality, per_model[n].decision.accepted)
                         if n in per_model else ModelOutput(n, None, None, False, errors.get(n)) for n in models]

        # The rule-based cleanup still competes, as before.
        contenders = [per_model[n] for n in sorted(per_model)] + [e for e in evaluations if e.model is None]
        accepted = [e for e in contenders if e.decision.accepted]
        if not accepted:
            closest = per_model[winner] if winner else closest_rejected(evaluations)
            logger.info("optimize: rejected %d candidates (%s)", len(evaluations), closest.decision.reason)
            outcome = self._rejected(prompt, closest.decision.reason, notes, timings, evaluations, closest)
        else:
            best = max(accepted, key=_rank)
            logger.info("optimize: accepted %s candidate (model %s), %d tokens saved",
                        best.source, best.model, best.tokens.tokens_saved)
            outcome = OptimizationOutcome(
                original_prompt=prompt, optimized_prompt=best.text, accepted=True, reason=best.decision.reason,
                source=best.source, tokens=best.tokens, semantic_score=best.semantic_score,
                validation=best.validation, best_candidate=best, evaluations=evaluations,
                notes=notes, timings_ms=timings)
        outcome.winner, outcome.model_outputs = winner, model_outputs
        return outcome
