"""The optimization pipeline (Plan 2: one compress model, one enhance model, role detection).

    prompt, mode, role
      -> input checks (empty, too long)
      -> role: the user's choice, or detected by the role classifier (role = Auto)
      -> Token-efficient / Balanced: rule-based pre-clean + compress model (level strong / light);
         prompts with line breaks are returned unchanged (the model would flatten them)
      -> Performance: enhance model rewrites the prompt and appends role guidelines
      -> per candidate: tiktoken stats, semantic score, rule validation, mode rules
      -> best accepted candidate, or the original prompt with the reasons

Mode rules (same as notebook 04): Token-efficient saves >= 15 % at similarity >= 0.85;
Balanced saves >= 1 token at similarity >= 0.90; Performance grows at most 3x at similarity
>= 0.70 (measured on the rewritten prompt without its Guidelines block).

The pipeline takes its models as arguments so tests can pass fakes.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

from app.core.config import Settings
from app.services import rules
from app.services.acceptance_engine import CandidateEvaluation, Decision, closest_rejected, decide
from app.services.quality import quality_score
from app.services.rule_validator import ValidationResult, validate
from app.services.token_counter import ESTIMATE_NOTE, TokenStats, compute_token_stats

logger = logging.getLogger(__name__)

MODES = ("token_efficient", "balanced", "performance")
ROLES = ("developer", "student", "writer", "researcher", "business", "general")
MODE_LABELS = {"token_efficient": "Token-efficient", "balanced": "Balanced", "performance": "Performance"}


class Compressor(Protocol):
    def generate(self, prompt: str, *args, **kwargs): ...
    def unsupported_characters(self, text: str) -> set[str]: ...


class Evaluator(Protocol):
    def similarities(self, original: str, candidates: list[str]) -> list[float]: ...


class Classifier(Protocol):
    def predict(self, text: str) -> tuple[str, float]: ...


class InvalidPromptError(ValueError):
    """The prompt cannot be optimized (empty, too long, unknown mode or role)."""


class ModelUnavailableError(RuntimeError):
    """The model this mode needs is not loaded."""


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
    mode: str = "balanced"
    role: str = "general"
    role_source: str = "user"           # "user" | "classifier" | "default"
    role_confidence: float | None = None
    rejection_reasons: list[str] = field(default_factory=list)
    best_candidate: CandidateEvaluation | None = None   # what was tried (shown when rejected)
    evaluations: list[CandidateEvaluation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)


def _body_of(text: str) -> str:
    import re
    return re.split(r"\n\s*Guidelines:", text)[0].strip()


class PromptOptimizer:
    def __init__(self, compressor: Compressor | None, evaluator: Evaluator, settings: Settings,
                 enhancer: Compressor | Callable[[], Compressor | None] | None = None,
                 classifier: Classifier | None = None):
        self.compressor = compressor
        self.evaluator = evaluator
        self.settings = settings
        self._enhancer = enhancer           # a model, or a function that loads it on first use
        self.classifier = classifier

    @property
    def enhancer(self) -> Compressor | None:
        e = self._enhancer
        return e() if callable(e) and not hasattr(e, "generate") else e

    # ------------------------------------------------------------------ helpers
    def _resolve_role(self, prompt: str, role: str, notes: list[str]) -> tuple[str, str, float | None]:
        if role != "auto":
            return role, "user", None
        if self.classifier is None:
            notes.append("Role classifier not loaded; using role 'general'.")
            return "general", "default", None
        try:
            r, conf = self.classifier.predict(prompt)
            return r, "classifier", conf
        except Exception:                       # role detection must never break optimization
            logger.exception("Role classifier failed")
            notes.append("Role detection failed; using role 'general'.")
            return "general", "default", None

    def _rejected(self, prompt: str, reason: str, notes: list[str], timings: dict,
                  evaluations: list[CandidateEvaluation] | None = None,
                  closest: CandidateEvaluation | None = None, **meta) -> OptimizationOutcome:
        evaluations = evaluations or []
        closest = closest or closest_rejected(evaluations)
        return OptimizationOutcome(
            original_prompt=prompt, optimized_prompt=prompt, accepted=False, reason=reason,
            source="original", tokens=compute_token_stats(prompt, prompt, self.settings.token_encoding),
            semantic_score=closest.semantic_score if closest else None,
            validation=closest.validation if closest else None,
            rejection_reasons=closest.decision.reasons if closest else [reason],
            best_candidate=closest, evaluations=evaluations, notes=notes, timings_ms=timings, **meta)

    def _decide(self, mode: str, validation: ValidationResult, tokens: TokenStats) -> Decision:
        s = self.settings
        if mode == "performance":
            reasons = list(validation.missing_information)
            growth = tokens.optimized_tokens / max(tokens.original_tokens, 1)
            if growth > s.max_growth_performance:
                reasons.append(f"output is {growth:.1f}x the original length; at most {s.max_growth_performance:g}x allowed")
            if not reasons:
                return Decision(True, f"Accepted: all checks passed; the prompt was expanded by "
                                      f"{-tokens.tokens_saved} tokens with role guidance.")
            return Decision(False, "Rejected: " + "; ".join(reasons[:3]) + ".", reasons)
        d = decide(validation, tokens, s.min_tokens_saved)
        if mode == "token_efficient" and d.accepted:
            reduction = tokens.reduction_percentage / 100
            if reduction < s.min_reduction_token_efficient:
                why = (f"saves {tokens.reduction_percentage:.1f}%; Token-efficient needs at least "
                       f"{s.min_reduction_token_efficient * 100:.0f}%")
                return Decision(False, f"Rejected: {why}.", [why])
        return d

    # ------------------------------------------------------------------ pipeline
    def optimize(self, prompt: str, mode: str = "balanced", role: str = "auto") -> OptimizationOutcome:
        s = self.settings
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        notes = [ESTIMATE_NOTE.format(encoding=s.token_encoding)]

        if not isinstance(prompt, str) or not prompt.strip():
            raise InvalidPromptError("Prompt is empty.")
        if len(prompt) > s.max_input_chars:
            raise InvalidPromptError(f"Prompt is longer than {s.max_input_chars} characters.")
        if mode not in MODES:
            raise InvalidPromptError(f"Unknown mode {mode!r}; use one of {', '.join(MODES)}.")
        if role != "auto" and role not in ROLES:
            raise InvalidPromptError(f"Unknown role {role!r}; use auto or one of {', '.join(ROLES)}.")

        t = time.perf_counter()
        role, role_source, role_conf = self._resolve_role(prompt, role, notes)
        timings["role"] = round((time.perf_counter() - t) * 1000, 1)
        meta = dict(mode=mode, role=role, role_source=role_source, role_confidence=role_conf)

        multiline = rules.has_line_structure(prompt)
        if mode == "performance":
            model = self.enhancer
            if model is None:
                raise ModelUnavailableError("The Performance (enhance) model is not loaded.")
            sem = s.sem_performance
            original = prompt.strip() if multiline else rules.normalize_text(prompt)
            model_input = original if multiline else (rules.pre_clean(original).text or original)
            candidates: list[tuple[str, str]] = []
            gen_args: tuple = (role,)
        else:
            model = self.compressor
            if model is None:
                raise ModelUnavailableError("The compression model is not loaded.")
            if multiline:
                return self._rejected(prompt, "Not optimized: the prompt uses line breaks (lists, code or "
                                      "templates), which the compression model would flatten. Try Performance mode.",
                                      notes, timings, **meta)
            sem = s.sem_token_efficient if mode == "token_efficient" else s.sem_balanced
            original = rules.normalize_text(prompt)
            cleaned = rules.pre_clean(original)
            candidates = [("rule_based_cleanup", cleaned.text)] if cleaned.text and cleaned.text != original else []
            model_input = cleaned.text or original
            gen_args = ("strong" if mode == "token_efficient" else "light", role)

        unsupported = model.unsupported_characters(model_input)
        if unsupported:
            notes.append("Model skipped: the prompt contains characters the FLAN-T5 tokenizer cannot "
                         f"represent: {' '.join(sorted(unsupported))}")
        else:
            t = time.perf_counter()
            try:
                gen = model.generate(model_input, *gen_args)
                notes.extend(gen.notes)
                candidates.extend(("model", c) for c in dict.fromkeys(gen.candidates) if c)
            except Exception as exc:
                logger.exception("Model failed")
                notes.append(f"Model failed: {type(exc).__name__}")
            timings["generation"] = round((time.perf_counter() - t) * 1000, 1)

        if not candidates:
            return self._rejected(prompt, "Rejected: the model produced no usable candidate.", notes, timings, **meta)

        t = time.perf_counter()
        scored = [_body_of(c) if mode == "performance" else c for _, c in candidates]
        scores = self.evaluator.similarities(original, scored)
        timings["semantic"] = round((time.perf_counter() - t) * 1000, 1)

        t = time.perf_counter()
        evaluations = []
        for (source, text), score in zip(candidates, scores):
            validation = validate(original, text, score, semantic_threshold=sem,
                                  min_coverage=s.requirement_min_coverage, strict_negation=s.strict_negation)
            tokens = compute_token_stats(prompt, text, s.token_encoding)
            evaluations.append(CandidateEvaluation(text, source, tokens, validation,
                                                   self._decide(mode, validation, tokens),
                                                   "model" if source == "model" else None,
                                                   quality_score(text, validation, tokens)))
        timings["validation"] = round((time.perf_counter() - t) * 1000, 1)
        timings["total"] = round((time.perf_counter() - t0) * 1000, 1)

        accepted = [e for e in evaluations if e.decision.accepted]
        if not accepted:
            closest = closest_rejected(evaluations)
            logger.info("optimize[%s]: rejected %d candidates (%s)", mode, len(evaluations), closest.decision.reason)
            return self._rejected(prompt, closest.decision.reason, notes, timings, evaluations, closest, **meta)
        # Performance: the model's top-ranked accepted rewrite. Compress modes: the most tokens saved.
        best = accepted[0] if mode == "performance" else max(
            accepted, key=lambda e: (e.tokens.tokens_saved, e.semantic_score or 0.0))
        logger.info("optimize[%s]: accepted %s candidate, %d tokens saved", mode, best.source, best.tokens.tokens_saved)
        return OptimizationOutcome(
            original_prompt=prompt, optimized_prompt=best.text, accepted=True, reason=best.decision.reason,
            source=best.source, tokens=best.tokens, semantic_score=best.semantic_score,
            validation=best.validation, best_candidate=best, evaluations=evaluations,
            notes=notes, timings_ms=timings, **meta)
