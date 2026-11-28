"""Rule validation engine.

Compares an original prompt with one candidate compression and returns a structured,
per-check result. It combines deterministic checks (rules.py) with the semantic
similarity score (semantic_evaluator.py). Passing every check means no known kind of
loss was detected. It is not a proof that the meaning is identical.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from app.services import rules


@dataclass
class CheckResult:
    name: str
    passed: bool
    description: str
    details: list[str] = field(default_factory=list)


@dataclass
class ValidationResult:
    checks: list[CheckResult]
    semantic_score: float | None

    def _passed(self, *names: str) -> bool:
        return all(c.passed for c in self.checks if c.name in names)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def intent_preserved(self) -> bool:
        return self._passed("intent_preservation")

    @property
    def constraints_preserved(self) -> bool:
        return self._passed("constraint_preservation", "negative_instruction_preservation",
                            "number_preservation")

    @property
    def requirements_preserved(self) -> bool:
        return self._passed("requirement_preservation", "technical_term_preservation",
                            "output_format_preservation", "tone_and_style_preservation")

    @property
    def missing_information(self) -> list[str]:
        out = []
        for c in self.checks:
            if c.name != "missing_information_detection" and not c.passed:
                out.extend(c.details)
        return list(dict.fromkeys(out))

    @property
    def failed_checks(self) -> list[str]:
        return [c.name for c in self.checks if not c.passed]

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "intent_preserved": self.intent_preserved,
            "constraints_preserved": self.constraints_preserved,
            "requirements_preserved": self.requirements_preserved,
            "missing_information": self.missing_information,
            "semantic_score": self.semantic_score,
            "checks": [asdict(c) for c in self.checks],
        }


# ---------------------------------------------------------------------------
# Individual checks: each takes (original, candidate, ...) and returns a CheckResult
# ---------------------------------------------------------------------------

def check_intent(original: str, candidate: str, semantic_score: float | None,
                 threshold: float, min_coverage: float) -> CheckResult:
    """Overall meaning (semantic score) plus coverage of the first sentence, the main task."""
    details = []
    if semantic_score is None:
        details.append("semantic similarity unavailable")
    elif semantic_score < threshold:
        details.append(f"semantic similarity {semantic_score:.3f} is below the threshold {threshold:.2f}")
    reqs = rules.extract_requirements(original)
    if reqs and rules.requirement_coverage(reqs[0], candidate) < min_coverage:
        details.append(f"main task not represented: \"{reqs[0].sentence}\"")
    return CheckResult("intent_preservation", not details,
                       "The main task and overall meaning are kept.", details)


def check_requirements(original: str, candidate: str, min_coverage: float) -> CheckResult:
    missing = rules.missing_requirements(original, candidate, min_coverage)
    return CheckResult("requirement_preservation", not missing,
                       "Every instruction sentence is still represented.",
                       [f"instruction dropped: \"{r.sentence}\"" for r in missing])


def check_constraints(original: str, candidate: str) -> CheckResult:
    details = [f"limit lost: {x}" for x in rules.missing_limits(original, candidate)]
    details += [f"condition lost: \"{c.source}\"" for c in rules.missing_conditions(original, candidate)]
    details += [f"restriction lost: \"{c.source}\"" for c in rules.missing_restrictions(original, candidate)]
    return CheckResult("constraint_preservation", not details,
                       "Limits, conditions and restrictions (at most, if, only) are kept.", details)


def check_technical_terms(original: str, candidate: str) -> CheckResult:
    missing = rules.missing_technical_terms(original, candidate)
    return CheckResult("technical_term_preservation", not missing,
                       "Languages, algorithms, identifiers and names are kept.",
                       [f"technical term missing: {t}" for t in missing])


def check_numbers(original: str, candidate: str) -> CheckResult:
    details = [f"number missing: {n}" for n in rules.missing_numbers(original, candidate)]
    details += [f"number added: {n}" for n in rules.added_numbers(original, candidate)]
    return CheckResult("number_preservation", not details,
                       "All numbers are kept and none are invented.", details)


def check_negations(original: str, candidate: str, strict: bool) -> CheckResult:
    missing = rules.missing_negations(original, candidate, strict)
    return CheckResult("negative_instruction_preservation", not missing,
                       "Every 'do not / without / never' instruction stays explicit.",
                       [f"negative instruction lost or weakened: \"{c.source}\"" for c in missing])


def check_formats(original: str, candidate: str) -> CheckResult:
    missing = rules.missing_formats(original, candidate)
    return CheckResult("output_format_preservation", not missing,
                       "Requested formats and structure (JSON, table, bullets, ...) are kept.",
                       [f"format missing: {f}" for f in missing])


def check_style(original: str, candidate: str) -> CheckResult:
    missing = rules.missing_style(original, candidate)
    return CheckResult("tone_and_style_preservation", not missing,
                       "Tone, style and audience words (simple, polite, detailed, ...) are kept.",
                       [f"tone/style missing: {s}" for s in missing])


def check_missing_information(previous: list[CheckResult], candidate: str) -> CheckResult:
    details = [d for c in previous if not c.passed for d in c.details]
    if not candidate.strip():
        details.insert(0, "candidate is empty")
    return CheckResult("missing_information_detection", not details,
                       "Summary: no information loss detected by any check.", details)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def validate(original: str, candidate: str, semantic_score: float | None, *,
             semantic_threshold: float = 0.80, min_coverage: float = 0.5,
             strict_negation: bool = True) -> ValidationResult:
    """Run every check on one candidate."""
    original, candidate = rules.normalize_text(original), rules.normalize_text(candidate or "")
    checks = [
        check_intent(original, candidate, semantic_score, semantic_threshold, min_coverage),
        check_requirements(original, candidate, min_coverage),
        check_constraints(original, candidate),
        check_technical_terms(original, candidate),
        check_numbers(original, candidate),
        check_negations(original, candidate, strict_negation),
        check_formats(original, candidate),
        check_style(original, candidate),
    ]
    checks.append(check_missing_information(checks, candidate))
    return ValidationResult(checks, semantic_score)
