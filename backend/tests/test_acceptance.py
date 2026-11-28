"""Acceptance engine and pipeline tests, using fake models from conftest.py."""

import pytest

from app.services.acceptance_engine import decide
from app.services.prompt_optimizer import InvalidPromptError, PromptOptimizer
from app.services.rule_validator import validate
from app.services.token_counter import compute_token_stats
from tests.conftest import FakeCompressor, FakeEvaluator

LONG = ("Explain binary search in Python. Give me a detailed step-by-step explanation with an example. "
        "Do not use recursion. Keep the explanation beginner-friendly.")
GOOD = "Explain iterative binary search in Python with a detailed step-by-step example. Do not use recursion. Keep it beginner-friendly."
BAD = "Explain binary search in Python step by step with an example, not recursion, beginner-friendly."


# ---------------------------------------------------------------- decide()

def test_decide_accepts_valid_shorter():
    d = decide(validate(LONG, GOOD, 0.95), compute_token_stats(LONG, GOOD))
    assert d.accepted and "Accepted" in d.reason and d.reasons == []


def test_decide_rejects_failed_validation():
    d = decide(validate(LONG, BAD, 0.95), compute_token_stats(LONG, BAD))
    assert not d.accepted and any("negative instruction" in r for r in d.reasons)


def test_decide_rejects_longer_output():
    longer = LONG + " Please."
    d = decide(validate(LONG, longer, 0.99), compute_token_stats(LONG, longer))
    assert not d.accepted and any("longer" in r for r in d.reasons)


def test_decide_rejects_zero_savings():
    d = decide(validate(LONG, LONG, 1.0), compute_token_stats(LONG, LONG))
    assert not d.accepted and "saves 0 tokens" in d.reason


def test_decide_rejects_low_semantic_score():
    d = decide(validate(LONG, GOOD, 0.4, semantic_threshold=0.8), compute_token_stats(LONG, GOOD))
    assert not d.accepted and "semantic similarity" in d.reason


# ---------------------------------------------------------------- pipeline

def make(outputs=None, score=0.95, settings=None):
    from app.core.config import Settings
    return PromptOptimizer(FakeCompressor(outputs), FakeEvaluator(score), settings or Settings())


def test_pipeline_accepts_good_model_candidate():
    opt = make({LONG: [BAD, GOOD]})
    out = opt.optimize(LONG)
    assert out.accepted and out.optimized_prompt == GOOD and out.source == "model"
    assert out.tokens.tokens_saved > 0 and out.validation.passed
    assert len(out.evaluations) == 2 and not out.evaluations[0].decision.accepted


def test_pipeline_rejects_and_returns_original():
    out = make({LONG: [BAD]}).optimize(LONG)
    assert not out.accepted and out.optimized_prompt == LONG and out.source == "original"
    assert out.tokens.tokens_saved == 0 and out.rejection_reasons
    assert out.best_candidate.text == BAD and "Rejected" in out.reason


def test_pipeline_picks_most_savings_among_accepted():
    shorter = "Explain iterative binary search in Python, detailed, step-by-step, with an example. Do not use recursion. Beginner-friendly."
    out = make({LONG: [GOOD, shorter]}).optimize(LONG)
    assert out.accepted
    best = max((e for e in out.evaluations if e.decision.accepted), key=lambda e: e.tokens.tokens_saved)
    assert out.optimized_prompt == best.text


def test_pipeline_uses_rule_cleanup_when_model_fails(settings):
    prompt = "Hello, can you write a haiku about rain?"
    cleaned = "Write a haiku about rain."
    fake = FakeCompressor({cleaned: ["Write haiku."]})   # model drops "rain"
    # 0.7775 and 0.9438 are the real MiniLM scores for these two texts (measured in Phase 6).
    # Rules alone do not catch the dropped topic word; the semantic threshold does.
    evaluator = FakeEvaluator(overrides={"Write haiku.": 0.7775, cleaned: 0.9438})
    out = PromptOptimizer(fake, evaluator, settings).optimize(prompt)
    assert fake.calls == [cleaned]                        # model gets the pre-cleaned text
    assert out.accepted and out.source == "rule_based_cleanup" and out.optimized_prompt == cleaned


def test_pipeline_skips_model_on_unsupported_characters(settings):
    prompt = 'Please return JSON like {"name": "x"} for the user.'
    fake = FakeCompressor()
    out = PromptOptimizer(fake, FakeEvaluator(), settings).optimize(prompt)
    assert fake.calls == [] and any("Model skipped" in n for n in out.notes)
    # the rule-based cleanup ("Please" removed) keeps the braces and can still be accepted
    assert out.accepted and out.source == "rule_based_cleanup" and "{" in out.optimized_prompt


def test_pipeline_does_not_touch_multiline_prompts(settings):
    prompt = "Do these steps:\n1. Load data\n2. Train"
    fake = FakeCompressor()
    out = PromptOptimizer(fake, FakeEvaluator(), settings).optimize(prompt)
    assert not out.accepted and out.optimized_prompt == prompt and fake.calls == []


def test_pipeline_rejects_when_semantic_score_low():
    out = make({LONG: [GOOD]}, score=0.3).optimize(LONG)
    assert not out.accepted and out.semantic_score == 0.3


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_pipeline_empty_raises(bad):
    with pytest.raises(InvalidPromptError):
        make().optimize(bad)


def test_pipeline_too_long_raises():
    from app.core.config import Settings
    with pytest.raises(InvalidPromptError):
        make(settings=Settings(max_input_chars=10)).optimize("x" * 11)
