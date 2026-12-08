"""Acceptance engine and pipeline tests, using fake models from conftest.py."""

import pytest

from app.services.acceptance_engine import decide
from app.services.prompt_optimizer import InvalidPromptError, PromptOptimizer
from app.services.rule_validator import validate
from app.services.token_counter import compute_token_stats
from tests.conftest import FakeClassifier, FakeCompressor, FakeEvaluator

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


# ---------------------------------------------------------------- modes and roles

def test_role_auto_uses_classifier_and_reaches_model(settings):
    fake = FakeCompressor({LONG: [GOOD]})
    out = PromptOptimizer(fake, FakeEvaluator(), settings, classifier=FakeClassifier("developer", 0.7)).optimize(LONG)
    assert out.role == "developer" and out.role_source == "classifier" and out.role_confidence == 0.7
    assert fake.args == [("light", "developer")]


def test_role_from_user_and_token_efficient_level(settings):
    fake = FakeCompressor({LONG: [GOOD]})
    out = PromptOptimizer(fake, FakeEvaluator(), settings, classifier=FakeClassifier()).optimize(
        LONG, "token_efficient", "student")
    assert out.role == "student" and out.role_source == "user" and fake.args == [("strong", "student")]


def test_role_auto_without_classifier_defaults_to_general(settings):
    out = PromptOptimizer(FakeCompressor({LONG: [GOOD]}), FakeEvaluator(), settings).optimize(LONG)
    assert out.role == "general" and out.role_source == "default"


def test_token_efficient_needs_15_percent(settings):
    small = LONG.replace("Keep the explanation beginner-friendly.", "Keep it beginner-friendly.")
    out = PromptOptimizer(FakeCompressor({LONG: [small]}), FakeEvaluator(), settings).optimize(LONG, "token_efficient", "general")
    assert not out.accepted and any("Token-efficient needs" in r for r in out.rejection_reasons)
    out = PromptOptimizer(FakeCompressor({LONG: [small]}), FakeEvaluator(), settings).optimize(LONG, "balanced", "general")
    assert out.accepted


def test_balanced_semantic_threshold_is_090(settings):
    out = PromptOptimizer(FakeCompressor({LONG: [GOOD]}), FakeEvaluator(0.88), settings).optimize(LONG, "balanced", "general")
    assert not out.accepted
    out = PromptOptimizer(FakeCompressor({LONG: [GOOD]}), FakeEvaluator(0.88), settings).optimize(LONG, "token_efficient", "general")
    assert out.mode == "token_efficient" and out.semantic_score == 0.88


ENHANCED = LONG + "\nGuidelines:\n- Show the iterative version step by step."


def test_performance_accepts_longer_rewrite(settings):
    enh = FakeCompressor({rules_clean(LONG): [ENHANCED]})
    out = PromptOptimizer(None, FakeEvaluator(), settings, enhancer=enh).optimize(LONG, "performance", "student")
    assert out.accepted and out.optimized_prompt == ENHANCED and out.tokens.tokens_saved < 0
    assert enh.args == [("student",)]


def test_performance_rejects_too_much_growth(settings):
    huge = LONG + "\nGuidelines:\n" + "- Add more detail about every step. " * 40
    enh = FakeCompressor({rules_clean(LONG): [huge]})
    out = PromptOptimizer(None, FakeEvaluator(), settings, enhancer=enh).optimize(LONG, "performance", "student")
    assert not out.accepted and any("at most 3x" in r for r in out.rejection_reasons)


def test_performance_keeps_multiline_prompts(settings):
    prompt = "Do these steps:\n1. Load data\n2. Train"
    enh = FakeCompressor()
    PromptOptimizer(None, FakeEvaluator(), settings, enhancer=enh).optimize(prompt, "performance", "developer")
    assert enh.calls == [prompt]


def test_missing_model_for_mode_raises(settings):
    from app.services.prompt_optimizer import ModelUnavailableError
    with pytest.raises(ModelUnavailableError):
        PromptOptimizer(FakeCompressor(), FakeEvaluator(), settings).optimize(LONG, "performance")
    with pytest.raises(ModelUnavailableError):
        PromptOptimizer(None, FakeEvaluator(), settings).optimize(LONG, "balanced")


@pytest.mark.parametrize("mode,role", [("fast", "auto"), ("balanced", "chef")])
def test_unknown_mode_or_role_raises(mode, role):
    with pytest.raises(InvalidPromptError):
        make().optimize(LONG, mode, role)


def rules_clean(text):
    from app.services import rules
    t = rules.normalize_text(text)
    return rules.pre_clean(t).text or t
