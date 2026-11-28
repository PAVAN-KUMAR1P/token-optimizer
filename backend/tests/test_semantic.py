"""Semantic evaluator tests (real MiniLM model, marker: model).

These tests document what the similarity score can and cannot detect, and show that the
rule checks catch the cases the score misses.
"""

import pytest

from app.models.semantic_evaluator import SemanticEvaluator, SemanticModelError
from app.services import rules

pytestmark = pytest.mark.model

SQL = "Explain five differences between SQL and NoSQL in a table."


@pytest.fixture(scope="session")
def evaluator():
    return SemanticEvaluator(device="cpu").load()


def test_similar_meaning_scores_high(evaluator):
    a = "Explain binary search in Python step by step with an example. Do not use recursion."
    b = "Explain iterative binary search in Python step by step with an example, without recursion."
    assert evaluator.similarity(a, b) > 0.85


def test_unrelated_scores_low(evaluator):
    assert evaluator.similarity("Explain binary search in Python.", "Write a poem about the ocean.") < 0.3


def test_identical_scores_one(evaluator):
    assert evaluator.similarity(SQL, SQL) == pytest.approx(1.0, abs=1e-3)


def test_changed_technical_term_lowers_score_and_is_flagged(evaluator):
    changed = "Explain five differences between Python and Java in a table."
    assert evaluator.similarity(SQL, changed) < 0.7
    assert rules.missing_technical_terms(SQL, changed) == ["nosql", "sql"]


def test_missing_negation_is_not_detected_by_score_but_by_rules(evaluator):
    original, flipped = "Write Python code without using recursion.", "Write Python code using recursion."
    assert evaluator.similarity(original, flipped) > 0.85          # score is fooled
    assert rules.missing_negations(original, flipped) != []        # rule catches it


def test_missing_number_is_caught_by_rules(evaluator):
    dropped = "Explain the differences between SQL and NoSQL in a table."
    assert evaluator.similarity(SQL, dropped) > 0.85
    assert rules.missing_numbers(SQL, dropped) == ["5"]


def test_missing_format_is_caught_by_rules(evaluator):
    dropped = "Explain five differences between SQL and NoSQL."
    assert evaluator.similarity(SQL, dropped) > 0.85
    assert rules.missing_formats(SQL, dropped) == ["table"]


def test_batch_and_empty(evaluator):
    scores = evaluator.similarities(SQL, [SQL, "", "Explain SQL vs NoSQL in a table."])
    assert len(scores) == 3 and scores[1] == 0.0 and scores[0] > scores[2] > 0.5
    assert evaluator.similarities("", ["x"]) == [0.0]
    assert evaluator.similarities(SQL, []) == []


def test_unloaded_raises():
    with pytest.raises(SemanticModelError):
        SemanticEvaluator().similarity("a", "b")


def test_bad_model_name_raises():
    with pytest.raises(SemanticModelError):
        SemanticEvaluator("this/model-does-not-exist-tepo").load()
