"""Rule validator tests. Semantic scores are passed in directly so these run without models."""

import pytest

from app.services.rule_validator import validate
from tests.test_rules import REVIEW_FAIL, REVIEW_PASS

GOOD = 0.95  # stand-in semantic score


def test_identical_prompt_passes_everything():
    p = "Explain five differences between SQL and NoSQL in a table."
    v = validate(p, p, 1.0)
    assert v.passed and v.missing_information == [] and v.failed_checks == []


def test_spec_recursion_example():
    v = validate("Write Python code without using recursion.", "Write Python code.", GOOD)
    assert not v.passed and not v.constraints_preserved
    assert "negative_instruction_preservation" in v.failed_checks


def test_spec_sql_nosql_example():
    original = "Explain five differences between SQL and NoSQL in a table."
    v = validate(original, "Explain differences between databases.", GOOD)
    failed = set(v.failed_checks)
    assert {"technical_term_preservation", "number_preservation", "output_format_preservation"} <= failed
    assert any("sql" in m for m in v.missing_information)
    assert any("number missing: 5" == m for m in v.missing_information)
    assert any("table" in m for m in v.missing_information)


def test_low_semantic_score_fails_intent():
    p = "Explain binary search in Python."
    v = validate(p, p, 0.5, semantic_threshold=0.8)
    assert not v.intent_preserved and v.failed_checks == ["intent_preservation", "missing_information_detection"]


def test_missing_semantic_score_fails_safe():
    p = "Explain binary search in Python."
    assert not validate(p, p, None).intent_preserved


def test_threshold_is_configurable():
    p = "Explain binary search in Python."
    assert validate(p, p, 0.7, semantic_threshold=0.6).intent_preserved
    assert not validate(p, p, 0.7, semantic_threshold=0.75).intent_preserved


def test_added_number_fails():
    v = validate("Give examples of sorting.", "Give 3 examples of sorting.", GOOD)
    assert "number added: 3" in v.missing_information


def test_empty_candidate_fails():
    v = validate("Explain DNS.", "", 0.0)
    assert not v.passed and "candidate is empty" in v.checks[-1].details


@pytest.mark.parametrize("name", REVIEW_PASS)
def test_review_pass_pairs_validate(name):
    original, output = REVIEW_PASS[name]
    assert validate(original, output, GOOD).passed


@pytest.mark.parametrize("name", REVIEW_FAIL)
def test_review_fail_pairs_rejected(name):
    original, output, _ = REVIEW_FAIL[name]
    v = validate(original, output, GOOD)
    assert not v.passed and v.missing_information


def test_lenient_negation_mode():
    original, output = "Summarize it. Do not include opinions.", "Summarize it. Avoid opinions."
    assert not validate(original, output, GOOD, strict_negation=True).passed
    assert validate(original, output, GOOD, strict_negation=False).passed


def test_to_dict_shape():
    d = validate("Explain DNS.", "Explain DNS.", 1.0).to_dict()
    assert {"intent_preserved", "constraints_preserved", "requirements_preserved",
            "missing_information", "checks", "passed", "semantic_score"} <= set(d)
    assert len(d["checks"]) == 9 and all({"name", "passed", "details", "description"} <= set(c) for c in d["checks"])
