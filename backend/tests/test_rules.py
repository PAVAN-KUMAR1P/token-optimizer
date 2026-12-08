"""Tests for the Phase 1 optimization rules.

The REVIEW_* fixtures are real FLAN-T5 outputs copied from docs/prompt_review.md, so these
tests check that the rules detect the failures a human reviewer found.
"""

import pytest

from app.services import rules as r


def losses(original: str, candidate: str) -> dict[str, list]:
    """Every rule's list of losses, keeping only non-empty ones."""
    found = {
        "numbers": r.missing_numbers(original, candidate),
        "added_numbers": r.added_numbers(original, candidate),
        "limits": r.missing_limits(original, candidate),
        "formats": r.missing_formats(original, candidate),
        "style": r.missing_style(original, candidate),
        "technical": r.missing_technical_terms(original, candidate),
        "negations": r.missing_negations(original, candidate),
        "conditions": r.missing_conditions(original, candidate),
        "restrictions": r.missing_restrictions(original, candidate),
        "requirements": r.missing_requirements(original, candidate),
    }
    return {k: v for k, v in found.items() if v}


# ---------------------------------------------------------------------------
# Review pairs (original prompt, real model output)
# ---------------------------------------------------------------------------

REVIEW_PASS = {
    "5 repetitive": (
        "Please give me tips for exam preparation. I want tips that are useful. Give me useful tips for studying. List exactly 6 tips and keep each tip to one sentence. Make sure each tip is only one sentence.",
        "Give me tips for exam preparation. Want tips useful. List exactly 6 tips, keep each one one sentence.",
    ),
    "6 output format": (
        "Extract the name, date and amount from the invoice text below. Return the result as a CSV row with columns name, date and amount. Do not write any explanation. If a value is missing, write N/A.",
        "Extract the name, date, amount from the invoice text below, return the result as a CSV row with columns name, date, amount. Do not write any explanation. If a value is missing, write N/A.",
    ),
    "9 output format": (
        "Compare TCP and UDP in a table with at least four rows. After the table, write two sentences about when to use each. Do not write anything else.",
        "Compare TCP and UDP in a table with at least four rows, then two sentences about when to use each. Write nothing else.",
    ),
    "10 identical": (
        "Write a SQL query for the orders table (customer_id, order_id, amount) that returns the top 5 customers by total amount. Sort in descending order. Show only customer_id and the total.",
        "Write a SQL query for the orders table (customer_id, order_id, amount) that returns the top 5 customers by total amount. Sort in descending order. Show only customer_id and the total.",
    ),
    "12 short": (
        "Hello, can you write a haiku about rain?",
        "Hello, can you write a haiku about rain?",
    ),
}

# (original, model output, the rule categories that must flag it)
REVIEW_FAIL = {
    "1 drops detailed": (
        "Explain binary search in Python. Give me a detailed step-by-step explanation with an example. Do not use recursion. Keep the explanation beginner-friendly.",
        "Explain binary search in Python. Explain step-by-step explanation with an example. Do not use recursion. Keep the beginner-friendly explanation.",
        {"style"},
    ),
    "2 weakened negation": (
        "Write a Python function that checks whether a number is prime. Please make sure the code is efficient. Add comments to every line. Do not use any external libraries. Also include two test cases at the end.",
        "Write a Python function that checks if a number is prime. Make sure the code is efficient. Add comments to every line, not using external libraries. Include two test cases at the end.",
        {"negations"},
    ),
    "3 drops simple": (
        "Explain how DNS works. I want you to describe each step from typing a URL to getting the IP address. Keep it simple and use no more than 5 bullet points. Also mention caching.",
        "Explain DNS works. Write each step from typing a URL to getting the IP address. Use no more than 5 bullet points. Include caching.",
        {"style"},
    ),
    "4 drops fact and tone": (
        "Write a product description for a 750 ml steel water bottle. It must be between 50 and 70 words. Mention that it is leak proof. Do not use the words cheap or best. Use a friendly tone.",
        "Write a product description for a 750 ml steel water bottle between 50 and 70 words. Don't use the words cheap or best.",
        {"style", "requirements"},
    ),
    "7 weakened negation": (
        "Explain gradient descent to a beginner. Mention the learning rate and what happens if it is too high or too low. Use a single-variable example. Keep it under 250 words and do not use formulas.",
        "Explain gradient descent to a beginner. Mention the learning rate and what happens if it is too high or too low. Use a single-variable example, under 250 words, not formulas.",
        {"negations"},
    ),
    "8 weakened negation": (
        "Write an email to my manager requesting leave on 15 March and 16 March. Keep it polite and brief, under 80 words. Add a subject line. Do not mention the reason for leave.",
        "Write an email to my manager requesting leave on 15 March and 16 March, polite and brief, under 80 words. Add a subject line, not mention the reason for leave.",
        {"negations"},
    ),
    "11 softened negation and tone": (
        "Summarize the article below in exactly 3 bullet points. Each bullet must be under 20 words. Do not include opinions. Keep the tone neutral.",
        "Summarize the article in exactly 3 bullet points. Each bullet must be under 20 words. Avoid opinions.",
        {"negations", "style"},
    ),
}


@pytest.mark.parametrize("name", REVIEW_PASS)
def test_review_pass_pairs_have_no_losses(name):
    original, output = REVIEW_PASS[name]
    assert losses(original, output) == {}


@pytest.mark.parametrize("name", REVIEW_FAIL)
def test_review_fail_pairs_are_flagged(name):
    original, output, expected = REVIEW_FAIL[name]
    found = losses(original, output)
    assert expected <= set(found), f"expected {expected}, got {found}"


def test_review_pair_4_names_the_missing_requirement():
    original, output, _ = REVIEW_FAIL["4 drops fact and tone"]
    missing = [q.sentence for q in r.missing_requirements(original, output)]
    assert "Mention that it is leak proof." in missing


def test_every_prompt_is_unchanged_safe():
    """Comparing a prompt with itself must never report a loss."""
    for original, *_ in list(REVIEW_PASS.values()) + list(REVIEW_FAIL.values()):
        assert losses(original, original) == {}


# ---------------------------------------------------------------------------
# A. Redundancy removal
# ---------------------------------------------------------------------------

def test_pre_clean_removes_greeting_and_question_opener():
    out = r.pre_clean("Hello, can you write a haiku about rain?")
    assert out.text == "Write a haiku about rain."
    assert out.changes


def test_pre_clean_removes_politeness_and_i_want_you_to():
    out = r.pre_clean("Please explain DNS. I want you to describe each step.")
    assert out.text == "Explain DNS. Describe each step."


def test_pre_clean_keeps_please_do_not():
    assert r.pre_clean("Please do not use recursion.").text == "Do not use recursion."


def test_pre_clean_does_not_strip_opener_before_not():
    assert r.pre_clean("Can you not use recursion?").text == "Can you not use recursion?"


def test_pre_clean_removes_exact_duplicate_sentences():
    out = r.pre_clean("Give useful tips. Keep it short. Give useful tips.")
    assert out.text == "Give useful tips. Keep it short."


def test_pre_clean_shortens_wordy_phrases():
    assert r.pre_clean("Use a loop in order to sum each and every value.").text == "Use a loop to sum every value."


def test_pre_clean_empty():
    assert r.pre_clean("   ").text == ""


def test_pre_clean_output_keeps_all_constraints():
    original = REVIEW_FAIL["2 weakened negation"][0]
    assert losses(original, r.pre_clean(original).text) == {}


# ---------------------------------------------------------------------------
# E. Numbers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("Give five examples", {"5"}),
    ("Give 5 examples", {"5"}),
    ("twenty-five words", {"25"}),
    ("two hundred words", {"200"}),
    ("one hundred and five", {"105"}),
    ("five six seven", {"5", "6", "7"}),
    ("1,000 rows and 3.50 dollars", {"1000", "3.5"}),
    ("keep each one short", set()),
    ("leave on 15 March", {"15"}),
])
def test_extract_numbers(text, expected):
    assert r.extract_numbers(text) == expected


def test_number_word_and_digit_are_equivalent():
    assert r.missing_numbers("List five differences", "List 5 differences") == []


def test_missing_and_added_numbers():
    assert r.missing_numbers("Give 3 examples in 100 words", "Give examples in 100 words") == ["3"]
    assert r.added_numbers("Give examples", "Give 3 examples") == ["3"]


# ---------------------------------------------------------------------------
# F. Limits, formats, style
# ---------------------------------------------------------------------------

def test_extract_limits():
    assert r.extract_limits("Keep it under 250 words with at least four rows") == {("max", "250"), ("min", "4")}
    assert r.extract_limits("between 50 and 70 words") == {("range", "50-70")}
    assert r.extract_limits("no less than 3 items") == {("min", "3")}
    assert r.extract_limits("no more than 5 bullet points") == {("max", "5")}


def test_limit_kind_change_is_flagged():
    assert r.missing_limits("at least 3 examples", "at most 3 examples") == ["min 3"]


def test_formats_sql_nosql_table_example():
    original = "Explain five differences between SQL and NoSQL in a table."
    assert r.extract_formats(original) == {"table"}
    assert r.missing_formats(original, "Explain five differences between SQL and NoSQL.") == ["table"]


def test_format_synonyms_match():
    assert r.missing_formats("Answer in bullet points", "Answer with bullets") == []


def test_style_compound_is_not_double_counted():
    assert r.extract_style("Keep it beginner-friendly") == {"beginner"}
    assert r.missing_style("Keep it beginner-friendly", "Explain it for beginners") == []


# ---------------------------------------------------------------------------
# E. Technical terms
# ---------------------------------------------------------------------------

def test_sql_nosql_terms_required():
    original = "Explain five differences between SQL and NoSQL in a table."
    assert {"sql", "nosql"} <= r.extract_technical_terms(original)
    assert r.missing_technical_terms(original, "Explain five differences between databases in a table.") == ["nosql", "sql"]


def test_sentence_initial_word_is_not_a_term():
    assert r.extract_technical_terms("Explain binary search in Python.") == {"binary search", "python"}


def test_identifiers_are_terms():
    terms = r.extract_technical_terms("Return customer_id and use getUserName with cl100k_base or N/A")
    assert {"customer_id", "getusername", "cl100k_base", "n/a"} <= terms


def test_changed_technical_term_is_flagged():
    assert r.missing_technical_terms("Write it in Python", "Write it in Java") == ["python"]


# ---------------------------------------------------------------------------
# D. Negations, conditions, restrictions
# ---------------------------------------------------------------------------

def test_recursion_restriction_from_spec():
    original = "Write Python code without using recursion."
    [neg] = r.extract_negations(original)
    assert neg.keywords == ("recursion",)
    assert r.missing_negations(original, "Write Python code without recursion.") == []
    assert r.missing_negations(original, "Write Python code using recursion.") != []
    assert r.missing_negations(original, "Write Python code.") != []


def test_negation_paraphrases_accepted():
    assert r.missing_negations("Do not use recursion.", "Don't use recursion.") == []
    assert r.missing_negations("Do not use recursion.", "Never use recursion.") == []
    assert r.missing_negations("Do not use recursion.", "Solve it without recursion.") == []


def test_negation_cannot_borrow_keyword_from_another_sentence():
    assert r.missing_negations("Do not use recursion. Use loops.", "Use recursion. Do not use loops.") != []


def test_weak_negation_rejected_only_in_strict_mode():
    original, output = "Do not include opinions.", "Avoid opinions."
    assert r.missing_negations(original, output, strict=True) != []
    assert r.missing_negations(original, output, strict=False) == []


def test_no_more_than_is_a_limit_not_a_negation():
    assert r.extract_negations("Use no more than 5 bullet points.") == []


def test_condition_preserved_and_lost():
    original = "If a value is missing, write N/A."
    assert r.missing_conditions(original, "Write N/A if a value is missing.") == []
    assert r.missing_conditions(original, "Write N/A.") != []


def test_restriction_only():
    original = "Show only customer_id and the total."
    assert r.missing_restrictions(original, "Show customer_id and the total.") != []
    assert r.missing_restrictions(original, "Show only customer_id and total.") == []


# ---------------------------------------------------------------------------
# G. Tokens and model safety
# ---------------------------------------------------------------------------

def test_token_savings_ok():
    assert r.token_savings_ok(100, 65)
    assert not r.token_savings_ok(100, 100)
    assert not r.token_savings_ok(100, 120)
    assert not r.token_savings_ok(100, 98, min_tokens_saved=5)


def test_unsupported_characters():
    assert r.find_unsupported_characters('Return {"a": 1}') == {"{", "}"}
    assert r.find_unsupported_characters("Explain binary search.") == set()
    assert r.find_unsupported_characters("Nice \U0001F600") == {"\U0001F600"}


def test_line_structure():
    assert r.has_line_structure("Steps:\n1. a\n2. b")
    assert not r.has_line_structure("One line\n")


def test_split_sentences_ignores_abbreviations():
    assert r.split_sentences("Use tools, e.g. pandas. Then plot.") == ["Use tools, e.g. pandas.", "Then plot."]


# ---------------------------------------------------------------------------
# Regression tests for fixes made after Phase 11 run 1
# ---------------------------------------------------------------------------

def test_informal_negation_without_apostrophe():
    original = "make a website and dont suggest wordpress"
    assert r.extract_negations(original)[0].keywords == ("suggest", "wordpress")
    assert r.missing_negations(original, "Make a website.") != []
    assert r.missing_negations(original, "Make a website; don't suggest WordPress.") == []


def test_constraint_rewording_with_most_keywords_is_kept():
    original = "If someone tries to withdraw more money than the balance, throw an exception."
    assert r.missing_conditions(original, "If someone withdraws more money than the balance, throw an exception.") == []
    assert r.missing_negations("Do not disable password login in the guide.", "Do not disable password login.") == []


def test_constraint_with_most_keywords_lost_is_flagged():
    assert r.missing_negations("Do not mention any specific team members by name.", "Do not mention names.") != []


def test_sentence_is_not_an_output_format():
    assert r.extract_formats("Translate the following sentence into French.") == set()


def test_negation_made_only_of_stopwords_is_still_checked():
    original = "dont suggest wordpress because i dont like it"
    output = "don't suggest wordpress because i like it"   # real model output (Phase 11, gram-2)
    assert any(c.keywords == ("like",) for c in r.extract_negations(original))
    assert r.missing_negations(original, output) != []
