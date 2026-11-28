import pytest

from app.core.config import Settings
from app.services.token_counter import ESTIMATE_NOTE, compute_token_stats, count_tokens, get_encoding

BINARY_SEARCH = ("Explain binary search in Python. Give me a detailed step-by-step explanation with an "
                 "example. Do not use recursion. Keep the explanation beginner-friendly.")


def test_known_counts():
    # values measured with tiktoken 0.14.0
    assert count_tokens("hello world") == 2
    assert count_tokens(BINARY_SEARCH, "cl100k_base") == 30
    assert count_tokens(BINARY_SEARCH, "o200k_base") == 29


@pytest.mark.parametrize("text", ["", None])
def test_empty_input_is_zero(text):
    assert count_tokens(text) == 0


def test_whitespace_counts_as_tokens():
    assert count_tokens("   ") > 0


def test_special_token_text_does_not_raise():
    assert count_tokens("<|endoftext|>") > 1


def test_unknown_encoding_raises():
    with pytest.raises(ValueError):
        count_tokens("hi", "not_an_encoding")


def test_encoding_is_cached():
    assert get_encoding("cl100k_base") is get_encoding("cl100k_base")


def test_stats_positive_savings():
    s = compute_token_stats(BINARY_SEARCH, "Explain iterative binary search in Python.")
    assert s.original_tokens == 30
    assert s.tokens_saved == s.original_tokens - s.optimized_tokens > 0
    assert s.reduction_percentage == round(s.tokens_saved / 30 * 100, 2)
    assert s.is_shorter


def test_stats_longer_output_is_negative():
    s = compute_token_stats("Explain DNS.", "Explain DNS in a very long and detailed way.")
    assert s.tokens_saved < 0 and s.reduction_percentage < 0 and not s.is_shorter


def test_stats_identical_is_zero():
    s = compute_token_stats(BINARY_SEARCH, BINARY_SEARCH)
    assert (s.tokens_saved, s.reduction_percentage) == (0, 0.0)


def test_stats_zero_original_tokens():
    s = compute_token_stats("", "")
    assert (s.original_tokens, s.reduction_percentage) == (0, 0.0)


def test_stats_reports_encoding():
    assert compute_token_stats("a", "a", "o200k_base").encoding == "o200k_base"
    assert "o200k_base" in ESTIMATE_NOTE.format(encoding="o200k_base")


def test_encoding_configurable_from_env(monkeypatch):
    monkeypatch.setenv("TEPO_TOKEN_ENCODING", "o200k_base")
    assert Settings.from_env().token_encoding == "o200k_base"


def test_token_counter_does_not_use_t5():
    import app.services.token_counter as tc
    assert "transformers" not in tc.__dict__
