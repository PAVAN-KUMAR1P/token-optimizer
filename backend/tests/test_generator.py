"""Tests for the compress and enhance models. Most load the real models (marker: model).

Skip them with:  pytest -m "not model"
"""

import pytest

from app.core.config import get_settings
from app.models.generator import ModelLoadError, PromptCompressor, PromptEnhancer, body_of

BINARY_SEARCH = ("Explain binary search in Python. Give me a detailed step-by-step explanation with an "
                 "example. Do not use recursion. Keep the explanation beginner-friendly.")


@pytest.fixture(scope="session")
def compressor():
    s = get_settings()
    if not s.compress_dir.is_dir():
        pytest.skip(f"model folder not found: {s.compress_dir}")
    return PromptCompressor(s.compress_dir, device="cpu").load()


@pytest.fixture(scope="session")
def enhancer():
    s = get_settings()
    if not s.enhance_dir.is_dir():
        pytest.skip(f"model folder not found: {s.enhance_dir}")
    return PromptEnhancer(s.enhance_dir, device="cpu").load()


@pytest.mark.model
def test_compressor_loads_config(compressor):
    assert compressor.is_loaded and compressor.device == "cpu"
    assert compressor.config["task"] == "compress" and compressor.max_input_len == 384


@pytest.mark.model
def test_generate_returns_distinct_candidates(compressor):
    result = compressor.generate(BINARY_SEARCH, "light", "developer")
    assert 1 <= len(result.candidates) <= 4
    assert len(set(result.candidates)) == len(result.candidates)
    assert result.input_t5_tokens > 0 and not result.truncated and result.chunks == 1


@pytest.mark.model
def test_generation_is_deterministic(compressor):
    a = compressor.generate(BINARY_SEARCH, "strong", "student").candidates
    assert a == compressor.generate(BINARY_SEARCH, "strong", "student").candidates


@pytest.mark.model
def test_empty_prompt(compressor):
    with pytest.raises(ValueError):
        compressor.generate("")


@pytest.mark.model
def test_long_prompt_is_chunked_not_truncated(compressor):
    prompt = " ".join(f"Step {i}: describe the role of component number {i} in the data pipeline clearly."
                      for i in range(80))
    result = compressor.generate(prompt)
    assert result.chunks > 1 and not result.truncated and result.candidates


@pytest.mark.model
def test_single_huge_sentence_is_refused(compressor):
    prompt = "Describe " + ", ".join(f"item{i}" for i in range(600)) + "."
    result = compressor.generate(prompt)
    assert result.truncated and result.candidates == []


@pytest.mark.model
def test_live_unsupported_characters(compressor):
    assert compressor.unsupported_characters('Return {"a": 1} with `code` and x < y') == {"{", "}", "`", "<"}
    assert compressor.unsupported_characters("Plain text, with (brackets) and 50%.") == set()


@pytest.mark.model
def test_enhancer_rewrites_with_guidelines(enhancer):
    result = enhancer.generate("Write a function to sort a list.", "developer")
    assert result.candidates and not result.truncated
    assert len(result.candidates[0]) > len("Write a function to sort a list.")


def test_enhancer_newline_marker_roundtrip(tmp_path):
    e = PromptEnhancer(tmp_path)
    e.config = {"newline_marker": "||"}
    assert e.to_model("a\n  b\nc") == "a || b || c"
    assert e.from_model("a || b || c") == "a\nb\nc"


def test_body_of_strips_guidelines():
    assert body_of("Sort the list.\nGuidelines:\n- Use Python.") == "Sort the list."


def test_missing_model_dir_raises(tmp_path):
    with pytest.raises(ModelLoadError, match="not found"):
        PromptCompressor(tmp_path / "nope").load()


def test_incomplete_model_dir_raises(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ModelLoadError, match="incomplete"):
        PromptCompressor(tmp_path).load()


def test_unloaded_model_raises():
    with pytest.raises(ModelLoadError):
        PromptCompressor("x").generate("hello")
