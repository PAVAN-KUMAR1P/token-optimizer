"""Tests for the FLAN-T5 compressor. These load the real model (marker: model).

Skip them with:  pytest -m "not model"
"""

import pytest

from app.core.config import get_settings
from app.models.generator import ModelLoadError, PromptCompressor

pytestmark = pytest.mark.model

BINARY_SEARCH = ("Explain binary search in Python. Give me a detailed step-by-step explanation with an "
                 "example. Do not use recursion. Keep the explanation beginner-friendly.")


@pytest.fixture(scope="session")
def compressor():
    s = get_settings()
    if not s.model_dir.is_dir():
        pytest.skip(f"model folder not found: {s.model_dir}")
    return PromptCompressor(s.model_dir, device="cpu").load()


def test_loads_on_cpu(compressor):
    assert compressor.is_loaded and compressor.device == "cpu"
    assert compressor.prefix == "compress: " and compressor.max_input_len == 512


def test_compress_prompt_returns_text(compressor):
    out = compressor.compress_prompt(BINARY_SEARCH)
    assert isinstance(out, str) and out
    assert "recursion" in out.lower()  # observed behaviour, not a guarantee


def test_generate_returns_distinct_candidates(compressor):
    result = compressor.generate(BINARY_SEARCH)
    assert 1 <= len(result.candidates) <= 4
    assert len(set(result.candidates)) == len(result.candidates)
    assert result.input_t5_tokens > 0 and not result.truncated and result.chunks == 1


def test_generation_is_deterministic(compressor):
    assert compressor.compress_prompt(BINARY_SEARCH) == compressor.compress_prompt(BINARY_SEARCH)


def test_empty_prompt(compressor):
    assert compressor.compress_prompt("   ") == ""
    with pytest.raises(ValueError):
        compressor.generate("")


def test_long_prompt_is_chunked_not_truncated(compressor):
    sentences = [f"Step {i}: describe the role of component number {i} in the data pipeline clearly." for i in range(80)]
    prompt = " ".join(sentences)
    assert compressor.count_t5_tokens(prompt) > compressor.max_input_len
    result = compressor.generate(prompt)
    assert result.chunks > 1 and not result.truncated and result.candidates


def test_single_huge_sentence_is_refused(compressor):
    prompt = "Describe " + ", ".join(f"item{i}" for i in range(600)) + "."
    result = compressor.generate(prompt)
    assert result.truncated and result.candidates == []


def test_live_unsupported_characters(compressor):
    assert compressor.unsupported_characters('Return {"a": 1} with `code` and x < y') == {"{", "}", "`", "<"}
    assert compressor.unsupported_characters("Plain text, with (brackets) and 50%.") == set()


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
