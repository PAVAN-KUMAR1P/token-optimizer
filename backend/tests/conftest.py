"""Shared test doubles: a fake compressor and evaluator so pipeline and API tests run
without loading any model. Real-model tests are marked with @pytest.mark.model."""

from dataclasses import dataclass, field

import pytest

from app.core.config import Settings
from app.services import rules


@dataclass
class FakeGeneration:
    candidates: list[str]
    input_t5_tokens: int = 10
    chunks: int = 1
    truncated: bool = False
    duration_ms: float = 1.0
    notes: list[str] = field(default_factory=list)


class FakeCompressor:
    """Returns pre-set outputs for given inputs (or the input unchanged)."""

    device = "cpu"
    is_loaded = True

    def __init__(self, outputs: dict[str, list[str]] | None = None):
        self.outputs = outputs or {}
        self.calls: list[str] = []
        self.args: list[tuple] = []

    def generate(self, prompt, *args):
        self.calls.append(prompt)
        self.args.append(args)
        return FakeGeneration(self.outputs.get(prompt, [prompt]))

    def unsupported_characters(self, text):
        return rules.find_unsupported_characters(text)


class FakeEvaluator:
    """Similarity = 1.0 for identical text, a per-text override if given, else a fixed score."""

    device = "cpu"
    is_loaded = True

    def __init__(self, score: float = 0.95, overrides: dict[str, float] | None = None):
        self.score = score
        self.overrides = overrides or {}

    def similarities(self, original, candidates):
        return [1.0 if c == original else self.overrides.get(c, self.score) for c in candidates]


class FakeClassifier:
    is_loaded = True
    version = 2

    def __init__(self, role="developer", confidence=0.8):
        self.role, self.confidence = role, confidence

    def predict(self, text):
        return self.role, self.confidence


@pytest.fixture
def settings():
    return Settings(load_models_on_startup=False)
