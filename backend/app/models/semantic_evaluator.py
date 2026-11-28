"""Semantic similarity with sentence-transformers/all-MiniLM-L6-v2.

The cosine similarity of two sentence embeddings is a *signal* that two prompts talk
about the same thing. It is not proof of equal meaning. Measured in Phase 4:

    good paraphrase                    0.924
    "without recursion" -> "using recursion"   0.925   (negation flipped, score unchanged)
    "five differences" -> "differences"        0.962   (number dropped)
    "in a table" dropped                       0.966   (format dropped)
    SQL/NoSQL -> Python/Java                   0.496   (topic changed)

So the score catches topic drift but not lost negations, numbers or formats; those are
checked by the rule validator. The acceptance threshold is configurable
(TEPO_SEMANTIC_THRESHOLD) and must be calibrated on labelled data (Phase 11).
"""

from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)


class SemanticModelError(RuntimeError):
    """The sentence-transformer model could not be loaded."""


class SemanticEvaluator:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu"):
        self.model_name = model_name
        self.requested_device = device
        self.device = "not loaded"
        self._model = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> "SemanticEvaluator":
        if self.is_loaded:
            return self
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            device = self.requested_device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            elif device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
                device = "cpu"  # MiniLM is small; CPU is fast enough and avoids XPU driver issues
            start = time.perf_counter()
            self._model = SentenceTransformer(self.model_name, device=device)
        except Exception as exc:
            raise SemanticModelError(f"Could not load sentence-transformer {self.model_name!r}: {exc}") from exc
        self.device = device
        logger.info("Loaded %s on %s in %.1fs", self.model_name, device, time.perf_counter() - start)
        return self

    def similarities(self, original: str, candidates: list[str]) -> list[float]:
        """Cosine similarity between original and each candidate, in [-1, 1]. Empty text scores 0."""
        if not self.is_loaded:
            raise SemanticModelError("Semantic model is not loaded; call load() first.")
        if not candidates:
            return []
        if not original or not original.strip():
            return [0.0] * len(candidates)
        with self._lock:
            emb = self._model.encode([original, *candidates], normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False)
        # embeddings are unit length, so the dot product is the cosine similarity
        scores = emb[1:] @ emb[0]
        return [round(float(s), 4) if c and c.strip() else 0.0 for s, c in zip(scores, candidates)]

    def similarity(self, original: str, candidate: str) -> float:
        return self.similarities(original, [candidate])[0]


_evaluator: SemanticEvaluator | None = None
_singleton_lock = threading.Lock()


def get_semantic_evaluator() -> SemanticEvaluator:
    global _evaluator
    with _singleton_lock:
        if _evaluator is None:
            from app.core.config import get_settings

            s = get_settings()
            _evaluator = SemanticEvaluator(s.semantic_model, s.device).load()
        return _evaluator
