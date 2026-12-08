"""Role detection (role = Auto): MiniLM embeddings + logistic regression.

Loads models/trained_models/01_persona_classifier/model/persona_classifier.joblib (v2, trained on
1,104 hand-labelled real prompts; about 0.54 accuracy on held-out real prompts). It shares the
sentence-transformer already loaded by the semantic evaluator when the embedding model is the same.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

ROLES = ("developer", "student", "writer", "researcher", "business", "general")


class RoleClassifierError(RuntimeError):
    """The classifier file is missing or cannot be loaded."""


class RoleClassifier:
    def __init__(self, path: str | Path, evaluator=None):
        self.path = Path(path)
        self.evaluator = evaluator          # SemanticEvaluator whose MiniLM can be reused
        self._bundle = None
        self._embedder = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    def load(self) -> "RoleClassifier":
        if self.is_loaded:
            return self
        if not self.path.is_file():
            raise RoleClassifierError(f"Role classifier not found: {self.path}")
        try:
            import joblib

            bundle = joblib.load(self.path)
            ev = self.evaluator
            if ev is not None and getattr(ev, "_model", None) is not None and ev.model_name == bundle["embed_model"]:
                self._embedder = ev._model
            else:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer(bundle["embed_model"], device="cpu")
        except Exception as exc:
            raise RoleClassifierError(f"Could not load role classifier {self.path}: {exc}") from exc
        self._bundle = bundle
        logger.info("Loaded role classifier %s (version %s)", self.path, bundle.get("version", 1))
        return self

    @property
    def version(self) -> int:
        return int(self._bundle.get("version", 1)) if self._bundle else 0

    def predict(self, text: str) -> tuple[str, float]:
        """(role, confidence). Below the bundle's threshold the role is "general"."""
        if not self.is_loaded:
            raise RoleClassifierError("Role classifier is not loaded; call load() first.")
        with self._lock:
            x = self._embedder.encode([text], normalize_embeddings=True, show_progress_bar=False)
        clf = self._bundle["clf"]
        proba = clf.predict_proba(x)[0]
        i = int(proba.argmax())
        conf = float(proba[i])
        role = str(clf.classes_[i]) if conf >= float(self._bundle.get("threshold", 0.0)) else "general"
        return role, round(conf, 3)
