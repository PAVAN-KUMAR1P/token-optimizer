"""FLAN-T5 prompt models: compress (Token-efficient, Balanced) and enhance (Performance).

Loads the fine-tuned Plan 2 models once (models/trained_models/02_compress_model/model and
03_enhance_model/model) and generates candidates. This module knows nothing about validation or acceptance: it only turns
text into model output. Model output is NOT guaranteed to preserve meaning; the rule
validator and acceptance engine decide whether it can be used.

Tokenizer note: this module uses the T5 SentencePiece tokenizer for model input and
output only. Token *savings* are measured separately with tiktoken (token_counter.py).
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

REQUIRED_FILES = ("config.json", "tokenizer.json", "tepo_config.json")
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


class ModelLoadError(RuntimeError):
    """The model folder is missing, incomplete or cannot be loaded."""


@dataclass
class GenerationResult:
    candidates: list[str]            # distinct outputs, best beam first; empty if not generated
    input_t5_tokens: int             # T5 tokens of the prompt, including the prefix
    chunks: int = 1                  # number of sentence chunks the prompt was split into
    truncated: bool = False          # True if a single sentence exceeds the model input limit
    duration_ms: float = 0.0
    notes: list[str] = field(default_factory=list)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p for p in parts if p]


def _resolve_device(requested: str) -> str:
    import torch

    requested = (requested or "cpu").lower()
    has_cuda = torch.cuda.is_available()
    has_xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
    if requested == "auto":
        return "cuda" if has_cuda else "xpu" if has_xpu else "cpu"
    if requested == "cuda" and not has_cuda or requested == "xpu" and not has_xpu:
        logger.warning("Device %r requested but not available; using CPU.", requested)
        return "cpu"
    if requested not in {"cpu", "cuda", "xpu"}:
        raise ModelLoadError(f"Unknown device {requested!r}; use cpu, auto, cuda or xpu.")
    return requested


def _patch_xpu_padding_mask() -> None:
    """Intel Arc driver workaround copied from the training notebook.

    Building padding masks with advanced indexing fails on some Arc drivers with
    UR_RESULT_ERROR_OUT_OF_RESOURCES; index_select produces the same mask.
    Tested with transformers 5.24.1 and torch 2.15.0+xpu.
    """
    import transformers.masking_utils as mu

    if getattr(mu, "_tepo_patched", False):
        return
    original_fn = mu.padding_mask_function

    def xpu_padding_mask_function(padding_mask):
        original = original_fn(padding_mask)

        def inner_mask(batch_idx, head_idx, q_idx, kv_idx):
            if getattr(batch_idx, "ndim", 0) == 4 and getattr(kv_idx, "ndim", 0) == 4:
                rows = padding_mask.index_select(0, batch_idx.flatten())
                return rows.index_select(1, kv_idx.flatten())[:, None, None, :]
            return original(batch_idx, head_idx, q_idx, kv_idx)

        return inner_mask

    mu.padding_mask_function = xpu_padding_mask_function
    mu._tepo_patched = True


class Seq2SeqModel:
    """One fine-tuned FLAN-T5 model with its tepo_config.json. Call load() once, then generate()."""

    task = ""
    default_max_in = 384
    default_max_out = 256

    def __init__(self, model_dir: str | Path, device: str = "cpu", num_beams: int = 4, num_candidates: int = 4):
        self.model_dir = Path(model_dir)
        self.requested_device = device
        self.num_beams = max(1, num_beams)
        self.num_candidates = max(1, min(num_candidates, self.num_beams))
        self.max_input_len = self.default_max_in
        self.max_output_len = self.default_max_out
        self.config: dict = {}
        self.device = "not loaded"
        self._model = None
        self._tokenizer = None
        self._lock = threading.Lock()        # one generation at a time on the shared model
        self._char_cache: dict[str, bool] = {}

    # ------------------------------------------------------------------ loading
    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def check_files(self) -> None:
        if not self.model_dir.is_dir():
            raise ModelLoadError(f"Model folder not found: {self.model_dir}. Run the training notebooks "
                                 "or set the TEPO_*_DIR variable to the folder that holds the trained model.")
        missing = [f for f in REQUIRED_FILES if not (self.model_dir / f).is_file()]
        if not any((self.model_dir / f).is_file() for f in WEIGHT_FILES):
            missing.append(" or ".join(WEIGHT_FILES))
        if missing:
            raise ModelLoadError(f"Model folder {self.model_dir} is incomplete; missing: {', '.join(missing)}")

    def load(self):
        if self.is_loaded:
            return self
        self.check_files()
        try:
            self.config = json.loads((self.model_dir / "tepo_config.json").read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ModelLoadError(f"Bad tepo_config.json in {self.model_dir}: {exc}") from exc
        if self.task and self.config.get("task") != self.task:
            raise ModelLoadError(f"{self.model_dir} holds a {self.config.get('task')!r} model, expected {self.task!r}.")
        self.max_input_len = int(self.config.get("max_in", self.max_input_len))
        self.max_output_len = int(self.config.get("max_out", self.max_output_len))
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            device = _resolve_device(self.requested_device)
            if device == "xpu":
                _patch_xpu_padding_mask()
            start = time.perf_counter()
            tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            model = AutoModelForSeq2SeqLM.from_pretrained(self.model_dir)
            model.to(device).eval()
            torch.set_grad_enabled(False)
        except Exception as exc:  # corrupt weights, incompatible transformers version, ...
            raise ModelLoadError(f"Could not load model from {self.model_dir}: {exc}") from exc
        self._tokenizer, self._model, self.device = tokenizer, model, device
        logger.info("Loaded %s model from %s on %s in %.1fs", self.task, self.model_dir, device,
                    time.perf_counter() - start)
        return self

    def _require_loaded(self) -> None:
        if not self.is_loaded:
            raise ModelLoadError("Model is not loaded; call load() first.")

    # ------------------------------------------------------------------ tokenizer helpers
    def count_t5_tokens(self, text: str) -> int:
        self._require_loaded()
        return len(self._tokenizer(text)["input_ids"])

    def unsupported_characters(self, text: str) -> set[str]:
        """Characters that the T5 tokenizer deletes or changes (checked live, cached per char)."""
        self._require_loaded()
        bad = set()
        for ch in set(text):
            if ch.isalnum() or ch in " \n":
                continue
            if ch not in self._char_cache:
                probe = f"a{ch}b"
                decoded = self._tokenizer.decode(self._tokenizer(probe)["input_ids"], skip_special_tokens=True)
                self._char_cache[ch] = decoded == probe
            if not self._char_cache[ch]:
                bad.add(ch)
        return bad

    def _generate_raw(self, text: str) -> list[str]:
        enc = self._tokenizer(text, return_tensors="pt", truncation=True,
                              max_length=self.max_input_len).to(self.device)
        out = self._model.generate(**enc, max_new_tokens=self.max_output_len, num_beams=self.num_beams,
                                   num_return_sequences=self.num_candidates, early_stopping=self.num_beams > 1)
        return self._tokenizer.batch_decode(out, skip_special_tokens=True)


class PromptCompressor(Seq2SeqModel):
    """02_compress_model. Input: "compress [level=<light|strong>] [role=<role>]: <prompt>"."""

    task = "compress"

    @staticmethod
    def prefix(level: str, role: str) -> str:
        return f"compress [level={level}] [role={role}]: "

    def _chunks(self, text: str, prefix: str) -> tuple[list[str], bool]:
        """Split text into sentence groups that fit the model input. Returns (chunks, truncated)."""
        if self.count_t5_tokens(prefix + text) <= self.max_input_len:
            return [text], False
        chunks, current = [], ""
        for sentence in _split_sentences(text):
            if self.count_t5_tokens(prefix + sentence) > self.max_input_len:
                return [], True  # one sentence alone is too long; refuse rather than cut it
            trial = f"{current} {sentence}".strip()
            if current and self.count_t5_tokens(prefix + trial) > self.max_input_len:
                chunks.append(current)
                current = sentence
            else:
                current = trial
        if current:
            chunks.append(current)
        return chunks, False

    def generate(self, prompt: str, level: str = "light", role: str = "general") -> GenerationResult:
        """Up to num_candidates distinct compressions of prompt."""
        self._require_loaded()
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")
        text, prefix = _norm(prompt), self.prefix(level, role)
        start = time.perf_counter()
        n_tokens = self.count_t5_tokens(prefix + text)
        chunks, truncated = self._chunks(text, prefix)
        if truncated:
            return GenerationResult([], n_tokens, 0, True, (time.perf_counter() - start) * 1000,
                                    [f"A single sentence exceeds the model limit of {self.max_input_len} T5 tokens."])
        with self._lock:
            per_chunk = [[_norm(t) for t in self._generate_raw(prefix + c)] for c in chunks]
        candidates = []          # candidate i = i-th beam of every chunk joined together
        for i in range(self.num_candidates):
            joined = _norm(" ".join(beams[min(i, len(beams) - 1)] for beams in per_chunk))
            if joined and joined not in candidates:
                candidates.append(joined)
        notes = [f"Prompt split into {len(chunks)} chunks for the {self.max_input_len}-token model limit."] if len(chunks) > 1 else []
        return GenerationResult(candidates, n_tokens, len(chunks), False, (time.perf_counter() - start) * 1000, notes)


class PromptEnhancer(Seq2SeqModel):
    """03_enhance_model. Input: "enhance [role=<role>]: <prompt>", line breaks written as the marker."""

    task = "enhance"
    default_max_in = 256
    default_max_out = 384

    @property
    def marker(self) -> str:
        return self.config.get("newline_marker", "||")

    def to_model(self, text: str) -> str:
        return re.sub(r"\s*\n\s*", f" {self.marker} ", str(text).strip())

    def from_model(self, text: str) -> str:
        return re.sub(rf"\s*{re.escape(self.marker)}\s*", "\n", str(text)).strip()

    def generate(self, prompt: str, role: str = "general") -> GenerationResult:
        self._require_loaded()
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")
        start = time.perf_counter()
        text = f"enhance [role={role}]: {self.to_model(prompt)}"
        n_tokens = self.count_t5_tokens(text)
        if n_tokens > self.max_input_len:
            return GenerationResult([], n_tokens, 0, True, (time.perf_counter() - start) * 1000,
                                    [f"The prompt exceeds the enhance model limit of {self.max_input_len} T5 tokens."])
        with self._lock:
            raw = self._generate_raw(text)
        candidates = list(dict.fromkeys(c for c in (self.from_model(r) for r in raw) if c))
        return GenerationResult(candidates, n_tokens, 1, False, (time.perf_counter() - start) * 1000)


def body_of(enhanced: str) -> str:
    """The rewritten prompt without the appended "Guidelines:" block (used for the similarity check)."""
    return re.split(r"\n\s*Guidelines:", enhanced)[0].strip()
