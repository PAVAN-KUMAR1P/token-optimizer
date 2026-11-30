"""FLAN-T5 prompt compressor.

Loads the fine-tuned model in trained_prompt_optimizer/ once and generates compressed
candidates. This module knows nothing about validation or acceptance: it only turns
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

REQUIRED_FILES = ("config.json", "tokenizer.json")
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


class PromptCompressor:
    """Wraps the fine-tuned FLAN-T5 model. Call load() once, then generate() many times."""

    def __init__(self, model_dir: str | Path, device: str = "cpu", num_beams: int = 4,
                 num_candidates: int = 4, repetition_penalty: float = 1.2,
                 no_repeat_ngram_size: int = 0):
        self.model_dir = Path(model_dir)
        self.requested_device = device
        self.num_beams = max(1, num_beams)
        self.num_candidates = max(1, min(num_candidates, self.num_beams))
        self.repetition_penalty = repetition_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.prefix = "compress: "
        self.max_input_len = 512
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
            raise ModelLoadError(f"Model folder not found: {self.model_dir}. Run the training notebook "
                                 "or set TEPO_MODEL_DIR to the folder that holds the trained model.")
        missing = [f for f in REQUIRED_FILES if not (self.model_dir / f).is_file()]
        if not any((self.model_dir / f).is_file() for f in WEIGHT_FILES):
            missing.append(" or ".join(WEIGHT_FILES))
        if missing:
            raise ModelLoadError(f"Model folder {self.model_dir} is incomplete; missing: {', '.join(missing)}")

    def load(self) -> "PromptCompressor":
        if self.is_loaded:
            return self
        self.check_files()
        cfg_path = self.model_dir / "training_config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.prefix = cfg.get("prefix", self.prefix)
            self.max_input_len = int(cfg.get("max_input_len", self.max_input_len))
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            device = _resolve_device(self.requested_device)
            if device == "xpu":
                _patch_xpu_padding_mask()
            start = time.perf_counter()
            tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            # Default loading. transformers warns that shared.weight and lm_head.weight differ and
            # keeps both, which is correct. Do NOT pass tie_word_embeddings=False: that also
            # unties the encoder/decoder embeddings and leaves them randomly initialised.
            model = AutoModelForSeq2SeqLM.from_pretrained(self.model_dir)
            model.to(device).eval()
            torch.set_grad_enabled(False)
        except ModelLoadError:
            raise
        except Exception as exc:  # corrupt weights, incompatible transformers version, ...
            raise ModelLoadError(f"Could not load model from {self.model_dir}: {exc}") from exc
        self._tokenizer, self._model, self.device = tokenizer, model, device
        logger.info("Loaded FLAN-T5 compressor from %s on %s in %.1fs", self.model_dir, device,
                    time.perf_counter() - start)
        return self

    def _require_loaded(self) -> None:
        if not self.is_loaded:
            raise ModelLoadError("Model is not loaded; call load() first.")

    # ------------------------------------------------------------------ tokenizer helpers
    def count_t5_tokens(self, text: str, with_prefix: bool = True) -> int:
        self._require_loaded()
        return len(self._tokenizer((self.prefix if with_prefix else "") + text)["input_ids"])

    def unsupported_characters(self, text: str) -> set[str]:
        """Characters that the T5 tokenizer deletes or changes (checked live, cached per char)."""
        self._require_loaded()
        bad = set()
        for ch in set(text):
            if ch.isalnum() or ch == " ":
                continue
            if ch not in self._char_cache:
                probe = f"a{ch}b"
                decoded = self._tokenizer.decode(self._tokenizer(probe)["input_ids"], skip_special_tokens=True)
                self._char_cache[ch] = decoded == probe
            if not self._char_cache[ch]:
                bad.add(ch)
        return bad

    def _chunks(self, text: str) -> tuple[list[str], bool]:
        """Split text into sentence groups that fit the model input. Returns (chunks, truncated)."""
        if self.count_t5_tokens(text) <= self.max_input_len:
            return [text], False
        chunks, current = [], ""
        for sentence in _split_sentences(text):
            if self.count_t5_tokens(sentence) > self.max_input_len:
                return [], True  # one sentence alone is too long; refuse rather than cut it
            trial = f"{current} {sentence}".strip()
            if current and self.count_t5_tokens(trial) > self.max_input_len:
                chunks.append(current)
                current = sentence
            else:
                current = trial
        if current:
            chunks.append(current)
        return chunks, False

    # ------------------------------------------------------------------ generation
    def _generate_one(self, text: str) -> list[str]:
        enc = self._tokenizer(self.prefix + text, return_tensors="pt", truncation=True,
                              max_length=self.max_input_len).to(self.device)
        n = enc["input_ids"].shape[1]
        kwargs = dict(max_new_tokens=max(8, n), num_beams=self.num_beams,
                      num_return_sequences=self.num_candidates, early_stopping=self.num_beams > 1,
                      repetition_penalty=self.repetition_penalty)
        if self.no_repeat_ngram_size:
            kwargs["no_repeat_ngram_size"] = self.no_repeat_ngram_size
        out = self._model.generate(**enc, **kwargs)
        return [_norm(t) for t in self._tokenizer.batch_decode(out, skip_special_tokens=True)]

    def generate(self, prompt: str) -> GenerationResult:
        """Generate up to num_candidates distinct compressions of prompt."""
        self._require_loaded()
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")
        text = _norm(prompt)
        start = time.perf_counter()
        n_tokens = self.count_t5_tokens(text)
        chunks, truncated = self._chunks(text)
        if truncated:
            return GenerationResult([], n_tokens, 0, True, (time.perf_counter() - start) * 1000,
                                    [f"A single sentence exceeds the model limit of {self.max_input_len} T5 tokens."])
        with self._lock:
            per_chunk = [self._generate_one(c) for c in chunks]
        # candidate i = i-th beam of every chunk joined together
        candidates = []
        for i in range(self.num_candidates):
            joined = _norm(" ".join(beams[min(i, len(beams) - 1)] for beams in per_chunk))
            if joined and joined not in candidates:
                candidates.append(joined)
        notes = [f"Prompt split into {len(chunks)} chunks for the {self.max_input_len}-token model limit."] if len(chunks) > 1 else []
        return GenerationResult(candidates, n_tokens, len(chunks), False,
                                (time.perf_counter() - start) * 1000, notes)

    def compress_prompt(self, prompt: str) -> str:
        """Best single compression (top beam). Empty input returns ""."""
        if not isinstance(prompt, str) or not prompt.strip():
            return ""
        result = self.generate(prompt)
        return result.candidates[0] if result.candidates else ""


# ---------------------------------------------------------------------- Model B
# Model B (train 2) was trained on this exact template around the context text.
MODEL_B_PREFIX = (
    "Compress this agent working-memory context.\n\nTarget tokens: 400\n"
    "Protected fact ledger: copy these exact spans if they are relevant and not private.\n- none\n\n"
    "Return only compressed memory. Use compact labels: task, constraints, latest, decisions, evidence, "
    "errors, next, refs, warnings.\nIf protected facts cannot fit, include: warnings: "
    "required_facts_exceed_budget target_tokens=400\n\nInput context:\n"
)


def load_model_b(model_dir: str | Path, device: str = "cpu", num_beams: int = 4,
                 num_candidates: int = 4) -> PromptCompressor:
    """Load Model B with the input format and generation settings it was trained and checked with."""
    model_b = PromptCompressor(model_dir, device, num_beams, num_candidates, repetition_penalty=1.0)
    model_b.prefix = MODEL_B_PREFIX          # its folder has no training_config.json to override this
    return model_b.load()


# ---------------------------------------------------------------------- module-level singleton
_compressor: PromptCompressor | None = None
_singleton_lock = threading.Lock()


def get_compressor() -> PromptCompressor:
    """The shared, lazily loaded compressor configured from app settings."""
    global _compressor
    with _singleton_lock:
        if _compressor is None:
            from app.core.config import get_settings

            s = get_settings()
            _compressor = PromptCompressor(s.model_dir, s.device, s.num_beams, s.num_candidates,
                                           s.repetition_penalty, s.no_repeat_ngram_size).load()
        return _compressor


def compress_prompt(prompt: str) -> str:
    """compress_prompt(prompt) -> str using the shared model (loaded on first call)."""
    return get_compressor().compress_prompt(prompt)
