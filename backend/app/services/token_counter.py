"""Token counting with tiktoken.

Two different tokenizers exist in this project and must not be mixed:

* The FLAN-T5 SentencePiece tokenizer turns text into model input IDs. It lives in
  app/models/generator.py and is used only to run the model.
* tiktoken (this module) measures how many tokens a prompt costs when sent to a
  target LLM. It never touches the model.

cl100k_base is the tokenizer of GPT-4 and GPT-3.5; o200k_base is GPT-4o's. Other
providers (Claude, Gemini, Llama, ...) use their own tokenizers, so for them these
counts are estimates. Savings percentages usually transfer better than raw counts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

import tiktoken

ESTIMATE_NOTE = (
    "Counts use the tiktoken '{encoding}' encoding. They are exact only for models that use "
    "this tokenizer and estimates for other providers."
)


@lru_cache(maxsize=8)
def get_encoding(name: str) -> tiktoken.Encoding:
    """Load (once) and return a tiktoken encoding. Raises ValueError for unknown names."""
    if name not in tiktoken.list_encoding_names():
        raise ValueError(f"Unknown tiktoken encoding {name!r}. Available: {tiktoken.list_encoding_names()}")
    return tiktoken.get_encoding(name)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Number of tokens in text. Empty or None text has 0 tokens.

    disallowed_special=() makes text such as "<|endoftext|>" count as ordinary text
    instead of raising an error, because user prompts may contain it.
    """
    if not text:
        return 0
    return len(get_encoding(encoding_name).encode(text, disallowed_special=()))


@dataclass(frozen=True)
class TokenStats:
    original_tokens: int
    optimized_tokens: int
    tokens_saved: int            # negative if the optimized prompt is longer
    reduction_percentage: float  # negative if the optimized prompt is longer
    encoding: str

    @property
    def is_shorter(self) -> bool:
        return self.tokens_saved > 0

    def to_dict(self) -> dict:
        return asdict(self)


def compute_token_stats(original: str, optimized: str, encoding_name: str = "cl100k_base") -> TokenStats:
    """Tokens Saved = Original - Optimized; Reduction % = Saved / Original * 100.

    With 0 original tokens the reduction is defined as 0.0 to avoid division by zero.
    """
    original_tokens = count_tokens(original, encoding_name)
    optimized_tokens = count_tokens(optimized, encoding_name)
    saved = original_tokens - optimized_tokens
    pct = round(saved / original_tokens * 100, 2) if original_tokens else 0.0
    return TokenStats(original_tokens, optimized_tokens, saved, pct, encoding_name)
