"""Application settings.

Every value can be overridden with an environment variable (prefix TEPO_) or a
backend/.env file. See backend/.env.example for the full list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env reader (KEY=VALUE lines). Real environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _env(name: str, default: str) -> str:
    return os.environ.get(f"TEPO_{name}", default)


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # FLAN-T5 compression model
    model_dir: Path = PROJECT_ROOT / "trained_prompt_optimizer"
    device: str = "cpu"                 # cpu | auto | cuda | xpu
    num_beams: int = 4
    num_candidates: int = 4             # beams returned and checked by the validator
    repetition_penalty: float = 1.2     # chosen in Phase 3 from a 15-prompt comparison
    no_repeat_ngram_size: int = 0       # 0 disables
    max_input_chars: int = 20_000       # request size limit, before tokenization
    # Second model. None = single-model mode. from_env() points it at the train 2 checkpoint.
    model_b_dir: Path | None = None

    # Token counting (tiktoken). cl100k_base = GPT-4 / GPT-3.5; o200k_base = GPT-4o.
    token_encoding: str = "cl100k_base"

    # Semantic evaluation
    semantic_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Calibrated in Phase 11 (eval/results/threshold_sweep.csv): 0.85 rejected no faithful
    # compression and caught more corruptions than 0.80. Re-calibrate on your own data.
    semantic_threshold: float = 0.85

    # Rule validation and acceptance
    requirement_min_coverage: float = 0.5
    strict_negation: bool = True
    min_tokens_saved: int = 1

    # API
    load_models_on_startup: bool = True
    cors_origins: tuple[str, ...] = field(default=("http://localhost:5173", "http://127.0.0.1:5173"))
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv(BACKEND_DIR / ".env")
        d = cls()
        model_dir = Path(_env("MODEL_DIR", str(d.model_dir)))
        if not model_dir.is_absolute():
            model_dir = (PROJECT_ROOT / model_dir).resolve()
        default_b = Path.home() / "train2_work" / "train2_outputs" / "final_model"
        raw_b = _env("MODEL_B_DIR", str(default_b)).strip()      # set to empty to disable Model B
        model_b_dir = Path(raw_b) if raw_b else None
        if model_b_dir and not model_b_dir.is_absolute():
            model_b_dir = (PROJECT_ROOT / model_b_dir).resolve()
        origins = tuple(o.strip() for o in _env("CORS_ORIGINS", ",".join(d.cors_origins)).split(",") if o.strip())
        return cls(
            model_dir=model_dir,
            model_b_dir=model_b_dir,
            device=_env("DEVICE", d.device).lower(),
            num_beams=int(_env("NUM_BEAMS", str(d.num_beams))),
            num_candidates=int(_env("NUM_CANDIDATES", str(d.num_candidates))),
            repetition_penalty=float(_env("REPETITION_PENALTY", str(d.repetition_penalty))),
            no_repeat_ngram_size=int(_env("NO_REPEAT_NGRAM_SIZE", str(d.no_repeat_ngram_size))),
            max_input_chars=int(_env("MAX_INPUT_CHARS", str(d.max_input_chars))),
            token_encoding=_env("TOKEN_ENCODING", d.token_encoding),
            semantic_model=_env("SEMANTIC_MODEL", d.semantic_model),
            semantic_threshold=float(_env("SEMANTIC_THRESHOLD", str(d.semantic_threshold))),
            requirement_min_coverage=float(_env("REQUIREMENT_MIN_COVERAGE", str(d.requirement_min_coverage))),
            strict_negation=_env_bool("STRICT_NEGATION", d.strict_negation),
            min_tokens_saved=int(_env("MIN_TOKENS_SAVED", str(d.min_tokens_saved))),
            load_models_on_startup=_env_bool("LOAD_MODELS_ON_STARTUP", d.load_models_on_startup),
            cors_origins=origins,
            log_level=_env("LOG_LEVEL", d.log_level).upper(),
        )


@lru_cache
def get_settings() -> Settings:
    return Settings.from_env()
