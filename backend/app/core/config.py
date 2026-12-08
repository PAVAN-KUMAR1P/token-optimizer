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
MODELS_DIR = PROJECT_ROOT / "models" / "trained_models"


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
    # Plan 2 models (notebooks 01-03, archived in models/trained_models/)
    compress_dir: Path = MODELS_DIR / "02_compress_model" / "model"     # Token-efficient + Balanced
    enhance_dir: Path = MODELS_DIR / "03_enhance_model" / "model"       # Performance (loaded on first use)
    classifier_path: Path = MODELS_DIR / "01_persona_classifier" / "model" / "persona_classifier.joblib"
    device: str = "cpu"                 # cpu | auto | cuda | xpu
    num_beams: int = 4
    num_candidates: int = 4             # beams returned and checked by the validator
    max_input_chars: int = 20_000       # request size limit, before tokenization

    # Token counting (tiktoken). cl100k_base = GPT-4 / GPT-3.5; o200k_base = GPT-4o.
    token_encoding: str = "cl100k_base"

    # Semantic evaluation
    semantic_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Calibrated in Phase 11 (eval/results/threshold_sweep.csv): 0.85 rejected no faithful
    # compression and caught more corruptions than 0.80. Re-calibrate on your own data.
    semantic_threshold: float = 0.85    # used by the offline eval scripts

    # Per-mode acceptance rules (plan2 §5, the rules notebook 04 was evaluated with)
    sem_token_efficient: float = 0.85
    min_reduction_token_efficient: float = 0.15   # Token-efficient must save at least 15 %
    sem_balanced: float = 0.90
    sem_performance: float = 0.70
    max_growth_performance: float = 3.0           # Performance output at most 3x the input tokens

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
        def path(name: str, default: Path) -> Path:
            p = Path(_env(name, str(default)))
            return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

        origins = tuple(o.strip() for o in _env("CORS_ORIGINS", ",".join(d.cors_origins)).split(",") if o.strip())
        return cls(
            compress_dir=path("COMPRESS_DIR", d.compress_dir),
            enhance_dir=path("ENHANCE_DIR", d.enhance_dir),
            classifier_path=path("CLASSIFIER_PATH", d.classifier_path),
            device=_env("DEVICE", d.device).lower(),
            num_beams=int(_env("NUM_BEAMS", str(d.num_beams))),
            num_candidates=int(_env("NUM_CANDIDATES", str(d.num_candidates))),
            max_input_chars=int(_env("MAX_INPUT_CHARS", str(d.max_input_chars))),
            token_encoding=_env("TOKEN_ENCODING", d.token_encoding),
            semantic_model=_env("SEMANTIC_MODEL", d.semantic_model),
            semantic_threshold=float(_env("SEMANTIC_THRESHOLD", str(d.semantic_threshold))),
            sem_token_efficient=float(_env("SEM_TOKEN_EFFICIENT", str(d.sem_token_efficient))),
            min_reduction_token_efficient=float(_env("MIN_REDUCTION_TOKEN_EFFICIENT", str(d.min_reduction_token_efficient))),
            sem_balanced=float(_env("SEM_BALANCED", str(d.sem_balanced))),
            sem_performance=float(_env("SEM_PERFORMANCE", str(d.sem_performance))),
            max_growth_performance=float(_env("MAX_GROWTH_PERFORMANCE", str(d.max_growth_performance))),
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
