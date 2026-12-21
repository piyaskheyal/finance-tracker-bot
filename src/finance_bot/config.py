"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_user_ids(raw: str | None) -> frozenset[int]:
    if not raw:
        return frozenset()
    ids: set[int] = set()
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned:
            ids.add(int(cleaned))
    return frozenset(ids)


def _detect_cpu_threads() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 4)


def _parse_optional_int(raw: str | None) -> int | None:
    if raw is None or not raw.strip():
        return None
    val = int(raw.strip())
    return val if val > 0 else None


@dataclass(frozen=True)
class Settings:
    telegram_bot_token: str
    allowed_user_ids: frozenset[int] = field(default_factory=frozenset)
    allow_all_users: bool = False
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:1.7b"
    ollama_timeout_seconds: float = 60.0
    ollama_disable_thinking: bool = True
    ollama_num_thread: int = field(default_factory=_detect_cpu_threads)
    db_path: Path = Path("data/finance.db")
    default_currency: str = "BDT"
    default_wallet: str = "cash"
    timezone: str = "Asia/Dhaka"
    log_level: str = "INFO"

    @property
    def tzinfo(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "Settings":
        if env_file is not None:
            load_dotenv(env_file, override=False)
        else:
            load_dotenv(override=False)

        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        allowed = _parse_user_ids(os.getenv("ALLOWED_USER_IDS"))
        allow_all = _parse_bool(os.getenv("ALLOW_ALL_USERS"), default=False)
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
        ollama_model = os.getenv("OLLAMA_MODEL", "qwen3:1.7b").strip()
        ollama_timeout = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "60"))
        disable_thinking = _parse_bool(os.getenv("OLLAMA_DISABLE_THINKING"), default=True)
        num_thread = _parse_optional_int(os.getenv("OLLAMA_NUM_THREAD")) or _detect_cpu_threads()
        db_path = Path(os.getenv("DB_PATH", "./data/finance.db")).expanduser()
        currency = os.getenv("DEFAULT_CURRENCY", "BDT").strip().upper()
        default_wallet = os.getenv("DEFAULT_WALLET", "cash").strip().lower()
        timezone = os.getenv("TIMEZONE", "Asia/Dhaka").strip()
        log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper()

        # Validate timezone early
        ZoneInfo(timezone)

        return cls(
            telegram_bot_token=token,
            allowed_user_ids=allowed,
            allow_all_users=allow_all,
            ollama_base_url=ollama_url,
            ollama_model=ollama_model,
            ollama_timeout_seconds=ollama_timeout,
            ollama_disable_thinking=disable_thinking,
            ollama_num_thread=num_thread,
            db_path=db_path,
            default_currency=currency,
            default_wallet=default_wallet,
            timezone=timezone,
            log_level=log_level,
        )
