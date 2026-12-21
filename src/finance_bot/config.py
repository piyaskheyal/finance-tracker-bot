"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

_TIME_24_RE = re.compile(r"^(\d{1,2}):(\d{2})$")
_TIME_12_RE = re.compile(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)$", re.IGNORECASE)


def parse_hhmm(raw: str) -> tuple[int, int]:
    """Parse '23:00', '9:30', '11pm', or '11:30 pm' into (hour_24, minute)."""
    s = raw.strip()
    m24 = _TIME_24_RE.match(s)
    if m24:
        hour, minute = int(m24.group(1)), int(m24.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return hour, minute
        raise ValueError(f"Invalid 24-hour time '{raw}'. Use HH:MM (00:00–23:59).")

    m12 = _TIME_12_RE.match(s)
    if m12:
        hour = int(m12.group(1))
        minute = int(m12.group(2) or "0")
        meridiem = m12.group(3).lower()
        if not (1 <= hour <= 12 and 0 <= minute <= 59):
            raise ValueError(f"Invalid 12-hour time '{raw}'.")
        if meridiem == "am":
            hour = 0 if hour == 12 else hour
        else:
            hour = 12 if hour == 12 else hour + 12
        return hour, minute

    raise ValueError(f"Invalid time '{raw}'. Use HH:MM (e.g. 23:00) or 11pm.")


def normalize_hhmm(raw: str) -> str:
    """Return canonical zero-padded 24-hour 'HH:MM' string."""
    hour, minute = parse_hhmm(raw)
    return f"{hour:02d}:{minute:02d}"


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
    backup_dir: Path = Path("data/backups")
    backup_enabled: bool = True
    backup_time: str = "23:30"
    backup_keep_count: int = 14
    backup_send_telegram: bool = True
    reminder_enabled: bool = True
    reminder_time: str = "23:00"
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
        raw_backup_dir = os.getenv("BACKUP_DIR", "").strip()
        backup_dir = Path(raw_backup_dir).expanduser() if raw_backup_dir else (db_path.parent / "backups")
        backup_enabled = _parse_bool(os.getenv("BACKUP_ENABLED"), default=True)
        backup_time = normalize_hhmm(os.getenv("BACKUP_TIME", "23:30"))
        backup_keep_count = max(1, int(os.getenv("BACKUP_KEEP_COUNT", "14")))
        backup_send_telegram = _parse_bool(os.getenv("BACKUP_SEND_TELEGRAM"), default=True)
        reminder_enabled = _parse_bool(os.getenv("REMINDER_ENABLED"), default=True)
        reminder_time = normalize_hhmm(os.getenv("REMINDER_TIME", "23:00"))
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
            backup_dir=backup_dir,
            backup_enabled=backup_enabled,
            backup_time=backup_time,
            backup_keep_count=backup_keep_count,
            backup_send_telegram=backup_send_telegram,
            reminder_enabled=reminder_enabled,
            reminder_time=reminder_time,
            default_currency=currency,
            default_wallet=default_wallet,
            timezone=timezone,
            log_level=log_level,
        )
