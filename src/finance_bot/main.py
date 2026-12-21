"""CLI entrypoint for running the Finance Tracker Telegram bot."""

from __future__ import annotations

import logging
import sys

from .bot import FinanceTelegramBot
from .config import Settings
from .db import FinanceDB
from .parser import OllamaParser


def main() -> None:
    settings = Settings.from_env()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    # Prevent httpx from spamming polling logs and exposing the Telegram bot token URL
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logger = logging.getLogger(__name__)

    if not settings.telegram_bot_token:
        logger.error("TELEGRAM_BOT_TOKEN is missing. Copy .env.example to .env and fill in your bot token.")
        sys.exit(1)

    if not settings.allowed_user_ids and not settings.allow_all_users:
        logger.warning(
            "ALLOWED_USER_IDS is empty and ALLOW_ALL_USERS is false — all users will be blocked until you add your ID."
        )

    db = FinanceDB(
        settings.db_path,
        default_currency=settings.default_currency,
        default_wallet=settings.default_wallet,
        timezone=settings.timezone,
    )
    parser = OllamaParser(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
        disable_thinking=settings.ollama_disable_thinking,
        num_thread=settings.ollama_num_thread,
        default_wallet=settings.default_wallet,
        default_currency=settings.default_currency,
    )

    bot = FinanceTelegramBot(settings, db, parser)
    app = bot.build_application()

    logger.info(
        "Starting Finance Tracker Bot (model=%s, ollama=%s, num_thread=%s, timeout=%.0fs, db=%s)",
        settings.ollama_model,
        settings.ollama_base_url,
        settings.ollama_num_thread,
        settings.ollama_timeout_seconds,
        settings.db_path,
    )
    app.run_polling(drop_pending_updates=False)


if __name__ == "__main__":
    main()
