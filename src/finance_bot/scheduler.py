"""Lightweight timezone-aware daily scheduler for reminders and SQLite backups."""

from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime
from html import escape
from pathlib import Path
from typing import Any, Optional

from telegram.constants import ParseMode

from .config import Settings, parse_hhmm
from .db import FinanceDB
from .service import FinanceService

logger = logging.getLogger(__name__)


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


async def create_and_send_backup(
    *,
    bot: Any,
    db: FinanceDB,
    settings: Settings,
    chat_ids: list[int],
    tag: str = "auto",
    send_to_telegram: bool = True,
) -> Path:
    """Create a hot SQLite backup, rotate old copies, and optionally upload it to Telegram."""
    backup_path = db.create_backup(
        settings.backup_dir,
        keep_count=settings.backup_keep_count,
        tag=tag,
    )
    size_str = _format_size(backup_path.stat().st_size)
    local_count = len(db.list_backups(settings.backup_dir))
    label = "Daily Backup" if tag == "auto" else "Manual Backup"
    logger.info("Created SQLite backup %s (%s, %d local copies kept)", backup_path.name, size_str, local_count)

    if send_to_telegram and chat_ids:
        for chat_id in chat_ids:
            stats = db.get_stats(chat_id)
            caption = (
                f"<b>{label}</b> — <code>{escape(backup_path.name)}</code>\n"
                f"Size: {escape(size_str)} | Active entries: {stats['active_transactions']} | "
                f"Local copies: {local_count}/{settings.backup_keep_count}"
            )
            try:
                with backup_path.open("rb") as fh:
                    await bot.send_document(
                        chat_id=chat_id,
                        document=fh,
                        filename=backup_path.name,
                        caption=caption,
                        parse_mode=ParseMode.HTML,
                    )
            except Exception:
                logger.exception("Failed to send backup document to chat_id=%s", chat_id)

    return backup_path


class DailyScheduler:
    """Background asyncio task running daily reminders and automated SQLite backups."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: FinanceDB,
        service: FinanceService,
        bot: Any,
        poll_interval_seconds: float = 20.0,
    ) -> None:
        self.settings = settings
        self.db = db
        self.service = service
        self.bot = bot
        self.poll_interval_seconds = poll_interval_seconds
        self._task: Optional[asyncio.Task[None]] = None
        self._last_reminder_date: dict[int, date] = {}
        self._last_backup_date: Optional[date] = None

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run_loop(), name="finance-daily-scheduler")
            logger.info(
                "Daily scheduler started (tz=%s, default_reminder=%s enabled=%s, backup=%s enabled=%s keep=%d)",
                self.settings.timezone,
                self.settings.reminder_time,
                self.settings.reminder_enabled,
                self.settings.backup_time,
                self.settings.backup_enabled,
                self.settings.backup_keep_count,
            )

    async def stop(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def tick(self, now: Optional[datetime] = None) -> dict[str, int]:
        """Evaluate scheduled jobs for the current minute. Returns counts of fired jobs."""
        current = now or datetime.now(self.settings.tzinfo)
        today = current.date()
        reminders_sent = 0
        backups_run = 0

        # 1. Per-user daily reminders
        targets = self.db.list_reminder_targets(
            fallback_user_ids=self.settings.allowed_user_ids,
            default_enabled=self.settings.reminder_enabled,
            default_time=self.settings.reminder_time,
        )
        for user_id, chat_id, enabled, hhmm in targets:
            if not enabled:
                continue
            try:
                target_h, target_m = parse_hhmm(hhmm)
            except ValueError:
                continue
            if (current.hour, current.minute) == (target_h, target_m) and self._last_reminder_date.get(user_id) != today:
                self._last_reminder_date[user_id] = today
                html = self.service.get_daily_reminder_html(user_id, reminder_time=hhmm)
                try:
                    await self.bot.send_message(
                        chat_id=chat_id,
                        text=html,
                        parse_mode=ParseMode.HTML,
                    )
                    reminders_sent += 1
                    logger.info("Sent daily reminder to user_id=%s chat_id=%s at %s", user_id, chat_id, hhmm)
                except Exception:
                    logger.exception("Failed to send daily reminder to user_id=%s chat_id=%s", user_id, chat_id)

        # 2. Daily SQLite backup
        if self.settings.backup_enabled:
            backup_h, backup_m = parse_hhmm(self.settings.backup_time)
            if (current.hour, current.minute) == (backup_h, backup_m) and self._last_backup_date != today:
                self._last_backup_date = today
                chat_ids = self.db.list_backup_chat_ids(fallback_user_ids=self.settings.allowed_user_ids)
                try:
                    await create_and_send_backup(
                        bot=self.bot,
                        db=self.db,
                        settings=self.settings,
                        chat_ids=chat_ids,
                        tag="auto",
                        send_to_telegram=self.settings.backup_send_telegram,
                    )
                    backups_run += 1
                except Exception:
                    logger.exception("Automated daily backup failed")

        return {"reminders_sent": reminders_sent, "backups_run": backups_run}

    async def _run_loop(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unexpected error in daily scheduler tick")
            await asyncio.sleep(self.poll_interval_seconds)
