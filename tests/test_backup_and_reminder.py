"""Tests for hot SQLite backups, rotation, reminder preferences, and DailyScheduler."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest

from finance_bot.config import Settings, normalize_hhmm, parse_hhmm
from finance_bot.db import FinanceDB
from finance_bot.models import to_minor_units
from finance_bot.parser import OllamaParser
from finance_bot.scheduler import DailyScheduler
from finance_bot.service import FinanceService

DHAKA = ZoneInfo("Asia/Dhaka")
USER_ID = 7777


def test_time_parsing_24h_and_12h() -> None:
    assert parse_hhmm("23:00") == (23, 0)
    assert normalize_hhmm("9:05") == "09:05"
    assert normalize_hhmm("11pm") == "23:00"
    assert normalize_hhmm("11:30 pm") == "23:30"
    assert normalize_hhmm("12am") == "00:00"
    assert normalize_hhmm("12:15pm") == "12:15"

    with pytest.raises(ValueError):
        parse_hhmm("25:00")
    with pytest.raises(ValueError):
        parse_hhmm("invalid")


def test_hot_sqlite_backup_and_rotation(tmp_path: Path) -> None:
    db_file = tmp_path / "finance.db"
    backup_dir = tmp_path / "backups"
    db = FinanceDB(db_file, timezone="Asia/Dhaka")
    try:
        db.add_transaction(
            USER_ID,
            kind="expense",
            amount_minor=to_minor_units(200),
            category="Food",
            description="pasta",
        )
        created: list[Path] = []
        for i in range(5):
            p = db.create_backup(backup_dir, keep_count=3, tag=f"t{i}")
            created.append(p)

        # Rotation kept only the newest 3 files
        remaining = db.list_backups(backup_dir)
        assert len(remaining) == 3

        # Verify the backup file is a valid standalone SQLite DB with our transaction
        verify_conn = sqlite3.connect(str(created[-1]))
        try:
            row = verify_conn.execute(
                "SELECT description, amount_minor FROM transactions WHERE user_id = ?",
                (USER_ID,),
            ).fetchone()
            assert row == ("pasta", 20000)
        finally:
            verify_conn.close()
    finally:
        db.close()


async def test_daily_scheduler_fires_reminder_and_backup_once_per_day(tmp_path: Path) -> None:
    db = FinanceDB(tmp_path / "finance.db", timezone="Asia/Dhaka")
    parser = OllamaParser(base_url="http://localhost:11434", model="qwen3:1.7b")
    service = FinanceService(db, parser)
    settings = Settings(
        telegram_bot_token="test-token",
        allowed_user_ids=frozenset({USER_ID}),
        db_path=tmp_path / "finance.db",
        backup_dir=tmp_path / "backups",
        backup_enabled=True,
        backup_time="23:30",
        backup_keep_count=14,
        backup_send_telegram=True,
        reminder_enabled=True,
        reminder_time="23:00",
        timezone="Asia/Dhaka",
    )

    mock_bot = AsyncMock()
    scheduler = DailyScheduler(settings=settings, db=db, service=service, bot=mock_bot)

    try:
        # Log one expense today so the reminder recap shows it
        db.add_transaction(
            USER_ID,
            kind="expense",
            amount_minor=to_minor_units(150),
            category="Food",
            description="biriyani",
        )

        # At 22:59 nothing fires
        res = await scheduler.tick(datetime(2026, 12, 22, 22, 59, tzinfo=DHAKA))
        assert res == {"reminders_sent": 0, "backups_run": 0}

        # At 23:00 reminder fires once
        res = await scheduler.tick(datetime(2026, 12, 22, 23, 0, tzinfo=DHAKA))
        assert res == {"reminders_sent": 1, "backups_run": 0}
        assert mock_bot.send_message.await_count == 1
        sent_text = mock_bot.send_message.await_args.kwargs["text"]
        assert "Daily Finance Check-in (23:00)" in sent_text
        assert "150 BDT" in sent_text

        # Second tick within the same minute does NOT double-send
        res_dup = await scheduler.tick(datetime(2026, 12, 22, 23, 0, 30, tzinfo=DHAKA))
        assert res_dup == {"reminders_sent": 0, "backups_run": 0}
        assert mock_bot.send_message.await_count == 1

        # At 23:30 backup runs, saves locally, and sends document to Telegram
        res_bak = await scheduler.tick(datetime(2026, 12, 22, 23, 30, tzinfo=DHAKA))
        assert res_bak == {"reminders_sent": 0, "backups_run": 1}
        assert len(db.list_backups(settings.backup_dir)) == 1
        assert mock_bot.send_document.await_count == 1

        # User pauses reminder via preference -> next day at 23:00 should NOT fire
        db.set_reminder_settings(USER_ID, USER_ID, enabled=False)
        res_next_day = await scheduler.tick(datetime(2026, 12, 23, 23, 0, tzinfo=DHAKA))
        assert res_next_day == {"reminders_sent": 0, "backups_run": 0}

        # User re-enables at 22:15 -> fires at 22:15 on Dec 23
        db.set_reminder_settings(USER_ID, USER_ID, enabled=True, reminder_time="22:15")
        res_custom = await scheduler.tick(datetime(2026, 12, 23, 22, 15, tzinfo=DHAKA))
        assert res_custom == {"reminders_sent": 1, "backups_run": 0}
        assert mock_bot.send_message.await_count == 2
    finally:
        await parser.aclose()
        db.close()
