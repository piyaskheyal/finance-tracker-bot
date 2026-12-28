"""Unit and integration tests for detailed CSV datasheet export."""

from __future__ import annotations

import csv
import io
from decimal import Decimal

from finance_bot.db import FinanceDB
from finance_bot.exporter import CSV_HEADERS
from finance_bot.models import to_minor_units
from finance_bot.parser import OllamaParser
from finance_bot.service import FinanceService

USER_ID = 9001


def _parse_csv(content_bytes: bytes) -> list[dict[str, str]]:
    assert content_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel/Sheets
    text = content_bytes.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    assert tuple(reader.fieldnames or ()) == CSV_HEADERS
    return list(reader)


def test_csv_export_all_columns_signed_math_and_excludes_undone() -> None:
    db = FinanceDB(":memory:", default_currency="BDT", default_wallet="cash", timezone="Asia/Dhaka")
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b")
    service = FinanceService(db, parser)
    try:
        # 1. Income (+1400)
        db.add_transaction(
            USER_ID,
            kind="income",
            amount_minor=to_minor_units(1400),
            category="Other",
            description="Added balance",
            wallet_name="bkash",
            occurred_at="2026-12-20",
            raw_text="add balance 1400tk bkash",
        )
        # 2. Expense (-60.50)
        db.add_transaction(
            USER_ID,
            kind="expense",
            amount_minor=to_minor_units("60.50"),
            category="Transport",
            description="Rickshaw, RUET to aunt's home",
            wallet_name="cash",
            occurred_at="2026-12-22",
            raw_text="rickshaw 60.50 cash",
        )
        # 3. Transfer (0 net across wallets)
        db.add_transaction(
            USER_ID,
            kind="transfer",
            amount_minor=to_minor_units(500),
            wallet_name="bkash",
            to_wallet_name="cash",
            description="bKash to Cash",
            occurred_at="2026-12-23",
            raw_text="moved 500 from bkash to cash",
        )
        # 4. Borrow IOU (affects_wallet=False -> signed_amount = 0.00)
        db.add_transaction(
            USER_ID,
            kind="borrow",
            amount_minor=to_minor_units(300),
            counterparty="Rahim",
            description="Dinner",
            affects_wallet=False,
            occurred_at="2026-12-24",
            raw_text="I owe Rahim 300 for dinner",
        )
        # 5. Lend via bKash (-55.00)
        db.add_transaction(
            USER_ID,
            kind="lend",
            amount_minor=to_minor_units(55),
            counterparty="Shohan",
            description="Washing",
            wallet_name="bkash",
            affects_wallet=True,
            occurred_at="2026-12-25",
            raw_text="I lend shohan 55tk bkash for washing",
        )
        # 6. Undone transaction -> must NOT appear in CSV
        undone = db.add_transaction(
            USER_ID,
            kind="expense",
            amount_minor=to_minor_units(999),
            category="Food",
            description="Should be excluded",
            occurred_at="2026-12-25",
        )
        db.soft_delete_transaction(USER_ID, undone.id)

        export, err = service.export_csv(USER_ID, None)  # defaults to "all"
        assert err is None
        assert export is not None
        assert export.row_count == 5
        assert export.filename.startswith("finance_all_") and export.filename.endswith(".csv")
        assert "Rows: <b>5</b>" in export.caption_html
        assert "Income: <b>+1,400 BDT</b>" in export.caption_html
        assert "Expense: <b>-60.50 BDT</b>" in export.caption_html
        assert "Transfers: 1" in export.caption_html
        assert "Debts: 2" in export.caption_html

        rows = _parse_csv(export.content_bytes)
        assert len(rows) == 5
        # Chronological order (oldest -> newest)
        assert [r["date"] for r in rows] == [
            "2026-12-20",
            "2026-12-22",
            "2026-12-23",
            "2026-12-24",
            "2026-12-25",
        ]

        # Verify commas/quotes in description, IOU fields, transfer to_wallet, raw_text
        assert rows[1]["description"] == "Rickshaw, RUET to aunt's home"
        assert rows[1]["raw_text"] == "rickshaw 60.50 cash"
        assert rows[2]["wallet"] == "bKash" and rows[2]["to_wallet"] == "Cash"
        assert rows[2]["signed_amount"] == "0.00"
        assert rows[3]["affects_wallet"] == "no" and rows[3]["wallet"] == "" and rows[3]["signed_amount"] == "0.00"
        assert rows[4]["counterparty"] == "Shohan" and rows[4]["signed_amount"] == "-55.00"

        # SUM(signed_amount) in CSV must match exact total wallet balance across all wallets!
        csv_net_sum = sum(Decimal(r["signed_amount"]) for r in rows)
        db_wallet_sum = sum(w.balance for w in db.get_wallet_balances(USER_ID))
        assert csv_net_sum == db_wallet_sum == Decimal("1284.50")
    finally:
        db.close()


def test_csv_export_scopes_specific_date_month_empty_and_invalid() -> None:
    db = FinanceDB(":memory:", default_currency="BDT", default_wallet="cash", timezone="Asia/Dhaka")
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b")
    service = FinanceService(db, parser)
    try:
        db.add_transaction(USER_ID, kind="expense", amount_minor=to_minor_units(100), description="Nov coffee", occurred_at="2026-11-15")
        db.add_transaction(USER_ID, kind="expense", amount_minor=to_minor_units(200), description="Dec pasta", occurred_at="2026-12-25")

        # Specific date
        exp_day, err = service.export_csv(USER_ID, "25 dec 2026")
        assert err is None and exp_day is not None
        assert exp_day.filename == "finance_2026-12-25.csv"
        rows = _parse_csv(exp_day.content_bytes)
        assert len(rows) == 1 and rows[0]["description"] == "Dec pasta"

        # Specific month
        exp_nov, err = service.export_csv(USER_ID, "2026-11")
        assert err is None and exp_nov is not None
        assert exp_nov.filename == "finance_2026-11-01_to_2026-11-30.csv"
        rows_nov = _parse_csv(exp_nov.content_bytes)
        assert len(rows_nov) == 1 and rows_nov[0]["description"] == "Nov coffee"

        # Empty range
        exp_empty, err_empty = service.export_csv(USER_ID, "2025-01-01")
        assert exp_empty is None
        assert err_empty is not None and "No transactions found" in err_empty

        # Invalid scope
        exp_bad, err_bad = service.export_csv(USER_ID, "not-a-valid-date")
        assert exp_bad is None
        assert err_bad is not None and "Unrecognized date/period" in err_bad
    finally:
        db.close()
