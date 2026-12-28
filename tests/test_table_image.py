"""Tests for Pillow dark-mode PNG table rendering and pagination."""

from __future__ import annotations

import io

from PIL import Image

from finance_bot.db import FinanceDB
from finance_bot.models import to_minor_units
from finance_bot.parser import OllamaParser
from finance_bot.service import FinanceService
from finance_bot.table_image import MAX_ROWS_PER_PAGE, render_transactions_images

USER_ID = 5555


def _assert_valid_png(data: bytes, *, min_w: int = 400, min_h: int = 120) -> tuple[int, int]:
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(io.BytesIO(data)) as im:
        assert im.format == "PNG"
        w, h = im.size
        assert w >= min_w
        assert h >= min_h
        return w, h


def test_png_rendering_for_balances_summary_debts_and_records() -> None:
    db = FinanceDB(":memory:", default_currency="BDT", default_wallet="cash", timezone="Asia/Dhaka")
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b")
    service = FinanceService(db, parser)
    try:
        db.set_wallet_balance(USER_ID, "cash", to_minor_units(5000))
        db.add_transaction(
            USER_ID,
            kind="expense",
            amount_minor=to_minor_units(60),
            category="Transport",
            description="Rickshaw (RUET to aunt's home)",
            wallet_name="cash",
            occurred_at="2026-12-28",
        )
        db.add_transaction(
            USER_ID,
            kind="income",
            amount_minor=to_minor_units(1400),
            category="Other",
            description="Added balance",
            wallet_name="bkash",
            occurred_at="2026-12-28",
        )
        db.add_transaction(
            USER_ID,
            kind="lend",
            amount_minor=to_minor_units(55),
            counterparty="Shohan",
            description="Washing",
            wallet_name="bkash",
            occurred_at="2026-12-28",
        )
        db.add_transaction(
            USER_ID,
            kind="borrow",
            amount_minor=to_minor_units(4800),
            counterparty="Tanvir Siam",
            description="Rent split",
            affects_wallet=False,
            occurred_at="2026-12-28",
        )

        # 1. Balances PNG
        bal = service.get_balances_response(USER_ID)
        assert len(bal.images) == 1
        _assert_valid_png(bal.images[0][1])

        # 2. Summary PNG
        summ = service.get_summary_response(USER_ID, "all")
        assert len(summ.images) == 1
        _assert_valid_png(summ.images[0][1])

        # 3. Record PNG
        rec = service.get_records_response(USER_ID, "2026-12-28")
        assert len(rec.images) == 1
        _assert_valid_png(rec.images[0][1], min_w=700)

        # 4. Debts PNG (all, owed_by_me, owed_to_me)
        for direction in ("all", "owed_by_me", "owed_to_me"):
            dresp = service.get_debts_response(USER_ID, direction=direction)  # type: ignore[arg-type]
            assert len(dresp.images) == 1
            _assert_valid_png(dresp.images[0][1])
    finally:
        db.close()


def test_transactions_png_paginates_large_tables() -> None:
    db = FinanceDB(":memory:", default_currency="BDT", default_wallet="cash", timezone="Asia/Dhaka")
    try:
        total_rows = MAX_ROWS_PER_PAGE + 5
        for i in range(total_rows):
            db.add_transaction(
                USER_ID,
                kind="expense",
                amount_minor=to_minor_units(10 + i),
                category="Food",
                description=f"Meal #{i + 1}",
                occurred_at="2026-12-28",
            )
        txs = db.query_transactions(USER_ID, limit=None)
        pages = render_transactions_images(txs, title="Big Record", currency="BDT")
        assert len(pages) == 2
        for fname, data in pages:
            assert fname.endswith(".png")
            _assert_valid_png(data, min_w=700)
    finally:
        db.close()


def test_summary_includes_period_debts_even_without_expenses() -> None:
    db = FinanceDB(":memory:", default_currency="BDT", default_wallet="cash", timezone="Asia/Dhaka")
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b")
    service = FinanceService(db, parser)
    try:
        # Only a debt entry today (no expenses or income)
        db.add_transaction(
            USER_ID,
            kind="lend",
            amount_minor=to_minor_units(55),
            counterparty="Shohan",
            description="Washing",
            wallet_name="bkash",
        )
        resp = service.get_summary_response(USER_ID, "today")
        assert len(resp.images) == 1
        _assert_valid_png(resp.images[0][1])
        assert "Lent (Shohan)" in resp.html
        assert resp.caption is not None and "Lent: <b>55 BDT</b>" in resp.caption
    finally:
        db.close()
