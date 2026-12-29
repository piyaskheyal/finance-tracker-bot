"""End-to-end tests of FinanceService (NL -> mocked Ollama -> SQLite -> formatted tables)."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from finance_bot.bot import (
    build_batch_keyboard,
    build_category_keyboard,
    build_entry_keyboard,
    build_wallet_keyboard,
)
from finance_bot.db import FinanceDB
from finance_bot.parser import OllamaParser
from finance_bot.service import FinanceService

USER_ID = 4242


def _ollama_ok(payload: dict) -> httpx.Response:
    return httpx.Response(200, json={"message": {"content": json.dumps(payload)}})


@respx.mock
async def test_full_natural_language_lifecycle() -> None:
    db = FinanceDB(":memory:", default_currency="BDT", default_wallet="cash", timezone="Asia/Dhaka")
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b")
    service = FinanceService(db, parser)

    respx.post("http://ollama.local:11434/api/chat").mock(
        side_effect=[
            # 1. "set cash balance 5000"
            _ollama_ok({"intent": "set_balance", "balance_update": {"wallet": "cash", "amount": 5000}}),
            # 2. "rickshaw 10tk and Food order 100tk bkash"
            _ollama_ok(
                {
                    "intent": "log",
                    "entries": [
                        {"kind": "expense", "amount": 10, "category": "Transport", "description": "rickshaw", "wallet": None},
                        {"kind": "expense", "amount": 100, "category": "Food", "description": "Food order", "wallet": "bkash"},
                    ],
                }
            ),
            # 3. "owe Rahim 500 for dinner"
            _ollama_ok(
                {
                    "intent": "log",
                    "entries": [
                        {
                            "kind": "borrow",
                            "amount": 500,
                            "category": "Debt",
                            "description": "dinner",
                            "wallet": None,
                            "affects_wallet": False,
                            "counterparty": "Rahim",
                        }
                    ],
                }
            ),
            # 4. "paid Rahim 200 back"
            _ollama_ok(
                {
                    "intent": "log",
                    "entries": [
                        {
                            "kind": "repay",
                            "amount": 200,
                            "category": "Debt",
                            "description": "partial repay",
                            "wallet": "cash",
                            "affects_wallet": True,
                            "counterparty": "Rahim",
                        }
                    ],
                }
            ),
            # 5. "how much I owe money"
            _ollama_ok(
                {
                    "intent": "query",
                    "query": {"query_type": "debts_owed_by_me", "period": "all"},
                }
            ),
            # 6. "show food expenses this month"
            _ollama_ok(
                {
                    "intent": "query",
                    "query": {
                        "query_type": "transactions",
                        "period": "this_month",
                        "category": "Food",
                        "kind": "expense",
                    },
                }
            ),
        ]
    )

    try:
        r1 = await service.handle_natural_language(USER_ID, "set cash balance 5000")
        assert "5,000 BDT" in r1.html

        r2 = await service.handle_natural_language(USER_ID, "rickshaw 10tk and Food order 100tk bkash")
        assert len(r2.logged_txs) == 2
        assert "Logged 2 entries" in r2.html
        assert "<pre>" in r2.html

        r3 = await service.handle_natural_language(USER_ID, "owe Rahim 500 for dinner")
        assert len(r3.logged_txs) == 1
        assert "None (IOU only)" in r3.html

        r4 = await service.handle_natural_language(USER_ID, "paid Rahim 200 back")
        assert len(r4.logged_txs) == 1

        # Ask "how much I owe money" -> deterministic math says 500 - 200 = 300!
        r5 = await service.handle_natural_language(USER_ID, "how much I owe money")
        assert "Money You Owe" in r5.html
        assert "Rahim" in r5.html
        assert "300" in r5.html

        # Ask for food table
        r6 = await service.handle_natural_language(USER_ID, "show food expenses this month")
        assert "Food order" in r6.html
        assert "-100" in r6.html

        # Inline edit description on rickshaw entry (#1)
        rickshaw_id = r2.logged_txs[0].id
        ok_desc, desc_html = service.update_entry_description(USER_ID, rickshaw_id, "RUET to aunt's home")
        assert ok_desc is True
        assert "Description:</b> RUET to aunt&#x27;s home" in desc_html

        # Inline edit amount on rickshaw entry (#1) from 10 -> 25
        ok, edit_html = service.update_entry_amount(USER_ID, rickshaw_id, "25tk")
        assert ok is True
        assert "25 BDT" in edit_html
        # Cash balance: 5000 - 25 (rickshaw) - 200 (repay Rahim) = 4,775
        bal_html = service.get_balances_html(USER_ID)
        assert "4,775" in bal_html

        # Undo latest (the 200 repayment) -> I owe Rahim 500 again, Cash goes back to 4,975
        undone_tx, undo_html = service.undo_latest(USER_ID)
        assert undone_tx is not None
        assert "Undone" in undo_html
        assert "500" in service.get_debts_html(USER_ID, direction="owed_by_me")
        assert "4,975" in service.get_balances_html(USER_ID)
    finally:
        await parser.aclose()
        db.close()


def test_inline_keyboards_build_expected_callbacks() -> None:
    kb = build_entry_keyboard(7)
    callbacks = [btn.callback_data for row in kb.inline_keyboard for btn in row]
    assert callbacks == ["catmenu:7", "walmenu:7", "amtprompt:7", "descprompt:7", "undo:7"]

    cat_kb = build_category_keyboard(7, "expense")
    cat_cbs = [btn.callback_data for row in cat_kb.inline_keyboard for btn in row]
    assert "setcat:7:Food" in cat_cbs
    assert "setcat:7:Transport" in cat_cbs
    assert cat_cbs[-1] == "menu:7"

    wal_kb = build_wallet_keyboard(7, [("cash", "Cash"), ("bkash", "bKash")], allow_iou=True)
    wal_cbs = [btn.callback_data for row in wal_kb.inline_keyboard for btn in row]
    assert "setwal:7:bkash" in wal_cbs
    assert "setiou:7" in wal_cbs
    assert wal_cbs[-1] == "menu:7"


def test_flip_debt_direction_updates_debt_summary_and_wallet_balance() -> None:
    db = FinanceDB(":memory:", default_currency="BDT", default_wallet="cash", timezone="Asia/Dhaka")
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b")
    service = FinanceService(db, parser)
    try:
        db.set_wallet_balance(USER_ID, "bkash", 100000)  # 1,000 BDT
        tx = db.add_transaction(
            USER_ID,
            kind="borrow",
            amount_minor=5500,
            counterparty="Shohan",
            wallet_name="bkash",
            affects_wallet=True,
            description="Test",
        )
        # Borrow added 55 -> bKash = 1,055; I owe Shohan 55
        assert {w.name: w.balance_minor for w in db.get_wallet_balances(USER_ID)}["bkash"] == 105500
        assert len(db.get_debt_summary(USER_ID, direction="owed_by_me")) == 1

        # Flip to lend -> bKash becomes 945; Shohan owes me 55
        flipped = service.flip_entry_direction(USER_ID, tx.id)
        assert flipped is not None
        updated_tx, html = flipped
        assert updated_tx.kind == "lend"
        assert "Lent / Owed To Me" in html
        assert {w.name: w.balance_minor for w in db.get_wallet_balances(USER_ID)}["bkash"] == 94500
        assert len(db.get_debt_summary(USER_ID, direction="owed_by_me")) == 0
        owed_to_me = db.get_debt_summary(USER_ID, direction="owed_to_me")
        assert len(owed_to_me) == 1 and owed_to_me[0].owed_to_me_minor == 5500

        # Keyboard includes flipdir button for debt kinds only
        kb_debt = build_entry_keyboard(tx.id, kind="lend")
        debt_cbs = [btn.callback_data for row in kb_debt.inline_keyboard for btn in row]
        assert f"flipdir:{tx.id}" in debt_cbs

        kb_exp = build_entry_keyboard(tx.id, kind="expense")
        exp_cbs = [btn.callback_data for row in kb_exp.inline_keyboard for btn in row]
        assert f"flipdir:{tx.id}" not in exp_cbs
    finally:
        db.close()


def test_debt_card_displays_live_person_debt_balance_and_settled_state() -> None:
    db = FinanceDB(":memory:", default_currency="BDT", default_wallet="cash", timezone="Asia/Dhaka")
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b")
    service = FinanceService(db, parser)
    try:
        # Ensure exact-name lookup doesn't mix "Tanvir Siam" with "Siam"
        db.add_transaction(USER_ID, kind="borrow", amount_minor=480000, counterparty="Tanvir Siam", affects_wallet=False)

        tx1 = db.add_transaction(USER_ID, kind="borrow", amount_minor=5500, counterparty="Shohan", affects_wallet=False)
        card1 = service.render_entry_html(USER_ID, tx1.id)
        assert card1 is not None
        assert "<b>Debt Bal:</b> You owe Shohan 55 BDT" in card1

        # Lending 55 to Shohan nets out the earlier borrow 55 -> Settled (0 BDT)
        tx2 = db.add_transaction(USER_ID, kind="lend", amount_minor=5500, counterparty="Shohan", wallet_name="bkash")
        card2 = service.render_entry_html(USER_ID, tx2.id)
        assert card2 is not None
        assert "<b>Debt Bal:</b> Settled (0 BDT)" in card2

        # Undo the old borrow -> Shohan now owes you 55 BDT
        db.soft_delete_transaction(USER_ID, tx1.id)
        card2_after = service.render_entry_html(USER_ID, tx2.id)
        assert card2_after is not None
        assert "<b>Debt Bal:</b> Shohan owes you 55 BDT" in card2_after

        # Verify exact counterparty match (Siam != Tanvir Siam)
        assert db.get_person_net_debt_minor(USER_ID, "Siam") == 0
        assert db.get_person_net_debt_minor(USER_ID, "Tanvir Siam") == -480000
    finally:
        db.close()


def test_set_wallet_balance_returns_previous_and_undo_metadata() -> None:
    from finance_bot.bot import build_balance_undo_keyboard

    db = FinanceDB(":memory:", default_currency="BDT", default_wallet="cash", timezone="Asia/Dhaka")
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b")
    service = FinanceService(db, parser)
    try:
        db.set_wallet_balance(USER_ID, "bkash", 36000)  # 360 BDT
        resp = service.set_wallet_balance_with_undo(USER_ID, "bkash", 140000)  # 1,400 BDT
        assert "360 BDT" in resp.html
        assert "1,400 BDT" in resp.html
        assert resp.balance_undo == ("bkash", 36000)

        kb = build_balance_undo_keyboard("bkash", 36000, "BDT")
        btn = kb.inline_keyboard[0][0]
        assert btn.callback_data == "undobal:bkash:36000"
        assert "360 BDT" in btn.text
    finally:
        db.close()


def test_record_command_returns_detailed_table_totals_and_full_notes() -> None:
    db = FinanceDB(":memory:", default_currency="BDT", default_wallet="cash", timezone="Asia/Dhaka")
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b")
    service = FinanceService(db, parser)
    try:
        db.add_transaction(
            USER_ID,
            kind="expense",
            amount_minor=6000,
            category="Transport",
            description="Rickshaw fare from RUET to aunt's home",
            wallet_name="cash",
            occurred_at="2026-12-25",
        )
        db.add_transaction(
            USER_ID,
            kind="income",
            amount_minor=140000,
            category="Other",
            description="Added balance",
            wallet_name="bkash",
            occurred_at="2026-12-25",
        )
        db.add_transaction(
            USER_ID,
            kind="expense",
            amount_minor=10000,
            category="Food",
            description="Vegetables",
            wallet_name="cash",
            occurred_at="2026-12-26",
        )

        # Specific date 2026-12-25 includes both Dec 25 rows, excludes Dec 26, shows Net & Full Descriptions
        html_day = service.get_records_html(USER_ID, "25 dec 2026")
        assert "Record — 25 Dec 2026" in html_day
        assert "Added balance" in html_day
        assert "Vegetables" not in html_day
        assert "Income: <b>+1,400 BDT</b>" in html_day
        assert "Expense: <b>-60 BDT</b>" in html_day
        assert "Net: <b>+1,340 BDT</b>" in html_day
        assert "Full Descriptions:" in html_day
        assert "Rickshaw fare from RUET to aunt&#x27;s home" in html_day

        # Whole month 2026-12 includes all 3 rows
        html_month = service.get_records_html(USER_ID, "2026-12")
        assert "(3 rows)" in html_month
        assert "Vegetables" in html_month

        # Invalid date returns helpful usage error
        html_err = service.get_records_html(USER_ID, "banana")
        assert "Unrecognized date/period" in html_err
    finally:
        db.close()


def test_person_title_case_edit_rename_and_person_log_png() -> None:
    import io
    from PIL import Image

    db = FinanceDB(":memory:", default_currency="BDT", default_wallet="cash", timezone="Asia/Dhaka")
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b")
    service = FinanceService(db, parser)
    try:
        # Lowercase names saved as Title Case
        tx1 = db.add_transaction(
            USER_ID,
            kind="borrow",
            amount_minor=480000,
            counterparty="tanvir siam",
            description="Rent split",
            affects_wallet=False,
            occurred_at="2026-12-20",
        )
        assert tx1.counterparty == "Tanvir Siam"

        tx2 = db.add_transaction(
            USER_ID,
            kind="repay",
            amount_minor=10000,
            counterparty="tanvir",
            description="Food",
            wallet_name="bkash",
            occurred_at="2026-12-29",
        )
        assert tx2.counterparty == "Tanvir"

        # Debt keyboard has Edit Person (not Edit Category)
        kb_debt = build_entry_keyboard(tx2.id, kind="repay")
        cbs = [btn.callback_data for row in kb_debt.inline_keyboard for btn in row]
        assert f"personprompt:{tx2.id}" in cbs
        assert f"catmenu:{tx2.id}" not in cbs

        # Bulk rename/merge "tanvir" -> "Tanvir Siam"
        rename_html = service.rename_person_html(USER_ID, "tanvir", "tanvir siam")
        assert "Updated <b>1</b> entry" in rename_html
        assert "Tanvir Siam" in rename_html
        assert "4,700 BDT" in rename_html

        # Single-entry Edit Person & Edit Amount
        ok_p, p_html = service.update_entry_person(USER_ID, tx2.id, "shohan")
        assert ok_p is True and "Shohan" in p_html
        ok_p2, _ = service.update_entry_person(USER_ID, tx2.id, "tanvir siam")
        assert ok_p2 is True
        ok_a, a_html = service.update_entry_amount(USER_ID, tx2.id, "200")
        assert ok_a is True and "4,600 BDT" in a_html

        # /person tanvir -> resolves to Tanvir Siam, includes Food & Rent split, returns valid PNG
        plog = service.get_person_log_response(USER_ID, "tanvir")
        assert len(plog.images) == 1
        assert "Tanvir Siam" in plog.html
        assert "Food" in plog.html
        assert "Rent split" in plog.html
        with Image.open(io.BytesIO(plog.images[0][1])) as im:
            assert im.format == "PNG"
            assert im.size[0] >= 700
    finally:
        db.close()
