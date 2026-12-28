"""Unit tests for the SQLite ledger and deterministic math engine."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from finance_bot.db import FinanceDB, resolve_period
from finance_bot.models import to_minor_units

USER_ID = 1001


@pytest.fixture()
def db() -> FinanceDB:
    database = FinanceDB(":memory:", default_currency="BDT", default_wallet="cash", timezone="Asia/Dhaka")
    yield database
    database.close()


def test_default_wallets_and_custom_wallet(db: FinanceDB) -> None:
    balances = db.get_wallet_balances(USER_ID)
    names = [w.name for w in balances]
    assert names == ["cash", "bkash", "nagad", "bank"]
    assert all(w.balance_minor == 0 for w in balances)

    rocket = db.add_wallet(USER_ID, "Rocket", initial_balance_minor=to_minor_units(500))
    assert rocket.name == "rocket"
    assert rocket.display_name == "Rocket"
    assert rocket.balance == Decimal("500.00")

    with pytest.raises(ValueError, match="already exists"):
        db.add_wallet(USER_ID, "rocket")


def test_wallet_balances_income_expense_transfer_and_exact_decimals(db: FinanceDB) -> None:
    db.set_wallet_balance(USER_ID, "bank", to_minor_units(10000))
    db.set_wallet_balance(USER_ID, "cash", to_minor_units(500))

    # Expense with decimals (no float drift)
    db.add_transaction(USER_ID, kind="expense", amount_minor=to_minor_units("10.50"), category="Transport", description="rickshaw")
    db.add_transaction(USER_ID, kind="expense", amount_minor=to_minor_units("20.25"), category="Food", description="cha")
    # Transfer from bank to bKash (using alias b-kash)
    db.add_transaction(
        USER_ID,
        kind="transfer",
        amount_minor=to_minor_units(2500),
        wallet_name="bank",
        to_wallet_name="b-kash",
        description="bank to bkash",
    )
    # Expense from bKash
    db.add_transaction(
        USER_ID,
        kind="expense",
        amount_minor=to_minor_units(100),
        category="Food",
        description="Food order",
        wallet_name="bkash",
    )
    # Income to Nagad (alias nogod)
    db.add_transaction(
        USER_ID,
        kind="income",
        amount_minor=to_minor_units(1200),
        category="Freelance",
        description="logo gig",
        wallet_name="nogod",
    )

    bal_map = {w.name: w.balance for w in db.get_wallet_balances(USER_ID)}
    assert bal_map["cash"] == Decimal("469.25")
    assert bal_map["bank"] == Decimal("7500.00")
    assert bal_map["bkash"] == Decimal("2400.00")
    assert bal_map["nagad"] == Decimal("1200.00")

    # Summary excludes transfers so totals are never double-counted
    summary = db.get_period_summary(USER_ID, period_label="All Time")
    assert summary.total_income_minor == to_minor_units(1200)
    assert summary.total_expense_minor == to_minor_units("130.75")
    assert summary.net_minor == to_minor_units("1069.25")
    assert summary.transaction_count == 4


def test_debts_both_directions_settlements_and_iou(db: FinanceDB) -> None:
    db.set_wallet_balance(USER_ID, "cash", to_minor_units(2000))
    db.set_wallet_balance(USER_ID, "bkash", to_minor_units(3000))

    # Pure IOU: owe Rahim 500 for dinner (does NOT add phantom cash to wallet)
    db.add_transaction(
        USER_ID,
        kind="borrow",
        amount_minor=to_minor_units(500),
        counterparty="Rahim",
        description="dinner",
        affects_wallet=False,
    )
    # Borrowed 300 cash from rahim (case-insensitive merge, DOES add to cash)
    db.add_transaction(
        USER_ID,
        kind="borrow",
        amount_minor=to_minor_units(300),
        counterparty="rahim",
        wallet_name="cash",
        affects_wallet=True,
    )
    # Repaid 200 to Rahim from cash -> I still owe Rahim 600
    db.add_transaction(
        USER_ID,
        kind="repay",
        amount_minor=to_minor_units(200),
        counterparty="Rahim",
        wallet_name="cash",
    )
    # Lent 1000 to Karim via bkash
    db.add_transaction(
        USER_ID,
        kind="lend",
        amount_minor=to_minor_units(1000),
        counterparty="Karim",
        wallet_name="bkash",
    )
    # Karim paid back 400 via bkash -> Karim owes me 600
    db.add_transaction(
        USER_ID,
        kind="collect",
        amount_minor=to_minor_units(400),
        counterparty="Karim",
        wallet_name="bkash",
    )
    # Lent 250 to Sami and Sami returned 250 -> settled!
    db.add_transaction(USER_ID, kind="lend", amount_minor=to_minor_units(250), counterparty="Sami", wallet_name="cash")
    db.add_transaction(USER_ID, kind="collect", amount_minor=to_minor_units(250), counterparty="Sami", wallet_name="cash")

    bal_map = {w.name: w.balance for w in db.get_wallet_balances(USER_ID)}
    # Cash: 2000 + 300 (borrow) - 200 (repay) - 250 (lend Sami) + 250 (collect Sami) = 2100
    assert bal_map["cash"] == Decimal("2100.00")
    # bKash: 3000 - 1000 (lend Karim) + 400 (collect Karim) = 2400
    assert bal_map["bkash"] == Decimal("2400.00")

    owed_by_me = db.get_debt_summary(USER_ID, direction="owed_by_me")
    assert len(owed_by_me) == 1
    assert owed_by_me[0].counterparty.lower() == "rahim"
    assert owed_by_me[0].i_owe == Decimal("600.00")

    owed_to_me = db.get_debt_summary(USER_ID, direction="owed_to_me")
    assert len(owed_to_me) == 1
    assert owed_to_me[0].counterparty == "Karim"
    assert owed_to_me[0].owed_to_me == Decimal("600.00")

    all_debts = db.get_debt_summary(USER_ID, direction="all")
    assert len(all_debts) == 2  # Sami is settled and excluded


def test_undo_restore_and_edit_recalculate_balances(db: FinanceDB) -> None:
    db.set_wallet_balance(USER_ID, "cash", to_minor_units(1000))
    db.set_wallet_balance(USER_ID, "bkash", to_minor_units(1000))

    tx = db.add_transaction(
        USER_ID,
        kind="expense",
        amount_minor=to_minor_units(100),
        category="Other",
        description="burger",
        wallet_name="cash",
    )
    assert {w.name: w.balance for w in db.get_wallet_balances(USER_ID)}["cash"] == Decimal("900.00")

    # Edit wallet cash -> bkash, category -> Food, amount -> 150
    updated = db.update_transaction(
        USER_ID,
        tx.id,
        wallet_name="bkash",
        category="Food",
        amount_minor=to_minor_units(150),
    )
    assert updated is not None
    assert updated.category == "Food"
    assert updated.wallet_name == "bkash"
    bal_map = {w.name: w.balance for w in db.get_wallet_balances(USER_ID)}
    assert bal_map["cash"] == Decimal("1000.00")
    assert bal_map["bkash"] == Decimal("850.00")

    # Undo -> restores bKash to 1000
    deleted = db.soft_delete_transaction(USER_ID, tx.id)
    assert deleted is not None and deleted.deleted_at is not None
    assert {w.name: w.balance for w in db.get_wallet_balances(USER_ID)}["bkash"] == Decimal("1000.00")

    # Restore -> deducts 150 from bKash again
    restored = db.restore_transaction(USER_ID, tx.id)
    assert restored is not None and restored.deleted_at is None
    assert {w.name: w.balance for w in db.get_wallet_balances(USER_ID)}["bkash"] == Decimal("850.00")


def test_set_wallet_balance_preserves_existing_ledger(db: FinanceDB) -> None:
    db.add_transaction(USER_ID, kind="expense", amount_minor=to_minor_units(100), description="lunch", wallet_name="cash")
    wb = db.set_wallet_balance(USER_ID, "cash", to_minor_units(5000))
    assert wb.balance == Decimal("5000.00")
    # Subsequent expense subtracts cleanly from 5000
    db.add_transaction(USER_ID, kind="expense", amount_minor=to_minor_units(50), description="tea", wallet_name="cash")
    assert {w.name: w.balance for w in db.get_wallet_balances(USER_ID)}["cash"] == Decimal("4950.00")


def test_resolve_period_ranges() -> None:
    today = date(2026, 12, 22)  # Tuesday
    assert resolve_period("today", today)[:2] == ("2026-12-22", "2026-12-22")
    assert resolve_period("yesterday", today)[:2] == ("2026-12-21", "2026-12-21")
    assert resolve_period("this_week", today)[:2] == ("2026-12-21", "2026-12-22")
    assert resolve_period("this_month", today)[:2] == ("2026-12-01", "2026-12-22")
    assert resolve_period("last_month", today)[:2] == ("2026-11-01", "2026-11-30")
    assert resolve_period("all", today)[:2] == (None, None)


def test_parse_record_scope_named_and_specific_dates() -> None:
    from finance_bot.db import parse_record_scope

    today = date(2026, 12, 28)  # Monday
    assert parse_record_scope(None, today)[:2] == ("2026-12-28", "2026-12-28")
    assert parse_record_scope("day", today)[:2] == ("2026-12-28", "2026-12-28")
    assert parse_record_scope("yesterday", today)[:2] == ("2026-12-27", "2026-12-27")
    assert parse_record_scope("week", today)[:2] == ("2026-12-28", "2026-12-28")
    assert parse_record_scope("month", today)[:2] == ("2026-12-01", "2026-12-28")
    assert parse_record_scope("2026-12-25", today)[:2] == ("2026-12-25", "2026-12-25")
    assert parse_record_scope("25-12-2026", today)[:2] == ("2026-12-25", "2026-12-25")
    assert parse_record_scope("25/12", today)[:2] == ("2026-12-25", "2026-12-25")
    assert parse_record_scope("25 dec", today)[:2] == ("2026-12-25", "2026-12-25")
    assert parse_record_scope("dec 25", today)[:2] == ("2026-12-25", "2026-12-25")
    assert parse_record_scope("2026-11", today)[:2] == ("2026-11-01", "2026-11-30")

    with pytest.raises(ValueError):
        parse_record_scope("not-a-date", today)
