"""Unit tests for deterministic monospace table & Telegram HTML formatters."""

from __future__ import annotations

from finance_bot.formatter import (
    format_balances_table,
    format_debts_table,
    format_number,
    format_summary_report,
    render_table,
    split_telegram_html,
)
from finance_bot.models import CategorySummaryRow, DebtSummaryRow, PeriodSummary, WalletBalance, to_minor_units


def test_format_number_handles_whole_and_fractional() -> None:
    assert format_number(to_minor_units(10)) == "10"
    assert format_number(to_minor_units(12500)) == "12,500"
    assert format_number(to_minor_units("10.50")) == "10.50"
    assert format_number(-to_minor_units(250)) == "-250"
    assert format_number(to_minor_units(250), signed=True) == "+250"


def test_render_table_alignment_and_footer() -> None:
    tbl = render_table(
        ["Wallet", "BDT"],
        [["Cash", "1,000"], ["bKash", "500"]],
        alignments=["l", "r"],
        footer=["Total", "1,500"],
    )
    lines = tbl.splitlines()
    assert len(lines) == 6
    assert "Cash" in lines[2] and "1,000" in lines[2]
    assert "Total" in lines[5] and "1,500" in lines[5]


def test_balances_and_debts_and_summary_html_escaping() -> None:
    wallets = [
        WalletBalance(id=1, name="cash", display_name="Cash", initial_balance_minor=0, balance_minor=to_minor_units(1500)),
        WalletBalance(id=2, name="bkash", display_name="bKash", initial_balance_minor=0, balance_minor=to_minor_units(500)),
    ]
    bal_html = format_balances_table(wallets, "BDT")
    assert "<pre>" in bal_html and "2,000" in bal_html

    debt_rows = [
        DebtSummaryRow(
            counterparty="Rahim & Co",
            i_owe_minor=to_minor_units(300),
            owed_to_me_minor=0,
            net_minor=-to_minor_units(300),
            entry_count=2,
        )
    ]
    debt_html = format_debts_table(debt_rows, direction="owed_by_me", currency="BDT")
    assert "Rahim &amp; Co" in debt_html
    assert "300" in debt_html

    summary = PeriodSummary(
        period_label="December 2026",
        date_from="2026-12-01",
        date_to="2026-12-22",
        total_income_minor=to_minor_units(5000),
        total_expense_minor=to_minor_units(1000),
        net_minor=to_minor_units(4000),
        expense_by_category=[CategorySummaryRow(category="Food", total_minor=to_minor_units(1000), count=4)],
        income_by_category=[CategorySummaryRow(category="Salary", total_minor=to_minor_units(5000), count=1)],
        transaction_count=5,
    )
    sum_html = format_summary_report(summary, "BDT")
    assert "100%" in sum_html
    assert "+4,000" in sum_html


def test_split_telegram_html_keeps_pre_balanced() -> None:
    body = "\n".join(f"row {i:03d}  1,000" for i in range(100))
    html = f"<b>Report</b>\n<pre>{body}</pre>"
    chunks = split_telegram_html(html, max_len=400)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 410
        assert chunk.count("<pre>") == chunk.count("</pre>")
