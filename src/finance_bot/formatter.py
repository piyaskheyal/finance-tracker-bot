"""Deterministic Telegram HTML & monospace table formatters."""

from __future__ import annotations

from decimal import Decimal
from html import escape
from typing import Iterable, Optional

from .models import (
    DebtSummaryRow,
    PeriodSummary,
    TransactionRecord,
    WalletBalance,
    from_minor_units,
)

KIND_LABELS: dict[str, str] = {
    "expense": "Expense",
    "income": "Income",
    "transfer": "Transfer",
    "borrow": "Borrowed / I Owe",
    "lend": "Lent / Owed To Me",
    "repay": "Debt Repaid",
    "collect": "Debt Collected",
}

KIND_SHORT: dict[str, str] = {
    "expense": "-",
    "income": "+",
    "transfer": "↔",
    "borrow": "↓",
    "lend": "↑",
    "repay": "↩",
    "collect": "↪",
}


def format_number(minor: int, *, signed: bool = False) -> str:
    """Format integer minor units with thousand separators (omitting .00 for whole amounts)."""
    dec: Decimal = from_minor_units(minor)
    abs_dec = abs(dec)
    if abs_dec == abs_dec.to_integral_value():
        num_str = f"{int(abs_dec):,}"
    else:
        num_str = f"{abs_dec:,.2f}"

    if minor < 0:
        return f"-{num_str}"
    if signed and minor > 0:
        return f"+{num_str}"
    return num_str


def format_amount(
    minor: int,
    currency: str = "BDT",
    *,
    signed: bool = False,
    show_currency: bool = True,
) -> str:
    num = format_number(minor, signed=signed)
    return f"{num} {currency}" if show_currency else num


def truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    if max_len <= 1:
        return text[:max_len]
    return text[: max_len - 1] + "…"


def render_table(
    headers: list[str],
    rows: list[list[str]],
    *,
    alignments: Optional[list[str]] = None,
    footer: Optional[list[str]] = None,
    col_sep: str = "  ",
) -> str:
    """Render a compact monospace ASCII table (raw text; escape before wrapping in <pre>)."""
    num_cols = len(headers)
    aligns = alignments or ["l"] * num_cols
    all_rows = [headers, *rows]
    if footer is not None:
        all_rows.append(footer)

    widths = [0] * num_cols
    for row in all_rows:
        for i in range(num_cols):
            cell = row[i] if i < len(row) else ""
            widths[i] = max(widths[i], len(cell))

    def fmt_row(row: list[str]) -> str:
        parts: list[str] = []
        for i in range(num_cols):
            cell = row[i] if i < len(row) else ""
            if aligns[i] == "r":
                parts.append(cell.rjust(widths[i]))
            else:
                parts.append(cell.ljust(widths[i]))
        return col_sep.join(parts).rstrip()

    rule = "-" * len(fmt_row(["-" * w for w in widths]))
    lines = [fmt_row(headers), rule]
    for r in rows:
        lines.append(fmt_row(r))
    if footer is not None:
        lines.append(rule)
        lines.append(fmt_row(footer))
    return "\n".join(lines)


def pre_block(text: str) -> str:
    return f"<pre>{escape(text)}</pre>"


def _tx_signed_display(tx: TransactionRecord) -> str:
    if tx.kind == "expense":
        return f"-{format_number(tx.amount_minor)}"
    if tx.kind == "income":
        return f"+{format_number(tx.amount_minor)}"
    return format_number(tx.amount_minor)


def format_logged_entry(
    tx: TransactionRecord,
    wallet_balances: dict[int, WalletBalance],
    currency: str = "BDT",
    *,
    header_prefix: str = "Logged",
    debt_net_minor: Optional[int] = None,
) -> str:
    kind_label = KIND_LABELS.get(tx.kind, tx.kind.title())
    lines = [f"<b>{escape(header_prefix)} #{tx.id}</b> ({escape(kind_label)})"]

    if tx.kind == "transfer":
        src = tx.wallet_display or tx.wallet_name or "?"
        dst = tx.to_wallet_display or tx.to_wallet_name or "?"
        lines.append(f"<b>Route:</b> {escape(src)} → {escape(dst)}")
        lines.append(f"<b>Amount:</b> {escape(format_amount(tx.amount_minor, currency))}")
        lines.append(f"<b>Description:</b> {escape(tx.description or '—')}")
        if tx.wallet_id in wallet_balances:
            wb = wallet_balances[tx.wallet_id]
            lines.append(f"<b>{escape(wb.display_name)} Bal:</b> {escape(format_amount(wb.balance_minor, currency))}")
        if tx.to_wallet_id in wallet_balances:
            wb = wallet_balances[tx.to_wallet_id]
            lines.append(f"<b>{escape(wb.display_name)} Bal:</b> {escape(format_amount(wb.balance_minor, currency))}")
    else:
        if tx.counterparty:
            lines.append(f"<b>Person:</b> {escape(tx.counterparty)}")
        lines.append(f"<b>Description:</b> {escape(tx.description or '—')}")
        lines.append(f"<b>Amount:</b> {escape(format_amount(tx.amount_minor, currency))}")
        lines.append(f"<b>Category:</b> {escape(tx.category)}")
        if tx.affects_wallet and tx.wallet_id is not None:
            w_label = tx.wallet_display or tx.wallet_name or "Cash"
            bal_suffix = ""
            if tx.wallet_id in wallet_balances:
                bal_suffix = f" (Bal: {format_amount(wallet_balances[tx.wallet_id].balance_minor, currency)})"
            lines.append(f"<b>Wallet:</b> {escape(w_label + bal_suffix)}")
        else:
            lines.append("<b>Wallet:</b> None (IOU only)")

        if tx.kind in {"borrow", "lend", "repay", "collect"} and tx.counterparty and debt_net_minor is not None:
            if debt_net_minor == 0:
                lines.append(f"<b>Debt Bal:</b> Settled ({escape(format_amount(0, currency))})")
            elif debt_net_minor > 0:
                lines.append(
                    f"<b>Debt Bal:</b> {escape(tx.counterparty)} owes you {escape(format_amount(debt_net_minor, currency))}"
                )
            else:
                lines.append(
                    f"<b>Debt Bal:</b> You owe {escape(tx.counterparty)} {escape(format_amount(-debt_net_minor, currency))}"
                )

    lines.append(f"<b>Date:</b> {escape(tx.occurred_at)}")
    return "\n".join(lines)


def format_logged_batch(
    txs: list[TransactionRecord],
    wallet_balances: dict[int, WalletBalance],
    currency: str = "BDT",
    *,
    debt_net_minor: Optional[int] = None,
) -> str:
    if len(txs) == 1:
        return format_logged_entry(txs[0], wallet_balances, currency, debt_net_minor=debt_net_minor)

    rows: list[list[str]] = []
    total_minor = 0
    for tx in txs:
        total_minor += tx.amount_minor
        item = tx.description or tx.counterparty or tx.kind
        wallet = (
            f"{tx.wallet_display}->{tx.to_wallet_display}"
            if tx.kind == "transfer"
            else (tx.wallet_display if tx.affects_wallet and tx.wallet_display else "IOU")
        )
        rows.append(
            [
                f"#{tx.id}",
                truncate(item, 18),
                truncate(tx.category, 9),
                truncate(wallet, 8),
                _tx_signed_display(tx),
            ]
        )

    table = render_table(
        ["ID", "Description", "Cat", "Wallet", currency],
        rows,
        alignments=["l", "l", "l", "l", "r"],
        footer=["", f"{len(txs)} items", "", "Total", format_number(total_minor)],
    )
    return f"<b>Logged {len(txs)} entries</b>\n{pre_block(table)}"


def format_undone_entry(tx: TransactionRecord, currency: str = "BDT") -> str:
    label = tx.description or tx.counterparty or KIND_LABELS.get(tx.kind, tx.kind)
    return (
        f"<s><b>#{tx.id}</b> {escape(label)} — {escape(format_amount(tx.amount_minor, currency))}</s>\n"
        "<i>Undone. Tap Restore to bring it back.</i>"
    )


def format_transactions_table(
    txs: list[TransactionRecord],
    title: str,
    currency: str = "BDT",
    *,
    include_full_notes: bool = False,
) -> str:
    if not txs:
        return f"<b>{escape(title)}</b>\n<i>No matching transactions found.</i>"

    rows: list[list[str]] = []
    expense_total = 0
    income_total = 0
    transfer_count = 0
    debt_count = 0
    other_total = 0
    long_notes: list[tuple[int, str]] = []

    for tx in txs:
        short_date = tx.occurred_at[5:] if len(tx.occurred_at) >= 10 else tx.occurred_at
        if tx.kind == "transfer":
            label = f"{tx.wallet_display or '?'}->{tx.to_wallet_display or '?'}"
            other_total += tx.amount_minor
            transfer_count += 1
        elif tx.counterparty:
            prefix = KIND_SHORT.get(tx.kind, "")
            note = f" ({tx.description})" if tx.description else ""
            label = f"{prefix}{tx.counterparty}{note}"
            other_total += tx.amount_minor
            debt_count += 1
        else:
            label = tx.description or tx.category
            if tx.kind == "expense":
                expense_total += tx.amount_minor
            elif tx.kind == "income":
                income_total += tx.amount_minor

        if include_full_notes and len(label) > 20:
            long_notes.append((tx.id, label))

        wallet_str = (
            tx.wallet_display
            if tx.affects_wallet and tx.wallet_display
            else "IOU"
        )
        cat_or_kind = tx.category if tx.kind in {"expense", "income"} else tx.kind.title()
        rows.append(
            [
                str(tx.id),
                short_date,
                truncate(label, 20),
                truncate(cat_or_kind, 8),
                truncate(wallet_str, 5),
                _tx_signed_display(tx),
            ]
        )

    footer: Optional[list[str]] = None
    if expense_total > 0 and income_total == 0 and other_total == 0:
        footer = ["", "", f"{len(txs)} rows", "Total", "", f"-{format_number(expense_total)}"]
    elif income_total > 0 and expense_total == 0 and other_total == 0:
        footer = ["", "", f"{len(txs)} rows", "Total", "", f"+{format_number(income_total)}"]

    table = render_table(
        ["#", "Date", "Description", "Cat", "Wal", currency],
        rows,
        alignments=["r", "l", "l", "l", "l", "r"],
        footer=footer,
        col_sep=" ",
    )

    parts = [f"<b>{escape(title)}</b> ({len(txs)} rows)", pre_block(table)]
    totals: list[str] = []
    if income_total > 0:
        totals.append(f"Income: <b>+{escape(format_amount(income_total, currency))}</b>")
    if expense_total > 0:
        totals.append(f"Expense: <b>-{escape(format_amount(expense_total, currency))}</b>")
    if income_total > 0 and expense_total > 0:
        net = income_total - expense_total
        totals.append(f"Net: <b>{escape(format_amount(net, currency, signed=True))}</b>")
    if transfer_count > 0:
        totals.append(f"Transfers: {transfer_count}")
    if debt_count > 0:
        totals.append(f"Debts: {debt_count}")
    if totals:
        parts.append(" | ".join(totals))
    if long_notes:
        note_lines = ["<b>Full Descriptions:</b>"]
        for tx_id, full_label in long_notes:
            note_lines.append(f"• <code>#{tx_id}</code> {escape(full_label)}")
        parts.append("\n".join(note_lines))
    return "\n".join(parts)


def format_balances_table(wallets: list[WalletBalance], currency: str = "BDT") -> str:
    if not wallets:
        return "<b>Wallet Balances</b>\n<i>No wallets found.</i>"

    rows: list[list[str]] = []
    total_minor = 0
    for w in wallets:
        total_minor += w.balance_minor
        rows.append([w.display_name, format_number(w.balance_minor)])

    table = render_table(
        ["Wallet", f"Balance ({currency})"],
        rows,
        alignments=["l", "r"],
        footer=["Total", format_number(total_minor)],
    )
    return f"<b>Wallet Balances</b>\n{pre_block(table)}"


def format_summary_report(summary: PeriodSummary, currency: str = "BDT") -> str:
    header = f"<b>Summary — {escape(summary.period_label)}</b>"
    if summary.transaction_count == 0:
        return f"{header}\n<i>No transactions recorded in this period.</i>"

    overview = render_table(
        ["Metric", currency],
        [
            ["Income", format_number(summary.total_income_minor, signed=True)],
            ["Expense", format_number(-summary.total_expense_minor)],
            ["Net", format_number(summary.net_minor, signed=True)],
        ],
        alignments=["l", "r"],
    )

    parts = [header, pre_block(overview)]

    if summary.expense_by_category:
        exp_rows: list[list[str]] = []
        for row in summary.expense_by_category:
            pct = (
                f"{(row.total_minor * 100.0 / summary.total_expense_minor):.0f}%"
                if summary.total_expense_minor > 0
                else "0%"
            )
            exp_rows.append(
                [truncate(row.category, 14), str(row.count), pct, format_number(row.total_minor)]
            )
        exp_table = render_table(
            ["Expense Cat", "Cnt", "%", currency],
            exp_rows,
            alignments=["l", "r", "r", "r"],
            footer=[
                "Total",
                str(sum(r.count for r in summary.expense_by_category)),
                "100%",
                format_number(summary.total_expense_minor),
            ],
        )
        parts.append(f"<b>Expenses by Category</b>\n{pre_block(exp_table)}")

    if summary.income_by_category:
        inc_rows: list[list[str]] = []
        for row in summary.income_by_category:
            pct = (
                f"{(row.total_minor * 100.0 / summary.total_income_minor):.0f}%"
                if summary.total_income_minor > 0
                else "0%"
            )
            inc_rows.append(
                [truncate(row.category, 14), str(row.count), pct, format_number(row.total_minor)]
            )
        inc_table = render_table(
            ["Income Cat", "Cnt", "%", currency],
            inc_rows,
            alignments=["l", "r", "r", "r"],
            footer=[
                "Total",
                str(sum(r.count for r in summary.income_by_category)),
                "100%",
                format_number(summary.total_income_minor),
            ],
        )
        parts.append(f"<b>Income by Category</b>\n{pre_block(inc_table)}")

    if summary.debt_activity:
        debt_rows: list[list[str]] = []
        for row in summary.debt_activity:
            sign = "-" if row.kind in {"lend", "repay"} else "+"
            debt_rows.append(
                [truncate(row.label, 18), str(row.count), f"{sign}{format_number(row.total_minor)}"]
            )
        debt_table = render_table(
            ["Debt Activity", "Cnt", currency],
            debt_rows,
            alignments=["l", "r", "r"],
        )
        parts.append(f"<b>Debts in Period</b>\n{pre_block(debt_table)}")

    return "\n".join(parts)


def format_debts_table(
    rows: list[DebtSummaryRow],
    *,
    direction: str = "all",
    currency: str = "BDT",
) -> str:
    if direction == "owed_by_me":
        title = "Money You Owe"
        if not rows:
            return f"<b>{title}</b>\nYou don't owe anyone money right now."
        tbl_rows = [[truncate(r.counterparty, 16), str(r.entry_count), format_number(r.i_owe_minor)] for r in rows]
        total = sum(r.i_owe_minor for r in rows)
        table = render_table(
            ["Person", "Logs", f"You Owe ({currency})"],
            tbl_rows,
            alignments=["l", "r", "r"],
            footer=["Total", str(sum(r.entry_count for r in rows)), format_number(total)],
        )
        return f"<b>{title}</b>\n{pre_block(table)}"

    if direction == "owed_to_me":
        title = "Money Owed To You"
        if not rows:
            return f"<b>{title}</b>\nNobody owes you money right now."
        tbl_rows = [[truncate(r.counterparty, 16), str(r.entry_count), format_number(r.owed_to_me_minor)] for r in rows]
        total = sum(r.owed_to_me_minor for r in rows)
        table = render_table(
            ["Person", "Logs", f"Owes You ({currency})"],
            tbl_rows,
            alignments=["l", "r", "r"],
            footer=["Total", str(sum(r.entry_count for r in rows)), format_number(total)],
        )
        return f"<b>{title}</b>\n{pre_block(table)}"

    title = "Debt Summary"
    if not rows:
        return f"<b>{title}</b>\nAll settled — no active debts."

    tbl_rows = []
    total_i_owe = 0
    total_owed_to_me = 0
    for r in rows:
        if r.net_minor < 0:
            status = "You owe"
            amt = r.i_owe_minor
            total_i_owe += amt
        else:
            status = "Owes you"
            amt = r.owed_to_me_minor
            total_owed_to_me += amt
        tbl_rows.append([truncate(r.counterparty, 14), status, format_number(amt)])

    table = render_table(
        ["Person", "Status", currency],
        tbl_rows,
        alignments=["l", "l", "r"],
    )
    net = total_owed_to_me - total_i_owe
    summary_line = (
        f"You owe: <b>{escape(format_amount(total_i_owe, currency))}</b> | "
        f"Owed to you: <b>{escape(format_amount(total_owed_to_me, currency))}</b> | "
        f"Net: <b>{escape(format_amount(net, currency, signed=True))}</b>"
    )
    return f"<b>{title}</b>\n{pre_block(table)}\n{summary_line}"


def split_telegram_html(text: str, max_len: int = 4000) -> list[str]:
    """Split a long Telegram HTML message cleanly without breaking <pre> blocks."""
    if len(text) <= max_len:
        return [text]

    # Simple line-aware split that re-closes and re-opens <pre> if split mid-block.
    chunks: list[str] = []
    current_lines: list[str] = []
    current_len = 0
    in_pre = False

    def flush(lines: list[str], inside_pre: bool) -> str:
        body = "\n".join(lines)
        if inside_pre:
            body += "</pre>"
        return body

    for line in text.splitlines():
        line_cost = len(line) + 1
        reserve = 6 if in_pre else 0
        if current_lines and current_len + line_cost + reserve > max_len:
            chunks.append(flush(current_lines, in_pre))
            current_lines = ["<pre>" + line] if in_pre else [line]
            current_len = len(current_lines[0])
        else:
            current_lines.append(line)
            current_len += line_cost

        opens = line.count("<pre>")
        closes = line.count("</pre>")
        if opens > closes:
            in_pre = True
        elif closes > opens:
            in_pre = False

    if current_lines:
        chunks.append("\n".join(current_lines))
    return chunks


def format_help_text(default_currency: str = "BDT", default_wallet: str = "Cash") -> str:
    examples = (
        "Log expenses, income, transfers, or debts naturally:\n"
        "• rickshaw 10tk\n"
        "• Food order 100tk bkash\n"
        "• cha 20 and burger 250 nagad\n"
        "• salary 35000 bank\n"
        "• moved 2000 from bank to bkash\n"
        "• owe Rahim 500 for dinner\n"
        "• borrowed 1000 from Karim cash\n"
        "• lent 500 to Sami via bkash\n"
        "• paid Rahim 300 back\n"
        "• Sami returned 500\n\n"
        "Ask questions in plain English:\n"
        "• how much I owe money\n"
        "• who owes me\n"
        "• wallet balances\n"
        "• summary this week\n"
        "• show food expenses this month\n"
        "• show last 10 transactions"
    )
    cmds = (
        "/balance — Wallet balances table\n"
        "/summary [today|week|month|all] — Category summary\n"
        "/record [day|week|month|YYYY-MM-DD] — Detailed records\n"
        "/export [all|day|week|month|year|date] — Export detailed CSV\n"
        "/recent [n] — Recent transactions table\n"
        "/debts — Full debt table (owe & owed)\n"
        "/person &lt;name&gt; — Detailed debt log for one person\n"
        "/edit &lt;id&gt; &lt;person|amount|desc&gt; &lt;val&gt; — Edit any entry\n"
        "/rename &lt;old&gt; -&gt; &lt;new&gt; — Rename/merge a person\n"
        "/setbalance &lt;wallet&gt; &lt;amount&gt; — Set wallet balance\n"
        "/addwallet &lt;name&gt; — Add a new wallet\n"
        "/desc &lt;id&gt; &lt;text&gt; — Edit an entry's description\n"
        "/undo — Undo your last entry\n"
        "/backup — Save &amp; download a SQLite DB backup\n"
        "/reminder [HH:MM|on|off|test] — Daily reminder settings\n"
        "/status — Check DB, Ollama, reminder &amp; backup health"
    )
    return (
        f"<b>Finance Tracker Bot</b> ({escape(default_currency)}, default wallet: {escape(default_wallet)})\n\n"
        f"{escape(examples)}\n\n"
        f"<b>Quick Commands</b>\n{cmds}"
    )


def format_daily_reminder(
    summary: PeriodSummary,
    *,
    currency: str = "BDT",
    reminder_time: str = "23:00",
) -> str:
    """Format the daily check-in reminder with today's deterministic recap."""
    header = f"<b>Daily Finance Check-in ({escape(reminder_time)})</b>"
    if summary.transaction_count == 0:
        return (
            f"{header}\n"
            "No expenses or income logged today yet.\n\n"
            "<i>Reply naturally to log anything from today (e.g. <code>rickshaw 20tk</code>, <code>lunch 150 bkash</code>).</i>"
        )

    parts = [
        header,
        f"Today so far ({summary.transaction_count} {'entry' if summary.transaction_count == 1 else 'entries'}):",
    ]
    if summary.total_expense_minor > 0:
        parts.append(f"• <b>Spent:</b> {escape(format_amount(summary.total_expense_minor, currency))}")
    if summary.total_income_minor > 0:
        parts.append(f"• <b>Income:</b> {escape(format_amount(summary.total_income_minor, currency))}")
    for row in summary.debt_activity:
        parts.append(f"• <b>{escape(row.label)}:</b> {escape(format_amount(row.total_minor, currency))}")
    parts.append("\n<i>Did you miss any expense, income, or debt today? Just send it naturally.</i>")
    return "\n".join(parts)
