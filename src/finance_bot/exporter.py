"""Detailed CSV datasheet exporter for finance transactions."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from html import escape
from typing import Optional

from .formatter import format_amount
from .models import TransactionRecord, from_minor_units

CSV_HEADERS: tuple[str, ...] = (
    "id",
    "date",
    "kind",
    "amount",
    "signed_amount",
    "currency",
    "category",
    "description",
    "wallet",
    "to_wallet",
    "affects_wallet",
    "counterparty",
    "raw_text",
    "created_at",
)


@dataclass(frozen=True)
class CsvExportResult:
    filename: str
    content_bytes: bytes
    caption_html: str
    row_count: int


def _signed_wallet_delta_minor(tx: TransactionRecord) -> int:
    """Exact net wallet cashflow impact in minor units for spreadsheet SUM() compatibility."""
    if tx.kind == "income":
        return tx.amount_minor
    if tx.kind == "expense":
        return -tx.amount_minor
    if tx.kind == "transfer":
        return 0
    if not tx.affects_wallet:
        return 0
    if tx.kind in {"borrow", "collect"}:
        return tx.amount_minor
    if tx.kind in {"lend", "repay"}:
        return -tx.amount_minor
    return 0


def _fmt_decimal(minor: int) -> str:
    dec: Decimal = from_minor_units(minor)
    return f"{dec:.2f}"


def build_export_filename(
    *,
    date_from: Optional[str],
    date_to: Optional[str],
    today: date,
) -> str:
    if date_from and date_to:
        if date_from == date_to:
            return f"finance_{date_from}.csv"
        return f"finance_{date_from}_to_{date_to}.csv"
    if date_from:
        return f"finance_from_{date_from}.csv"
    if date_to:
        return f"finance_until_{date_to}.csv"
    return f"finance_all_{today.isoformat()}.csv"


def render_transactions_csv(
    txs: list[TransactionRecord],
    *,
    label: str,
    date_from: Optional[str],
    date_to: Optional[str],
    today: date,
    currency: str = "BDT",
) -> CsvExportResult:
    """Serialize transactions into an Excel/Sheets-ready UTF-8 BOM CSV with summary caption."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_HEADERS)

    income_minor = 0
    expense_minor = 0
    transfer_count = 0
    debt_count = 0

    for tx in txs:
        if tx.kind == "income":
            income_minor += tx.amount_minor
        elif tx.kind == "expense":
            expense_minor += tx.amount_minor
        elif tx.kind == "transfer":
            transfer_count += 1
        elif tx.kind in {"borrow", "lend", "repay", "collect"}:
            debt_count += 1

        wallet_label = tx.wallet_display or tx.wallet_name or ""
        to_wallet_label = tx.to_wallet_display or tx.to_wallet_name or ""
        writer.writerow(
            [
                tx.id,
                tx.occurred_at,
                tx.kind,
                _fmt_decimal(tx.amount_minor),
                _fmt_decimal(_signed_wallet_delta_minor(tx)),
                tx.currency,
                tx.category,
                tx.description,
                wallet_label if tx.affects_wallet else "",
                to_wallet_label,
                "yes" if tx.affects_wallet else "no",
                tx.counterparty or "",
                tx.raw_text,
                tx.created_at,
            ]
        )

    csv_bytes = buf.getvalue().encode("utf-8-sig")
    filename = build_export_filename(date_from=date_from, date_to=date_to, today=today)

    stats_parts: list[str] = [f"Rows: <b>{len(txs)}</b>"]
    if income_minor > 0:
        stats_parts.append(f"Income: <b>+{escape(format_amount(income_minor, currency))}</b>")
    if expense_minor > 0:
        stats_parts.append(f"Expense: <b>-{escape(format_amount(expense_minor, currency))}</b>")
    if income_minor > 0 and expense_minor > 0:
        stats_parts.append(f"Net: <b>{escape(format_amount(income_minor - expense_minor, currency, signed=True))}</b>")
    if transfer_count > 0:
        stats_parts.append(f"Transfers: {transfer_count}")
    if debt_count > 0:
        stats_parts.append(f"Debts: {debt_count}")

    caption = f"<b>CSV Export — {escape(label)}</b>\n" + " | ".join(stats_parts)
    return CsvExportResult(
        filename=filename,
        content_bytes=csv_bytes,
        caption_html=caption,
        row_count=len(txs),
    )
