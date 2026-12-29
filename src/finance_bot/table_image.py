"""Crisp dark-mode PNG table renderer for Telegram mobile readability."""

from __future__ import annotations

import io
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

from .formatter import KIND_SHORT, format_amount, format_number, truncate
from .models import DebtSummaryRow, PeriodSummary, TransactionRecord, WalletBalance

# Palette (modern slate dark theme — crisp in both Telegram light & dark modes)
BG_CANVAS = "#0B1120"
BG_CARD = "#151F32"
BG_ROW_ALT = "#111A2B"
BG_HEADER = "#1E293B"
BG_FOOTER = "#1B263B"
BG_PILL = "#1E293B"
BORDER_CARD = "#2A3A52"
BORDER_ROW = "#1F2D42"
BORDER_STRONG = "#334155"

TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
TEXT_HEADER = "#CBD5E1"
TEXT_GREEN = "#4ADE80"
TEXT_RED = "#FB7185"
TEXT_BLUE = "#38BDF8"
TEXT_AMBER = "#FBBF24"

MAX_ROWS_PER_PAGE = 30

_FONT_DIRS = (
    Path("/usr/share/fonts/truetype/dejavu"),
    Path("/usr/share/fonts/TTF"),
    Path("/usr/share/fonts/dejavu"),
    Path("/Library/Fonts"),
)


@lru_cache(maxsize=32)
def _load_font(filename: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for d in _FONT_DIRS:
        candidate = d / filename
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), size=size)
            except OSError:
                continue
    try:
        return ImageFont.truetype(filename, size=size)
    except OSError:
        return ImageFont.load_default(size=size)


def _fonts() -> dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    return {
        "title": _load_font("DejaVuSans-Bold.ttf", 26),
        "subtitle": _load_font("DejaVuSans.ttf", 16),
        "kpi_label": _load_font("DejaVuSans.ttf", 13),
        "kpi_val": _load_font("DejaVuSansMono-Bold.ttf", 18),
        "header": _load_font("DejaVuSans-Bold.ttf", 15),
        "cell": _load_font("DejaVuSans.ttf", 16),
        "cell_bold": _load_font("DejaVuSans-Bold.ttf", 16),
        "mono": _load_font("DejaVuSansMono.ttf", 16),
        "mono_bold": _load_font("DejaVuSansMono-Bold.ttf", 16),
    }


@dataclass(frozen=True)
class StyledCell:
    text: str
    color: str = TEXT_PRIMARY
    mono: bool = False
    bold: bool = False


@dataclass(frozen=True)
class KpiItem:
    label: str
    value: str
    color: str = TEXT_PRIMARY


def _render_table_card(
    *,
    title: str,
    subtitle: Optional[str],
    headers: list[str],
    rows: list[list[StyledCell]],
    alignments: list[str],
    footer: Optional[list[StyledCell]] = None,
    kpis: Optional[list[KpiItem]] = None,
    min_width: int = 640,
) -> bytes:
    """Render a styled dark-mode table card to crisp PNG bytes."""
    f = _fonts()
    dummy = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(dummy)

    num_cols = len(headers)
    col_pad_x = 18
    outer_pad = 24
    card_pad_x = 24
    card_pad_y = 22
    header_h = 44
    row_h = 40
    footer_h = 46

    def cell_font(cell: StyledCell) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        if cell.mono:
            return f["mono_bold"] if cell.bold else f["mono"]
        return f["cell_bold"] if cell.bold else f["cell"]

    # Measure pixel width needed for every column
    col_widths: list[int] = []
    for c in range(num_cols):
        w = int(draw.textlength(headers[c].upper(), font=f["header"])) + col_pad_x * 2
        for row in rows:
            cell = row[c]
            cw = int(draw.textlength(cell.text, font=cell_font(cell))) + col_pad_x * 2
            if cw > w:
                w = cw
        if footer is not None:
            fc = footer[c]
            fw = int(draw.textlength(fc.text, font=cell_font(fc))) + col_pad_x * 2
            if fw > w:
                w = fw
        col_widths.append(w)

    title_w = int(draw.textlength(title, font=f["title"]))
    sub_w = int(draw.textlength(subtitle, font=f["subtitle"])) if subtitle else 0
    kpi_total_w = 0
    if kpis:
        for k in kpis:
            kw = max(
                int(draw.textlength(k.label.upper(), font=f["kpi_label"])),
                int(draw.textlength(k.value, font=f["kpi_val"])),
            ) + 36
            kpi_total_w += kw + 14

    table_w = sum(col_widths)
    inner_w = max(min_width - outer_pad * 2 - card_pad_x * 2, table_w, title_w, sub_w, kpi_total_w)

    # Distribute any extra card width proportionally so table fills the card cleanly
    if inner_w > table_w and num_cols > 0:
        extra = inner_w - table_w
        # Prefer expanding left-aligned descriptive columns first
        left_cols = [i for i, a in enumerate(alignments) if a == "l"]
        targets = left_cols if left_cols else list(range(num_cols))
        per = extra // len(targets)
        rem = extra % len(targets)
        for idx, col_i in enumerate(targets):
            col_widths[col_i] += per + (1 if idx < rem else 0)
        table_w = sum(col_widths)

    card_w = table_w + card_pad_x * 2
    img_w = card_w + outer_pad * 2

    # Compute total height
    y_cursor = card_pad_y + 34  # title
    if subtitle:
        y_cursor += 24
    y_cursor += 16  # gap
    kpi_h = 62 if kpis else 0
    if kpis:
        y_cursor += kpi_h + 16
    table_top_offset = y_cursor
    table_h = header_h + len(rows) * row_h + (footer_h if footer is not None else 0)
    card_h = table_top_offset + table_h + card_pad_y
    img_h = card_h + outer_pad * 2

    img = Image.new("RGB", (img_w, img_h), BG_CANVAS)
    draw = ImageDraw.Draw(img)

    # Card container
    card_box = (outer_pad, outer_pad, outer_pad + card_w, outer_pad + card_h)
    draw.rounded_rectangle(card_box, radius=16, fill=BG_CARD, outline=BORDER_CARD, width=2)

    # Title & subtitle
    x0 = outer_pad + card_pad_x
    y = outer_pad + card_pad_y
    draw.text((x0, y), title, font=f["title"], fill=TEXT_PRIMARY)
    y += 34
    if subtitle:
        draw.text((x0, y), subtitle, font=f["subtitle"], fill=TEXT_MUTED)
        y += 24
    y += 16

    # KPI pills strip
    if kpis:
        gap = 12
        pill_w = (table_w - gap * (len(kpis) - 1)) // len(kpis)
        px = x0
        for idx, k in enumerate(kpis):
            cur_w = pill_w if idx < len(kpis) - 1 else (x0 + table_w - px)
            draw.rounded_rectangle(
                (px, y, px + cur_w, y + kpi_h),
                radius=10,
                fill=BG_PILL,
                outline=BORDER_STRONG,
                width=1,
            )
            draw.text((px + 14, y + 10), k.label.upper(), font=f["kpi_label"], fill=TEXT_MUTED)
            draw.text((px + 14, y + 30), k.value, font=f["kpi_val"], fill=k.color)
            px += cur_w + gap
        y += kpi_h + 16

    # Table outer box
    t_left = x0
    t_top = y
    t_right = x0 + table_w
    t_bottom = t_top + table_h
    draw.rounded_rectangle((t_left, t_top, t_right, t_bottom), radius=10, fill=BG_CARD, outline=BORDER_STRONG, width=1)

    # Header bar
    draw.rounded_rectangle(
        (t_left + 1, t_top + 1, t_right - 1, t_top + header_h),
        radius=9,
        fill=BG_HEADER,
    )
    # Square off bottom corners of header bar
    draw.rectangle((t_left + 1, t_top + header_h - 10, t_right - 1, t_top + header_h), fill=BG_HEADER)
    draw.line((t_left + 1, t_top + header_h, t_right - 1, t_top + header_h), fill=BORDER_STRONG, width=1)

    # Draw header text
    cx = t_left
    for c in range(num_cols):
        hdr = headers[c].upper()
        tw = draw.textlength(hdr, font=f["header"])
        tx_x = (cx + col_widths[c] - col_pad_x - tw) if alignments[c] == "r" else (cx + col_pad_x)
        draw.text((tx_x, t_top + (header_h - 18) // 2), hdr, font=f["header"], fill=TEXT_HEADER)
        cx += col_widths[c]

    # Draw data rows
    ry = t_top + header_h
    for r_idx, row in enumerate(rows):
        row_bg = BG_ROW_ALT if r_idx % 2 == 1 else BG_CARD
        is_last_without_footer = (r_idx == len(rows) - 1) and (footer is None)
        if is_last_without_footer:
            draw.rectangle((t_left + 1, ry + 1, t_right - 1, ry + row_h - 8), fill=row_bg)
            draw.rounded_rectangle((t_left + 1, ry + 1, t_right - 1, ry + row_h - 1), radius=9, fill=row_bg)
        else:
            draw.rectangle((t_left + 1, ry, t_right - 1, ry + row_h), fill=row_bg)
            draw.line((t_left + 1, ry + row_h, t_right - 1, ry + row_h), fill=BORDER_ROW, width=1)

        cx = t_left
        for c in range(num_cols):
            cell = row[c]
            cf = cell_font(cell)
            tw = draw.textlength(cell.text, font=cf)
            tx_x = (cx + col_widths[c] - col_pad_x - tw) if alignments[c] == "r" else (cx + col_pad_x)
            draw.text((tx_x, ry + (row_h - 19) // 2), cell.text, font=cf, fill=cell.color)
            cx += col_widths[c]
        ry += row_h

    # Draw footer row
    if footer is not None:
        draw.rectangle((t_left + 1, ry, t_right - 1, ry + 10), fill=BG_FOOTER)
        draw.rounded_rectangle((t_left + 1, ry, t_right - 1, ry + footer_h - 1), radius=9, fill=BG_FOOTER)
        draw.line((t_left + 1, ry, t_right - 1, ry), fill=BORDER_STRONG, width=2)
        cx = t_left
        for c in range(num_cols):
            cell = footer[c]
            cf = cell_font(cell)
            tw = draw.textlength(cell.text, font=cf)
            tx_x = (cx + col_widths[c] - col_pad_x - tw) if alignments[c] == "r" else (cx + col_pad_x)
            draw.text((tx_x, ry + (footer_h - 19) // 2), cell.text, font=cf, fill=cell.color)
            cx += col_widths[c]

    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True)
    return out.getvalue()


def _tx_amount_cell(tx: TransactionRecord) -> StyledCell:
    if tx.kind == "expense":
        return StyledCell(f"-{format_number(tx.amount_minor)}", color=TEXT_RED, mono=True, bold=True)
    if tx.kind == "income":
        return StyledCell(f"+{format_number(tx.amount_minor)}", color=TEXT_GREEN, mono=True, bold=True)
    if tx.kind in {"lend", "collect"}:
        return StyledCell(format_number(tx.amount_minor), color=TEXT_GREEN, mono=True, bold=True)
    if tx.kind in {"borrow", "repay"}:
        return StyledCell(format_number(tx.amount_minor), color=TEXT_AMBER, mono=True, bold=True)
    return StyledCell(format_number(tx.amount_minor), color=TEXT_BLUE, mono=True, bold=True)


def render_transactions_images(
    txs: list[TransactionRecord],
    *,
    title: str,
    currency: str = "BDT",
) -> list[tuple[str, bytes]]:
    """Render one or more paginated PNG table images for a list of transactions."""
    if not txs:
        return []

    income_minor = sum(t.amount_minor for t in txs if t.kind == "income")
    expense_minor = sum(t.amount_minor for t in txs if t.kind == "expense")
    kpis: list[KpiItem] = []
    if income_minor > 0 or expense_minor > 0:
        if income_minor > 0:
            kpis.append(KpiItem("Income", f"+{format_amount(income_minor, currency)}", TEXT_GREEN))
        if expense_minor > 0:
            kpis.append(KpiItem("Expense", f"-{format_amount(expense_minor, currency)}", TEXT_RED))
        if income_minor > 0 and expense_minor > 0:
            net = income_minor - expense_minor
            kpis.append(
                KpiItem("Net", format_amount(net, currency, signed=True), TEXT_GREEN if net >= 0 else TEXT_RED)
            )

    total_pages = (len(txs) + MAX_ROWS_PER_PAGE - 1) // MAX_ROWS_PER_PAGE
    pages: list[tuple[str, bytes]] = []

    for page_idx in range(total_pages):
        chunk = txs[page_idx * MAX_ROWS_PER_PAGE : (page_idx + 1) * MAX_ROWS_PER_PAGE]
        rows: list[list[StyledCell]] = []
        for tx in chunk:
            if tx.kind == "transfer":
                desc = f"{tx.wallet_display or '?'} -> {tx.to_wallet_display or '?'}"
                if tx.description:
                    desc = f"{desc} ({tx.description})"
            elif tx.counterparty:
                prefix = KIND_SHORT.get(tx.kind, "")
                note = f" - {tx.description}" if tx.description else ""
                desc = f"{prefix} {tx.counterparty}{note}".strip()
            else:
                desc = tx.description or tx.category

            cat = tx.category if tx.kind in {"expense", "income"} else tx.kind.title()
            wal = tx.wallet_display if tx.affects_wallet and tx.wallet_display else "IOU"
            rows.append(
                [
                    StyledCell(f"#{tx.id}", color=TEXT_MUTED, mono=True),
                    StyledCell(tx.occurred_at[5:] if len(tx.occurred_at) >= 10 else tx.occurred_at, color=TEXT_MUTED, mono=True),
                    StyledCell(truncate(desc, 34), color=TEXT_PRIMARY),
                    StyledCell(truncate(cat, 14), color=TEXT_HEADER),
                    StyledCell(truncate(wal, 10), color=TEXT_MUTED),
                    _tx_amount_cell(tx),
                ]
            )

        page_suffix = f" · Page {page_idx + 1}/{total_pages}" if total_pages > 1 else ""
        subtitle = f"{len(txs)} {'entry' if len(txs) == 1 else 'entries'}{page_suffix}"

        footer: Optional[list[StyledCell]] = None
        if page_idx == total_pages - 1 and expense_minor > 0 and income_minor == 0 and all(t.kind == "expense" for t in txs):
            footer = [
                StyledCell("", bold=True),
                StyledCell("", bold=True),
                StyledCell(f"Total ({len(txs)} expenses)", color=TEXT_HEADER, bold=True),
                StyledCell(""),
                StyledCell(""),
                StyledCell(f"-{format_number(expense_minor)}", color=TEXT_RED, mono=True, bold=True),
            ]
        elif page_idx == total_pages - 1 and income_minor > 0 and expense_minor == 0 and all(t.kind == "income" for t in txs):
            footer = [
                StyledCell("", bold=True),
                StyledCell("", bold=True),
                StyledCell(f"Total ({len(txs)} income)", color=TEXT_HEADER, bold=True),
                StyledCell(""),
                StyledCell(""),
                StyledCell(f"+{format_number(income_minor)}", color=TEXT_GREEN, mono=True, bold=True),
            ]

        png_bytes = _render_table_card(
            title=title,
            subtitle=subtitle,
            headers=["ID", "Date", "Description", "Category", "Wallet", currency],
            rows=rows,
            alignments=["r", "l", "l", "l", "l", "r"],
            footer=footer,
            kpis=kpis if page_idx == 0 and kpis else None,
            min_width=760,
        )
        fname = f"transactions_p{page_idx + 1}.png" if total_pages > 1 else "transactions.png"
        pages.append((fname, png_bytes))

    return pages


def render_balances_image(wallets: list[WalletBalance], *, currency: str = "BDT") -> tuple[str, bytes]:
    rows: list[list[StyledCell]] = []
    total_minor = 0
    for w in wallets:
        total_minor += w.balance_minor
        color = TEXT_GREEN if w.balance_minor > 0 else (TEXT_RED if w.balance_minor < 0 else TEXT_MUTED)
        rows.append(
            [
                StyledCell(w.display_name, color=TEXT_PRIMARY, bold=True),
                StyledCell(format_amount(w.balance_minor, currency), color=color, mono=True, bold=True),
            ]
        )

    total_color = TEXT_GREEN if total_minor >= 0 else TEXT_RED
    footer = [
        StyledCell("Total", color=TEXT_HEADER, bold=True),
        StyledCell(format_amount(total_minor, currency), color=total_color, mono=True, bold=True),
    ]
    png_bytes = _render_table_card(
        title="Wallet Balances",
        subtitle=f"{len(wallets)} active wallets",
        headers=["Wallet", f"Balance ({currency})"],
        rows=rows,
        alignments=["l", "r"],
        footer=footer,
        min_width=520,
    )
    return "balances.png", png_bytes


def render_summary_images(summary: PeriodSummary, *, currency: str = "BDT") -> list[tuple[str, bytes]]:
    if summary.transaction_count == 0:
        return []

    net_color = TEXT_GREEN if summary.net_minor >= 0 else TEXT_RED
    kpis = [
        KpiItem("Income", format_amount(summary.total_income_minor, currency, signed=True), TEXT_GREEN),
        KpiItem("Expense", format_amount(-summary.total_expense_minor, currency), TEXT_RED),
        KpiItem("Net", format_amount(summary.net_minor, currency, signed=True), net_color),
    ]
    if summary.debt_activity:
        debt_out = summary.total_lent_minor + summary.total_repaid_minor
        debt_in = summary.total_borrowed_minor + summary.total_collected_minor
        if summary.total_lent_minor > 0 and debt_in == 0 and summary.total_repaid_minor == 0:
            kpis.append(KpiItem("Lent", format_amount(summary.total_lent_minor, currency), TEXT_AMBER))
        elif summary.total_borrowed_minor > 0 and debt_out == 0 and summary.total_collected_minor == 0:
            kpis.append(KpiItem("Borrowed", format_amount(summary.total_borrowed_minor, currency), TEXT_BLUE))
        elif debt_out > 0 and debt_in == 0:
            kpis.append(KpiItem("Debt Out", format_amount(debt_out, currency), TEXT_AMBER))
        elif debt_in > 0 and debt_out == 0:
            kpis.append(KpiItem("Debt In", format_amount(debt_in, currency), TEXT_BLUE))
        else:
            debt_cnt = sum(r.count for r in summary.debt_activity)
            kpis.append(KpiItem("Debts", f"{debt_cnt} {'log' if debt_cnt == 1 else 'logs'}", TEXT_AMBER))

    rows: list[list[StyledCell]] = []
    for row in summary.expense_by_category:
        pct = f"{(row.total_minor * 100.0 / summary.total_expense_minor):.0f}%" if summary.total_expense_minor > 0 else "0%"
        rows.append(
            [
                StyledCell(truncate(row.category, 24), color=TEXT_PRIMARY),
                StyledCell("Expense", color=TEXT_RED),
                StyledCell(str(row.count), color=TEXT_MUTED, mono=True),
                StyledCell(pct, color=TEXT_MUTED, mono=True),
                StyledCell(f"-{format_number(row.total_minor)}", color=TEXT_RED, mono=True, bold=True),
            ]
        )
    for row in summary.income_by_category:
        pct = f"{(row.total_minor * 100.0 / summary.total_income_minor):.0f}%" if summary.total_income_minor > 0 else "0%"
        rows.append(
            [
                StyledCell(truncate(row.category, 24), color=TEXT_PRIMARY),
                StyledCell("Income", color=TEXT_GREEN),
                StyledCell(str(row.count), color=TEXT_MUTED, mono=True),
                StyledCell(pct, color=TEXT_MUTED, mono=True),
                StyledCell(f"+{format_number(row.total_minor)}", color=TEXT_GREEN, mono=True, bold=True),
            ]
        )
    for row in summary.debt_activity:
        if row.kind in {"lend", "repay"}:
            amt_str = f"-{format_number(row.total_minor)}"
            amt_color = TEXT_AMBER
        elif row.kind == "collect":
            amt_str = f"+{format_number(row.total_minor)}"
            amt_color = TEXT_GREEN
        else:
            amt_str = f"+{format_number(row.total_minor)}"
            amt_color = TEXT_BLUE
        rows.append(
            [
                StyledCell(truncate(row.label, 28), color=TEXT_PRIMARY),
                StyledCell("Debt", color=TEXT_AMBER),
                StyledCell(str(row.count), color=TEXT_MUTED, mono=True),
                StyledCell("—", color=TEXT_MUTED, mono=True),
                StyledCell(amt_str, color=amt_color, mono=True, bold=True),
            ]
        )

    footer = [
        StyledCell("Inc/Exp Net", color=TEXT_HEADER, bold=True),
        StyledCell("", bold=True),
        StyledCell(str(summary.transaction_count), color=TEXT_HEADER, mono=True, bold=True),
        StyledCell("", bold=True),
        StyledCell(format_number(summary.net_minor, signed=True), color=net_color, mono=True, bold=True),
    ]

    subtitle = f"{summary.transaction_count} {'entry' if summary.transaction_count == 1 else 'entries'}"
    if summary.debt_activity:
        debt_cnt = sum(r.count for r in summary.debt_activity)
        subtitle += f" (incl. {debt_cnt} debt)"

    png_bytes = _render_table_card(
        title=f"Summary — {summary.period_label}",
        subtitle=subtitle,
        headers=["Category", "Type", "Cnt", "Share", currency],
        rows=rows,
        alignments=["l", "l", "r", "r", "r"],
        footer=footer,
        kpis=kpis,
        min_width=700,
    )
    return [("summary.png", png_bytes)]


def render_debts_image(
    rows: list[DebtSummaryRow],
    *,
    direction: str = "all",
    currency: str = "BDT",
) -> tuple[str, bytes]:
    if direction == "owed_by_me":
        title = "Money You Owe"
        total = sum(r.i_owe_minor for r in rows)
        tbl_rows = [
            [
                StyledCell(truncate(r.counterparty, 24), color=TEXT_PRIMARY, bold=True),
                StyledCell(str(r.entry_count), color=TEXT_MUTED, mono=True),
                StyledCell(format_amount(r.i_owe_minor, currency), color=TEXT_RED, mono=True, bold=True),
            ]
            for r in rows
        ]
        footer = [
            StyledCell("Total You Owe", color=TEXT_HEADER, bold=True),
            StyledCell(str(sum(r.entry_count for r in rows)), color=TEXT_HEADER, mono=True, bold=True),
            StyledCell(format_amount(total, currency), color=TEXT_RED, mono=True, bold=True),
        ]
        png_bytes = _render_table_card(
            title=title,
            subtitle=f"{len(rows)} {'person' if len(rows) == 1 else 'people'}",
            headers=["Person", "Logs", f"You Owe ({currency})"],
            rows=tbl_rows,
            alignments=["l", "r", "r"],
            footer=footer,
            min_width=560,
        )
        return "debts_owe.png", png_bytes

    if direction == "owed_to_me":
        title = "Money Owed To You"
        total = sum(r.owed_to_me_minor for r in rows)
        tbl_rows = [
            [
                StyledCell(truncate(r.counterparty, 24), color=TEXT_PRIMARY, bold=True),
                StyledCell(str(r.entry_count), color=TEXT_MUTED, mono=True),
                StyledCell(format_amount(r.owed_to_me_minor, currency), color=TEXT_GREEN, mono=True, bold=True),
            ]
            for r in rows
        ]
        footer = [
            StyledCell("Total Owed To You", color=TEXT_HEADER, bold=True),
            StyledCell(str(sum(r.entry_count for r in rows)), color=TEXT_HEADER, mono=True, bold=True),
            StyledCell(format_amount(total, currency), color=TEXT_GREEN, mono=True, bold=True),
        ]
        png_bytes = _render_table_card(
            title=title,
            subtitle=f"{len(rows)} {'person' if len(rows) == 1 else 'people'}",
            headers=["Person", "Logs", f"Owes You ({currency})"],
            rows=tbl_rows,
            alignments=["l", "r", "r"],
            footer=footer,
            min_width=560,
        )
        return "debts_owed.png", png_bytes

    total_i_owe = sum(r.i_owe_minor for r in rows if r.net_minor < 0)
    total_owed = sum(r.owed_to_me_minor for r in rows if r.net_minor > 0)
    net = total_owed - total_i_owe
    kpis = [
        KpiItem("You Owe", format_amount(total_i_owe, currency), TEXT_RED),
        KpiItem("Owed To You", format_amount(total_owed, currency), TEXT_GREEN),
        KpiItem("Net", format_amount(net, currency, signed=True), TEXT_GREEN if net >= 0 else TEXT_RED),
    ]
    tbl_rows = []
    for r in rows:
        if r.net_minor < 0:
            tbl_rows.append(
                [
                    StyledCell(truncate(r.counterparty, 22), color=TEXT_PRIMARY, bold=True),
                    StyledCell("You owe", color=TEXT_RED),
                    StyledCell(str(r.entry_count), color=TEXT_MUTED, mono=True),
                    StyledCell(format_amount(r.i_owe_minor, currency), color=TEXT_RED, mono=True, bold=True),
                ]
            )
        else:
            tbl_rows.append(
                [
                    StyledCell(truncate(r.counterparty, 22), color=TEXT_PRIMARY, bold=True),
                    StyledCell("Owes you", color=TEXT_GREEN),
                    StyledCell(str(r.entry_count), color=TEXT_MUTED, mono=True),
                    StyledCell(format_amount(r.owed_to_me_minor, currency), color=TEXT_GREEN, mono=True, bold=True),
                ]
            )

    png_bytes = _render_table_card(
        title="Debt Summary",
        subtitle=f"{len(rows)} active {'person' if len(rows) == 1 else 'people'}",
        headers=["Person", "Status", "Logs", f"Amount ({currency})"],
        rows=tbl_rows,
        alignments=["l", "l", "r", "r"],
        kpis=kpis,
        min_width=620,
    )
    return "debts.png", png_bytes


def render_person_history_images(
    txs: list[TransactionRecord],
    *,
    person_name: str,
    net_minor: int,
    currency: str = "BDT",
) -> list[tuple[str, bytes]]:
    """Render a dedicated debt log PNG for a specific person, highlighting Type & Description."""
    if not txs:
        return []

    if net_minor < 0:
        status_label = f"You Owe {person_name}"
        status_val = format_amount(-net_minor, currency)
        status_color = TEXT_RED
    elif net_minor > 0:
        status_label = f"{person_name} Owes You"
        status_val = format_amount(net_minor, currency)
        status_color = TEXT_GREEN
    else:
        status_label = "Status"
        status_val = f"Settled ({format_amount(0, currency)})"
        status_color = TEXT_BLUE

    kpis = [
        KpiItem(status_label, status_val, status_color),
        KpiItem("Total Logs", f"{len(txs)} {'entry' if len(txs) == 1 else 'entries'}", TEXT_PRIMARY),
    ]

    kind_display: dict[str, tuple[str, str]] = {
        "lend": ("Lent", TEXT_GREEN),
        "borrow": ("Borrowed", TEXT_RED),
        "repay": ("Repaid", TEXT_AMBER),
        "collect": ("Collected", TEXT_GREEN),
    }

    total_pages = (len(txs) + MAX_ROWS_PER_PAGE - 1) // MAX_ROWS_PER_PAGE
    pages: list[tuple[str, bytes]] = []
    for page_idx in range(total_pages):
        chunk = txs[page_idx * MAX_ROWS_PER_PAGE : (page_idx + 1) * MAX_ROWS_PER_PAGE]
        rows: list[list[StyledCell]] = []
        for tx in chunk:
            k_label, k_color = kind_display.get(tx.kind, (tx.kind.title(), TEXT_PRIMARY))
            desc = tx.description or "—"
            wal = tx.wallet_display if tx.affects_wallet and tx.wallet_display else "IOU"
            rows.append(
                [
                    StyledCell(f"#{tx.id}", color=TEXT_MUTED, mono=True),
                    StyledCell(tx.occurred_at, color=TEXT_MUTED, mono=True),
                    StyledCell(k_label, color=k_color, bold=True),
                    StyledCell(truncate(desc, 34), color=TEXT_PRIMARY),
                    StyledCell(truncate(wal, 10), color=TEXT_MUTED),
                    StyledCell(format_number(tx.amount_minor), color=k_color, mono=True, bold=True),
                ]
            )

        page_suffix = f" · Page {page_idx + 1}/{total_pages}" if total_pages > 1 else ""
        subtitle = f"{len(txs)} debt {'entry' if len(txs) == 1 else 'entries'}{page_suffix}"
        png_bytes = _render_table_card(
            title=f"Debt Log — {person_name}",
            subtitle=subtitle,
            headers=["ID", "Date", "Type", "Description", "Wallet", currency],
            rows=rows,
            alignments=["r", "l", "l", "l", "l", "r"],
            kpis=kpis if page_idx == 0 else None,
            min_width=760,
        )
        fname = f"person_log_p{page_idx + 1}.png" if total_pages > 1 else "person_log.png"
        pages.append((fname, png_bytes))
    return pages
