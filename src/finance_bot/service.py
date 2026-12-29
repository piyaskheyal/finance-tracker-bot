"""Application service layer coordinating parser, SQLite ledger, and formatters."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from html import escape
from typing import Literal, Optional

from .db import FinanceDB, format_person_name, parse_record_scope, resolve_period
from .exporter import CsvExportResult, render_transactions_csv
from .formatter import (
    format_amount,
    format_balances_table,
    format_daily_reminder,
    format_debts_table,
    format_logged_batch,
    format_logged_entry,
    format_summary_report,
    format_transactions_table,
    format_undone_entry,
)
from .models import (
    ParsedQuery,
    PeriodSummary,
    PeriodType,
    TransactionRecord,
    WalletBalance,
    to_minor_units,
)
from .parser import OllamaConnectionError, OllamaParser, ParserOutputError
from .table_image import (
    render_balances_image,
    render_debts_image,
    render_person_history_images,
    render_summary_images,
    render_transactions_images,
)


@dataclass
class ServiceResponse:
    html: str
    logged_txs: list[TransactionRecord] = field(default_factory=list)
    balance_undo: Optional[tuple[str, int]] = None  # (wallet_slug, previous_balance_minor)
    images: list[tuple[str, bytes]] = field(default_factory=list)
    caption: Optional[str] = None


class FinanceService:
    """Orchestrates NL parsing, deterministic database operations, and response rendering."""

    def __init__(self, db: FinanceDB, parser: OllamaParser) -> None:
        self.db = db
        self.parser = parser

    @property
    def currency(self) -> str:
        return self.db.default_currency

    def _summary_caption(self, summary: PeriodSummary) -> str:
        parts = [
            f"Income: <b>+{escape(format_amount(summary.total_income_minor, self.currency))}</b>",
            f"Expense: <b>-{escape(format_amount(summary.total_expense_minor, self.currency))}</b>",
            f"Net: <b>{escape(format_amount(summary.net_minor, self.currency, signed=True))}</b>",
        ]
        if summary.total_lent_minor > 0:
            parts.append(f"Lent: <b>{escape(format_amount(summary.total_lent_minor, self.currency))}</b>")
        if summary.total_borrowed_minor > 0:
            parts.append(f"Borrowed: <b>{escape(format_amount(summary.total_borrowed_minor, self.currency))}</b>")
        if summary.total_repaid_minor > 0:
            parts.append(f"Repaid: <b>{escape(format_amount(summary.total_repaid_minor, self.currency))}</b>")
        if summary.total_collected_minor > 0:
            parts.append(f"Collected: <b>{escape(format_amount(summary.total_collected_minor, self.currency))}</b>")
        return f"<b>Summary — {escape(summary.period_label)}</b>\n" + " | ".join(parts)

    def _wallet_balance_map(self, user_id: int) -> dict[int, WalletBalance]:
        return {wb.id: wb for wb in self.db.get_wallet_balances(user_id)}

    def _debt_net_for_tx(self, user_id: int, tx: TransactionRecord) -> Optional[int]:
        if tx.kind in {"borrow", "lend", "repay", "collect"} and tx.counterparty:
            return self.db.get_person_net_debt_minor(user_id, tx.counterparty)
        return None

    def _render_tx_card(
        self,
        user_id: int,
        tx: TransactionRecord,
        *,
        header_prefix: str = "Logged",
    ) -> str:
        return format_logged_entry(
            tx,
            self._wallet_balance_map(user_id),
            self.currency,
            header_prefix=header_prefix,
            debt_net_minor=self._debt_net_for_tx(user_id, tx),
        )

    async def handle_natural_language(self, user_id: int, text: str) -> ServiceResponse:
        self.db.ensure_user_wallets(user_id)
        wallet_names = [slug for slug, _ in self.db.list_wallet_names(user_id)]
        known_people = self.db.list_counterparties_with_net(user_id)

        try:
            parsed = await self.parser.parse(
                text,
                today=self.db.today(),
                wallets=wallet_names,
                known_people=known_people,
            )
        except OllamaConnectionError as exc:
            return ServiceResponse(
                html=(
                    "<b>Ollama Connection Error</b>\n"
                    f"{escape(str(exc))}\n\n"
                    "<i>Check that Ollama is running on your homeserver and try /status.</i>"
                )
            )
        except ParserOutputError as exc:
            return ServiceResponse(
                html=(
                    "<b>Couldn't parse that message cleanly.</b>\n"
                    f"<i>{escape(str(exc))}</i>\n\n"
                    "Try something like: <code>rickshaw 10tk</code> or <code>how much I owe money</code>."
                )
            )

        if parsed.intent == "log" and parsed.entries:
            logged: list[TransactionRecord] = []
            errors: list[str] = []
            for entry in parsed.entries:
                try:
                    tx = self.db.add_transaction(
                        user_id,
                        kind=entry.kind,
                        amount_minor=to_minor_units(entry.amount),
                        category=entry.category,
                        description=entry.description,
                        wallet_name=entry.wallet,
                        to_wallet_name=entry.to_wallet,
                        affects_wallet=entry.affects_wallet,
                        counterparty=entry.counterparty,
                        occurred_at=entry.date,
                        raw_text=text,
                    )
                    logged.append(tx)
                except ValueError as exc:
                    errors.append(str(exc))

            if not logged:
                return ServiceResponse(
                    html="<b>Could not save entry:</b>\n" + "\n".join(escape(e) for e in errors)
                )

            bal_map = self._wallet_balance_map(user_id)
            debt_net = self._debt_net_for_tx(user_id, logged[0]) if len(logged) == 1 else None
            html = format_logged_batch(logged, bal_map, self.currency, debt_net_minor=debt_net)
            if errors:
                html += "\n\n<b>Skipped:</b> " + "; ".join(escape(e) for e in errors)
            return ServiceResponse(html=html, logged_txs=logged)

        if parsed.intent == "query" and parsed.query is not None:
            return self.execute_query_response(user_id, parsed.query)

        if parsed.intent == "set_balance" and parsed.balance_update is not None:
            bu = parsed.balance_update
            return self.set_wallet_balance_with_undo(user_id, bu.wallet, to_minor_units(bu.amount))

        hint = parsed.clarification or (
            "I didn't recognize an expense, income, transfer, debt, or query in that message. "
            "Try <code>rickshaw 10tk</code>, <code>how much I owe money</code>, or /help."
        )
        return ServiceResponse(html=escape(hint))

    def execute_query(self, user_id: int, query: ParsedQuery) -> str:
        return self.execute_query_response(user_id, query).html

    def execute_query_response(self, user_id: int, query: ParsedQuery) -> ServiceResponse:
        self.db.ensure_user_wallets(user_id)
        qtype = query.query_type

        if qtype == "balances":
            wallets = self.db.get_wallet_balances(user_id)
            if query.wallet:
                filtered = [
                    w
                    for w in wallets
                    if w.name == query.wallet or w.display_name.lower() == query.wallet
                ]
                if filtered:
                    wallets = filtered
            html = format_balances_table(wallets, self.currency)
            if not wallets:
                return ServiceResponse(html=html)
            total = sum(w.balance_minor for w in wallets)
            return ServiceResponse(
                html=html,
                images=[render_balances_image(wallets, currency=self.currency)],
                caption=f"<b>Wallet Balances</b> — Total: <b>{escape(format_amount(total, self.currency))}</b>",
            )

        if qtype == "debts_owed_by_me":
            return self.get_debts_response(user_id, direction="owed_by_me", person=query.person)

        if qtype == "debts_owed_to_me":
            return self.get_debts_response(user_id, direction="owed_to_me", person=query.person)

        if qtype == "debts_all":
            return self.get_debts_response(user_id, direction="all", person=query.person)

        if qtype == "person_history":
            if query.person:
                return self.get_person_log_response(user_id, query.person)
            return self.get_debts_response(user_id, direction="all")

        date_from, date_to, period_label = resolve_period(
            query.period,
            self.db.today(),
            date_from=query.date_from,
            date_to=query.date_to,
        )

        if qtype == "summary":
            filter_bits = [period_label]
            if query.category:
                filter_bits.append(query.category)
            if query.wallet:
                filter_bits.append(query.wallet)
            summary = self.db.get_period_summary(
                user_id,
                date_from=date_from,
                date_to=date_to,
                period_label=" · ".join(filter_bits),
                category=query.category,
                wallet_name=query.wallet,
            )
            html = format_summary_report(summary, self.currency)
            images = render_summary_images(summary, currency=self.currency)
            return ServiceResponse(html=html, images=images, caption=self._summary_caption(summary))

        # Default: transactions table
        txs = self.db.query_transactions(
            user_id,
            date_from=date_from,
            date_to=date_to,
            category=query.category,
            wallet_name=query.wallet,
            kind=query.kind,
            person=query.person,
            limit=query.limit,
        )
        title_parts = ["Transactions", period_label]
        if query.category:
            title_parts.append(query.category)
        if query.wallet:
            title_parts.append(query.wallet)
        title = " · ".join(title_parts)
        html = format_transactions_table(txs, title, self.currency)
        images = render_transactions_images(txs, title=title, currency=self.currency)
        return ServiceResponse(html=html, images=images, caption=f"<b>{escape(title)}</b> ({len(txs)} rows)")

    # ------------------------------------------------------------------
    # Direct command & inline-edit helpers
    # ------------------------------------------------------------------
    def get_balances_response(self, user_id: int) -> ServiceResponse:
        wallets = self.db.get_wallet_balances(user_id)
        html = format_balances_table(wallets, self.currency)
        if not wallets:
            return ServiceResponse(html=html)
        total = sum(w.balance_minor for w in wallets)
        return ServiceResponse(
            html=html,
            images=[render_balances_image(wallets, currency=self.currency)],
            caption=f"<b>Wallet Balances</b> — Total: <b>{escape(format_amount(total, self.currency))}</b>",
        )

    def get_balances_html(self, user_id: int) -> str:
        return self.get_balances_response(user_id).html

    def set_wallet_balance_with_undo(
        self,
        user_id: int,
        wallet_name: str,
        target_balance_minor: int,
    ) -> ServiceResponse:
        """Set a wallet's balance and return Previous -> New HTML plus undo metadata."""
        self.db.ensure_user_wallets(user_id)
        before_map = {w.name: w for w in self.db.get_wallet_balances(user_id)}
        try:
            wb = self.db.set_wallet_balance(user_id, wallet_name, target_balance_minor)
        except ValueError as exc:
            return ServiceResponse(html=f"<b>Error:</b> {escape(str(exc))}")
        prev = before_map.get(wb.name)
        prev_minor = prev.balance_minor if prev is not None else 0
        prev_str = format_amount(prev_minor, self.currency)
        new_str = format_amount(wb.balance_minor, self.currency)
        return ServiceResponse(
            html=(
                f"<b>Balance updated</b>\n"
                f"<b>{escape(wb.display_name)}:</b> {escape(prev_str)} → <b>{escape(new_str)}</b>\n"
                f"<i>Transaction history is unchanged. Tap Undo to restore {escape(prev_str)}.</i>"
            ),
            balance_undo=(wb.name, prev_minor),
        )

    def get_summary_response(self, user_id: int, period_arg: Optional[str] = None) -> ServiceResponse:
        mapping: dict[str, PeriodType] = {
            "today": "today",
            "yesterday": "yesterday",
            "week": "this_week",
            "this_week": "this_week",
            "7d": "last_7_days",
            "month": "this_month",
            "this_month": "this_month",
            "last_month": "last_month",
            "year": "this_year",
            "this_year": "this_year",
            "all": "all",
        }
        period: PeriodType = mapping.get((period_arg or "month").strip().lower(), "this_month")
        date_from, date_to, label = resolve_period(period, self.db.today())
        summary = self.db.get_period_summary(
            user_id,
            date_from=date_from,
            date_to=date_to,
            period_label=label,
        )
        html = format_summary_report(summary, self.currency)
        images = render_summary_images(summary, currency=self.currency)
        return ServiceResponse(html=html, images=images, caption=self._summary_caption(summary))

    def get_summary_html(self, user_id: int, period_arg: Optional[str] = None) -> str:
        return self.get_summary_response(user_id, period_arg).html

    def get_daily_reminder_html(self, user_id: int, *, reminder_time: str = "23:00") -> str:
        date_from, date_to, label = resolve_period("today", self.db.today())
        summary = self.db.get_period_summary(
            user_id,
            date_from=date_from,
            date_to=date_to,
            period_label=label,
        )
        return format_daily_reminder(summary, currency=self.currency, reminder_time=reminder_time)

    def get_recent_response(self, user_id: int, limit: int = 15) -> ServiceResponse:
        txs = self.db.query_transactions(user_id, limit=limit)
        title = f"Recent Transactions (last {limit})"
        html = format_transactions_table(txs, title, self.currency)
        images = render_transactions_images(txs, title=title, currency=self.currency)
        return ServiceResponse(html=html, images=images, caption=f"<b>{escape(title)}</b> ({len(txs)} rows)")

    def get_recent_html(self, user_id: int, limit: int = 15) -> str:
        return self.get_recent_response(user_id, limit=limit).html

    def get_records_response(self, user_id: int, scope_arg: Optional[str] = None) -> ServiceResponse:
        try:
            date_from, date_to, label = parse_record_scope(scope_arg, self.db.today())
        except ValueError as exc:
            return ServiceResponse(
                html=(
                    f"<b>Error:</b> {escape(str(exc))}\n\n"
                    "Examples:\n"
                    "• <code>/record</code> or <code>/record day</code>\n"
                    "• <code>/record yesterday</code>\n"
                    "• <code>/record week</code>\n"
                    "• <code>/record month</code>\n"
                    "• <code>/record 2026-12-25</code> or <code>/record 25-12-2026</code> or <code>/record 25 dec</code>\n"
                    "• <code>/record 2026-11</code>"
                )
            )
        txs = self.db.query_transactions(
            user_id,
            date_from=date_from,
            date_to=date_to,
            limit=500,
        )
        title = f"Record — {label}"
        html = format_transactions_table(
            txs,
            title,
            self.currency,
            include_full_notes=True,
        )
        images = render_transactions_images(txs, title=title, currency=self.currency)
        return ServiceResponse(html=html, images=images, caption=f"<b>{escape(title)}</b> ({len(txs)} rows)")

    def get_records_html(self, user_id: int, scope_arg: Optional[str] = None) -> str:
        return self.get_records_response(user_id, scope_arg).html

    def export_csv(
        self,
        user_id: int,
        scope_arg: Optional[str] = None,
    ) -> tuple[Optional[CsvExportResult], Optional[str]]:
        """Generate a detailed CSV export for any period/date (defaults to 'all')."""
        effective_scope = scope_arg.strip() if scope_arg and scope_arg.strip() else "all"
        try:
            date_from, date_to, label = parse_record_scope(effective_scope, self.db.today())
        except ValueError as exc:
            return (
                None,
                f"<b>Error:</b> {escape(str(exc))}\n\n"
                "Examples:\n"
                "• <code>/export</code> or <code>/export all</code>\n"
                "• <code>/export day</code> or <code>/export yesterday</code>\n"
                "• <code>/export week</code> or <code>/export month</code> or <code>/export year</code>\n"
                "• <code>/export 2026-12-25</code> or <code>/export 25 dec</code> or <code>/export 2026-11</code>",
            )

        txs = self.db.query_transactions(
            user_id,
            date_from=date_from,
            date_to=date_to,
            limit=None,
            ascending=True,
        )
        if not txs:
            return None, f"<b>CSV Export — {escape(label)}</b>\n<i>No transactions found for this period.</i>"

        result = render_transactions_csv(
            txs,
            label=label,
            date_from=date_from,
            date_to=date_to,
            today=self.db.today(),
            currency=self.currency,
        )
        return result, None

    def get_debts_response(
        self,
        user_id: int,
        direction: Literal["owed_by_me", "owed_to_me", "all"] = "all",
        person: Optional[str] = None,
    ) -> ServiceResponse:
        rows = self.db.get_debt_summary(user_id, direction=direction, person=person)
        html = format_debts_table(rows, direction=direction, currency=self.currency)
        if not rows:
            return ServiceResponse(html=html)
        img = render_debts_image(rows, direction=direction, currency=self.currency)
        if direction == "owed_by_me":
            total = sum(r.i_owe_minor for r in rows)
            cap = f"<b>Money You Owe</b> — Total: <b>{escape(format_amount(total, self.currency))}</b>"
        elif direction == "owed_to_me":
            total = sum(r.owed_to_me_minor for r in rows)
            cap = f"<b>Money Owed To You</b> — Total: <b>{escape(format_amount(total, self.currency))}</b>"
        else:
            owe = sum(r.i_owe_minor for r in rows if r.net_minor < 0)
            owed = sum(r.owed_to_me_minor for r in rows if r.net_minor > 0)
            cap = (
                f"<b>Debt Summary</b> — You owe: <b>{escape(format_amount(owe, self.currency))}</b> | "
                f"Owed to you: <b>{escape(format_amount(owed, self.currency))}</b>"
            )
        return ServiceResponse(html=html, images=[img], caption=cap)

    def get_debts_html(
        self,
        user_id: int,
        direction: Literal["owed_by_me", "owed_to_me", "all"] = "all",
    ) -> str:
        return self.get_debts_response(user_id, direction=direction).html

    def get_person_log_response(self, user_id: int, person_query: str) -> ServiceResponse:
        """Return detailed debt log (with descriptions & net balance) for a person."""
        cleaned = " ".join(person_query.strip().split())
        if not cleaned:
            return ServiceResponse(html="Usage: <code>/person &lt;name&gt;</code> (e.g. <code>/person Tanvir</code>)")

        known = self.db.list_counterparties_with_net(user_id)
        # Resolve exact match or unique word match (e.g. "tanvir" -> "Tanvir Siam")
        display_name = format_person_name(cleaned)
        matched_exact = [k for k in known if k.lower() == cleaned.lower()]
        if matched_exact:
            display_name = matched_exact[0]
        else:
            q_words = set(cleaned.lower().split())
            word_matches = [k for k in known if q_words.issubset(set(k.lower().split()))]
            if len(word_matches) == 1:
                display_name = word_matches[0]

        txs = self.db.query_transactions(user_id, person=display_name, limit=200)
        if not txs and display_name.lower() != cleaned.lower():
            txs = self.db.query_transactions(user_id, person=cleaned, limit=200)
        if not txs:
            return ServiceResponse(
                html=f"<b>Debt Log — {escape(display_name)}</b>\n<i>No debt entries found for {escape(display_name)}.</i>"
            )

        # Use the matched counterparty name from rows if exact match found
        canonical = txs[0].counterparty or display_name
        net_minor = self.db.get_person_net_debt_minor(user_id, canonical)
        title = f"Debt Log — {canonical}"
        html = format_transactions_table(txs, title, self.currency, include_full_notes=True)
        if net_minor < 0:
            net_str = f"You owe {canonical}: <b>{escape(format_amount(-net_minor, self.currency))}</b>"
        elif net_minor > 0:
            net_str = f"{canonical} owes you: <b>{escape(format_amount(net_minor, self.currency))}</b>"
        else:
            net_str = f"Settled (<b>{escape(format_amount(0, self.currency))}</b>)"

        images = render_person_history_images(
            txs,
            person_name=canonical,
            net_minor=net_minor,
            currency=self.currency,
        )
        caption = f"<b>{escape(title)}</b> ({len(txs)} rows)\n{net_str}\n<i>Tip: /edit &lt;id&gt; amount|person|desc &lt;value&gt;</i>"
        return ServiceResponse(html=f"{html}\n{net_str}", images=images, caption=caption)

    def update_entry_person(self, user_id: int, tx_id: int, person_text: str) -> tuple[bool, str]:
        cleaned = format_person_name(person_text)
        if not cleaned:
            return False, "Please send a valid person name (e.g. <code>Tanvir Siam</code>)."
        try:
            tx = self.db.update_transaction(user_id, tx_id, counterparty=cleaned)
        except ValueError as exc:
            return False, f"<b>Error:</b> {escape(str(exc))}"
        if tx is None:
            return False, f"Transaction #{tx_id} was not found or already undone."
        return True, self._render_tx_card(user_id, tx, header_prefix="Updated")

    def rename_person_html(self, user_id: int, old_name: str, new_name: str) -> str:
        try:
            canonical_new, count = self.db.rename_counterparty(user_id, old_name, new_name)
        except ValueError as exc:
            return f"<b>Error:</b> {escape(str(exc))}"
        if count == 0:
            return f"No active debt entries found for <b>{escape(format_person_name(old_name))}</b>."
        net_minor = self.db.get_person_net_debt_minor(user_id, canonical_new)
        if net_minor < 0:
            bal = f"You owe {canonical_new} {format_amount(-net_minor, self.currency)}"
        elif net_minor > 0:
            bal = f"{canonical_new} owes you {format_amount(net_minor, self.currency)}"
        else:
            bal = f"Settled ({format_amount(0, self.currency)})"
        return (
            f"<b>Renamed / Merged Person</b>\n"
            f"Updated <b>{count}</b> {'entry' if count == 1 else 'entries'} → <b>{escape(canonical_new)}</b>\n"
            f"<b>Debt Bal:</b> {escape(bal)}"
        )

    def render_entry_html(self, user_id: int, tx_id: int, prefix: str = "Logged") -> Optional[str]:
        tx = self.db.get_transaction(user_id, tx_id)
        if tx is None:
            return None
        return self._render_tx_card(user_id, tx, header_prefix=prefix)

    def undo_entry(self, user_id: int, tx_id: int) -> Optional[str]:
        tx = self.db.soft_delete_transaction(user_id, tx_id)
        if tx is None:
            return None
        return format_undone_entry(tx, self.currency)

    def undo_latest(self, user_id: int) -> tuple[Optional[TransactionRecord], str]:
        latest = self.db.get_latest_transaction(user_id)
        if latest is None:
            return None, "No active transactions to undo."
        deleted = self.db.soft_delete_transaction(user_id, latest.id)
        if deleted is None:
            return None, "Could not undo the latest transaction."
        return deleted, format_undone_entry(deleted, self.currency)

    def restore_entry(self, user_id: int, tx_id: int) -> Optional[str]:
        tx = self.db.restore_transaction(user_id, tx_id)
        if tx is None:
            return None
        return self._render_tx_card(user_id, tx, header_prefix="Restored")

    def update_entry_category(self, user_id: int, tx_id: int, category: str) -> Optional[str]:
        tx = self.db.update_transaction(user_id, tx_id, category=category)
        if tx is None:
            return None
        return self._render_tx_card(user_id, tx, header_prefix="Updated")

    def update_entry_wallet(self, user_id: int, tx_id: int, wallet_name: str) -> Optional[str]:
        tx = self.db.update_transaction(user_id, tx_id, wallet_name=wallet_name)
        if tx is None:
            return None
        return self._render_tx_card(user_id, tx, header_prefix="Updated")

    def set_entry_iou_only(self, user_id: int, tx_id: int) -> Optional[str]:
        tx = self.db.update_transaction(user_id, tx_id, affects_wallet=False)
        if tx is None:
            return None
        return self._render_tx_card(user_id, tx, header_prefix="Updated")

    def update_entry_amount(self, user_id: int, tx_id: int, amount_text: str) -> tuple[bool, str]:
        cleaned = amount_text.strip().lower()
        for token in ("bdt", "taka", "tk", "৳", ","):
            cleaned = cleaned.replace(token, "")
        cleaned = cleaned.strip()
        try:
            dec = Decimal(cleaned)
        except InvalidOperation:
            return False, "Please send a valid positive number (e.g. <code>150</code>)."
        if dec <= 0:
            return False, "Amount must be greater than zero."
        tx = self.db.update_transaction(user_id, tx_id, amount_minor=to_minor_units(dec))
        if tx is None:
            return False, f"Transaction #{tx_id} was not found or already undone."
        return True, self._render_tx_card(user_id, tx, header_prefix="Updated")

    def update_entry_description(self, user_id: int, tx_id: int, desc_text: str) -> tuple[bool, str]:
        cleaned = " ".join(desc_text.strip().split())
        if not cleaned:
            return False, "Please send a short description (e.g. <code>Vegetables</code> or <code>RUET to aunt's home</code>)."
        if cleaned.lower() in {"-", "clear", "none"}:
            cleaned = ""
        tx = self.db.update_transaction(user_id, tx_id, description=cleaned)
        if tx is None:
            return False, f"Transaction #{tx_id} was not found or already undone."
        return True, self._render_tx_card(user_id, tx, header_prefix="Updated")

    def flip_entry_direction(self, user_id: int, tx_id: int) -> Optional[tuple[TransactionRecord, str]]:
        tx = self.db.flip_debt_direction(user_id, tx_id)
        if tx is None:
            return None
        return tx, self._render_tx_card(user_id, tx, header_prefix="Updated")
