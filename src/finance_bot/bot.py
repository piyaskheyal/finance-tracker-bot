"""Telegram bot interface with natural-language logging and inline Undo/Edit controls."""

from __future__ import annotations

import io
import logging
from decimal import Decimal, InvalidOperation
from html import escape
from typing import Optional

from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .config import Settings, normalize_hhmm
from .db import FinanceDB
from .formatter import format_amount, format_help_text, split_telegram_html
from .models import EXPENSE_CATEGORIES, INCOME_CATEGORIES, TransactionRecord, to_minor_units
from .parser import OllamaParser
from .scheduler import DailyScheduler, create_and_send_backup
from .service import FinanceService, ServiceResponse

logger = logging.getLogger(__name__)


def _chunk_buttons(buttons: list[InlineKeyboardButton], row_size: int) -> list[list[InlineKeyboardButton]]:
    return [buttons[i : i + row_size] for i in range(0, len(buttons), row_size)]


_FLIP_LABELS: dict[str, str] = {
    "borrow": "Switch → Owes Me",
    "lend": "Switch → I Owe",
    "repay": "Switch → Collected",
    "collect": "Switch → Repaid",
}


def build_entry_keyboard(tx_id: int, *, kind: Optional[str] = None) -> InlineKeyboardMarkup:
    is_debt = kind in _FLIP_LABELS
    top_left = (
        InlineKeyboardButton("Edit Person", callback_data=f"personprompt:{tx_id}")
        if is_debt
        else InlineKeyboardButton("Edit Category", callback_data=f"catmenu:{tx_id}")
    )
    bottom_row: list[InlineKeyboardButton] = []
    if is_debt and kind is not None:
        bottom_row.append(InlineKeyboardButton(_FLIP_LABELS[kind], callback_data=f"flipdir:{tx_id}"))
    bottom_row.append(InlineKeyboardButton("Undo", callback_data=f"undo:{tx_id}"))
    return InlineKeyboardMarkup(
        [
            [
                top_left,
                InlineKeyboardButton("Edit Wallet", callback_data=f"walmenu:{tx_id}"),
            ],
            [
                InlineKeyboardButton("Edit Amount", callback_data=f"amtprompt:{tx_id}"),
                InlineKeyboardButton("Edit Desc", callback_data=f"descprompt:{tx_id}"),
            ],
            bottom_row,
        ]
    )


def build_batch_keyboard(txs: list[TransactionRecord]) -> InlineKeyboardMarkup:
    if len(txs) == 1:
        return build_entry_keyboard(txs[0].id, kind=txs[0].kind)
    ids_csv = ",".join(str(t.id) for t in txs)
    edit_btns = [InlineKeyboardButton(f"Edit #{t.id}", callback_data=f"open:{t.id}") for t in txs[:6]]
    rows = _chunk_buttons(edit_btns, 3)
    rows.append([InlineKeyboardButton("Undo All", callback_data=f"undoall:{ids_csv}")])
    return InlineKeyboardMarkup(rows)


def build_restore_keyboard(tx_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[InlineKeyboardButton("Restore", callback_data=f"restore:{tx_id}")]])


def build_balance_undo_keyboard(wallet_slug: str, prev_minor: int, currency: str = "BDT") -> InlineKeyboardMarkup:
    label = f"Undo (Restore {format_amount(prev_minor, currency)})"
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton(label, callback_data=f"undobal:{wallet_slug}:{prev_minor}")]]
    )


def build_category_keyboard(tx_id: int, kind: str) -> InlineKeyboardMarkup:
    cats = INCOME_CATEGORIES if kind == "income" else EXPENSE_CATEGORIES
    btns = [InlineKeyboardButton(cat, callback_data=f"setcat:{tx_id}:{cat}") for cat in cats]
    rows = _chunk_buttons(btns, 3)
    rows.append([InlineKeyboardButton("« Back", callback_data=f"menu:{tx_id}")])
    return InlineKeyboardMarkup(rows)


def build_wallet_keyboard(
    tx_id: int,
    wallets: list[tuple[str, str]],
    *,
    allow_iou: bool = False,
) -> InlineKeyboardMarkup:
    btns = [InlineKeyboardButton(display, callback_data=f"setwal:{tx_id}:{slug}") for slug, display in wallets]
    rows = _chunk_buttons(btns, 2)
    if allow_iou:
        rows.append([InlineKeyboardButton("No Wallet (IOU only)", callback_data=f"setiou:{tx_id}")])
    rows.append([InlineKeyboardButton("« Back", callback_data=f"menu:{tx_id}")])
    return InlineKeyboardMarkup(rows)


class FinanceTelegramBot:
    """Wires Telegram commands, natural-language chat, and inline button callbacks."""

    def __init__(self, settings: Settings, db: FinanceDB, parser: OllamaParser) -> None:
        self.settings = settings
        self.db = db
        self.parser = parser
        self.service = FinanceService(db, parser)
        self._scheduler: Optional[DailyScheduler] = None
        # Tracks pending inline text edits: user_id -> (field, tx_id, chat_id, message_id)
        self._pending_edits: dict[int, tuple[str, int, int, int]] = {}

    def _entry_keyboard(self, user_id: int, tx_id: int) -> InlineKeyboardMarkup:
        tx = self.db.get_transaction(user_id, tx_id)
        return build_entry_keyboard(tx_id, kind=tx.kind if tx is not None else None)

    def _is_authorized(self, update: Update) -> bool:
        user = update.effective_user
        if user is None:
            return False
        allowed = self.settings.allow_all_users or (user.id in self.settings.allowed_user_ids)
        if allowed:
            if update.effective_chat is not None:
                self.db.touch_user_chat(user.id, update.effective_chat.id)
            return True
        logger.warning("Blocked unauthorized Telegram user_id=%s username=%s", user.id, user.username)
        return False

    async def _reject_unauthorized(self, update: Update) -> None:
        uid = update.effective_user.id if update.effective_user else "unknown"
        msg = (
            "Access denied. This bot is private.\n"
            f"Add your Telegram user ID (<code>{uid}</code>) to <code>ALLOWED_USER_IDS</code> in <code>.env</code>."
        )
        if update.callback_query:
            await update.callback_query.answer("Unauthorized", show_alert=True)
        elif update.effective_message:
            await update.effective_message.reply_text(msg, parse_mode=ParseMode.HTML)

    async def _send_html(
        self,
        update: Update,
        html: str,
        *,
        reply_markup: Optional[InlineKeyboardMarkup] = None,
    ) -> None:
        assert update.effective_message is not None
        chunks = split_telegram_html(html)
        for idx, chunk in enumerate(chunks):
            markup = reply_markup if idx == len(chunks) - 1 else None
            await update.effective_message.reply_text(
                chunk,
                parse_mode=ParseMode.HTML,
                reply_markup=markup,
            )

    async def _send_response(
        self,
        update: Update,
        response: ServiceResponse,
        *,
        reply_markup: Optional[InlineKeyboardMarkup] = None,
    ) -> None:
        assert update.effective_message is not None
        if not response.images:
            await self._send_html(update, response.html, reply_markup=reply_markup)
            return

        total = len(response.images)
        for idx, (filename, png_bytes) in enumerate(response.images):
            is_last = idx == total - 1
            buf = io.BytesIO(png_bytes)
            buf.name = filename
            caption = (response.caption or "")[:1000] if is_last else None
            markup = reply_markup if is_last else None
            await update.effective_message.reply_photo(
                photo=buf,
                caption=caption or None,
                parse_mode=ParseMode.HTML if caption else None,
                reply_markup=markup,
            )

    # ------------------------------------------------------------------
    # Slash commands
    # ------------------------------------------------------------------
    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        self.db.ensure_user_wallets(update.effective_user.id)
        await self._send_html(
            update,
            format_help_text(self.settings.default_currency, self.settings.default_wallet.title()),
        )

    async def cmd_balance(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        await self._send_response(update, self.service.get_balances_response(update.effective_user.id))

    async def cmd_summary(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        period_arg = context.args[0] if context.args else "month"
        await self._send_response(update, self.service.get_summary_response(update.effective_user.id, period_arg))

    async def cmd_recent(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        limit = 15
        if context.args:
            try:
                limit = max(1, min(int(context.args[0]), 50))
            except ValueError:
                pass
        await self._send_response(update, self.service.get_recent_response(update.effective_user.id, limit=limit))

    async def cmd_record(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        scope_arg = " ".join(context.args).strip() if context.args else "day"
        await self._send_response(update, self.service.get_records_response(update.effective_user.id, scope_arg))

    async def cmd_export(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        assert update.effective_chat is not None
        scope_arg = " ".join(context.args).strip() if context.args else "all"
        export, err_html = self.service.export_csv(update.effective_user.id, scope_arg)
        if err_html is not None or export is None:
            await self._send_html(update, err_html or "Nothing to export.")
            return

        await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.UPLOAD_DOCUMENT)
        buf = io.BytesIO(export.content_bytes)
        buf.name = export.filename
        await context.bot.send_document(
            chat_id=update.effective_chat.id,
            document=buf,
            filename=export.filename,
            caption=export.caption_html,
            parse_mode=ParseMode.HTML,
        )

    async def cmd_debts(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        direction = "all"
        if context.args:
            arg = context.args[0].strip().lower()
            if arg in {"owe", "me", "owed_by_me"}:
                direction = "owed_by_me"
            elif arg in {"owed", "to_me", "owed_to_me"}:
                direction = "owed_to_me"
        await self._send_response(update, self.service.get_debts_response(update.effective_user.id, direction=direction))  # type: ignore[arg-type]

    async def cmd_setbalance(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        if not context.args or len(context.args) < 2:
            await self._send_html(
                update,
                "Usage: <code>/setbalance &lt;wallet&gt; &lt;amount&gt;</code>\n"
                "Example: <code>/setbalance cash 5000</code>",
            )
            return

        wallet_name = " ".join(context.args[:-1])
        raw_amount = context.args[-1].replace(",", "")
        try:
            dec = Decimal(raw_amount)
        except InvalidOperation:
            await self._send_html(update, "Invalid amount. Example: <code>/setbalance bkash 2500</code>")
            return

        result = self.service.set_wallet_balance_with_undo(
            update.effective_user.id, wallet_name, to_minor_units(dec)
        )
        markup = (
            build_balance_undo_keyboard(result.balance_undo[0], result.balance_undo[1], self.settings.default_currency)
            if result.balance_undo is not None
            else None
        )
        await self._send_html(update, result.html, reply_markup=markup)

    async def cmd_addwallet(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        if not context.args:
            await self._send_html(update, "Usage: <code>/addwallet Rocket</code>")
            return
        name = " ".join(context.args).strip()
        try:
            wb = self.db.add_wallet(update.effective_user.id, name)
        except ValueError as exc:
            await self._send_html(update, f"<b>Error:</b> {escape(str(exc))}")
            return
        await self._send_html(update, f"Added wallet <b>{escape(wb.display_name)}</b> (Balance: 0 {escape(self.settings.default_currency)}).")

    async def cmd_undo(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        tx, html = self.service.undo_latest(update.effective_user.id)
        markup = build_restore_keyboard(tx.id) if tx is not None else None
        await self._send_html(update, html, reply_markup=markup)

    async def cmd_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        uid = update.effective_user.id
        stats = self.db.get_stats(uid)
        ok, ollama_msg = await self.parser.check_health()
        status_icon = "OK" if ok else "ISSUE"
        rem_enabled, rem_time = self.db.get_reminder_settings(
            uid,
            default_enabled=self.settings.reminder_enabled,
            default_time=self.settings.reminder_time,
        )
        rem_label = f"ON ({rem_time} {self.settings.timezone})" if rem_enabled else f"OFF (saved time: {rem_time})"
        backup_count = len(self.db.list_backups(self.settings.backup_dir))
        backup_label = (
            f"Daily {self.settings.backup_time} {self.settings.timezone}"
            if self.settings.backup_enabled
            else "Manual only"
        )
        html = (
            "<b>Bot Status</b>\n"
            f"<b>Ollama ({status_icon}):</b> {escape(ollama_msg)}\n"
            f"<b>Model:</b> <code>{escape(self.settings.ollama_model)}</code>\n"
            f"<b>DB Path:</b> <code>{escape(str(self.settings.db_path))}</code>\n"
            f"<b>Active Entries:</b> {stats['active_transactions']} (Undone: {stats['deleted_transactions']})\n"
            f"<b>Wallets:</b> {stats['wallets']}\n"
            f"<b>Daily Reminder:</b> {escape(rem_label)}\n"
            f"<b>Backups:</b> {escape(backup_label)} ({backup_count}/{self.settings.backup_keep_count} local copies)"
        )
        await self._send_html(update, html)

    async def cmd_backup(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_chat is not None
        await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.UPLOAD_DOCUMENT)
        try:
            await create_and_send_backup(
                bot=context.bot,
                db=self.db,
                settings=self.settings,
                chat_ids=[update.effective_chat.id],
                tag="manual",
                send_to_telegram=True,
            )
        except Exception as exc:
            logger.exception("Manual backup failed")
            await self._send_html(update, f"<b>Backup failed:</b> {escape(str(exc))}")

    async def cmd_reminder(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        assert update.effective_chat is not None
        uid = update.effective_user.id
        cid = update.effective_chat.id

        if not context.args:
            enabled, rem_time = self.db.get_reminder_settings(
                uid,
                default_enabled=self.settings.reminder_enabled,
                default_time=self.settings.reminder_time,
            )
            state = "ON" if enabled else "OFF"
            await self._send_html(
                update,
                f"<b>Daily Reminder:</b> {state} at <b>{escape(rem_time)}</b> ({escape(self.settings.timezone)})\n\n"
                "Commands:\n"
                "• <code>/reminder 23:00</code> or <code>/reminder 11pm</code> — Change time\n"
                "• <code>/reminder off</code> / <code>/reminder on</code> — Pause or resume\n"
                "• <code>/reminder test</code> — Send a preview right now",
            )
            return

        arg = " ".join(context.args).strip().lower()
        if arg == "test":
            _, rem_time = self.db.get_reminder_settings(
                uid,
                default_enabled=self.settings.reminder_enabled,
                default_time=self.settings.reminder_time,
            )
            await self._send_html(update, self.service.get_daily_reminder_html(uid, reminder_time=rem_time))
            return

        if arg in {"off", "disable", "pause", "stop"}:
            _, rem_time = self.db.set_reminder_settings(
                uid,
                cid,
                enabled=False,
                default_enabled=self.settings.reminder_enabled,
                default_time=self.settings.reminder_time,
            )
            await self._send_html(update, f"Daily reminder paused (saved time: <b>{escape(rem_time)}</b>). Use <code>/reminder on</code> to resume.")
            return

        if arg in {"on", "enable", "resume", "start"}:
            _, rem_time = self.db.set_reminder_settings(
                uid,
                cid,
                enabled=True,
                default_enabled=self.settings.reminder_enabled,
                default_time=self.settings.reminder_time,
            )
            await self._send_html(
                update,
                f"Daily reminder enabled for <b>{escape(rem_time)}</b> ({escape(self.settings.timezone)}).",
            )
            return

        try:
            new_time = normalize_hhmm(arg)
        except ValueError as exc:
            await self._send_html(update, f"<b>Error:</b> {escape(str(exc))}")
            return

        self.db.set_reminder_settings(
            uid,
            cid,
            enabled=True,
            reminder_time=new_time,
            default_enabled=self.settings.reminder_enabled,
            default_time=self.settings.reminder_time,
        )
        await self._send_html(
            update,
            f"Daily reminder set to <b>{escape(new_time)}</b> ({escape(self.settings.timezone)}).",
        )

    async def cmd_desc(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        if not context.args or len(context.args) < 2:
            await self._send_html(
                update,
                "Usage: <code>/desc &lt;id&gt; &lt;new description&gt;</code>\n"
                "Example: <code>/desc 42 RUET to aunt's home</code>\n"
                "Tip: send <code>/desc 42 clear</code> to remove the description.",
            )
            return
        raw_id = context.args[0].lstrip("#")
        if not raw_id.isdigit():
            await self._send_html(update, "First argument must be a transaction ID (e.g. <code>/desc 42 Vegetables</code>).")
            return
        tx_id = int(raw_id)
        new_desc = " ".join(context.args[1:]).strip()
        ok, html = self.service.update_entry_description(update.effective_user.id, tx_id, new_desc)
        markup = self._entry_keyboard(update.effective_user.id, tx_id) if ok else None
        await self._send_html(update, html, reply_markup=markup)

    async def cmd_person(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        person_arg = " ".join(context.args).strip() if context.args else ""
        await self._send_response(update, self.service.get_person_log_response(update.effective_user.id, person_arg))

    async def cmd_edit(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        if not context.args or len(context.args) < 3:
            await self._send_html(
                update,
                "Usage: <code>/edit &lt;id&gt; &lt;person|amount|desc&gt; &lt;new value&gt;</code>\n"
                "Examples:\n"
                "• <code>/edit 42 person Tanvir Siam</code>\n"
                "• <code>/edit 42 amount 150</code>\n"
                "• <code>/edit 42 desc Food</code>",
            )
            return
        raw_id = context.args[0].lstrip("#")
        if not raw_id.isdigit():
            await self._send_html(update, "First argument must be a transaction ID (e.g. <code>/edit 42 amount 150</code>).")
            return
        tx_id = int(raw_id)
        field = context.args[1].strip().lower()
        value = " ".join(context.args[2:]).strip()
        uid = update.effective_user.id

        if field in {"person", "name", "counterparty"}:
            ok, html = self.service.update_entry_person(uid, tx_id, value)
        elif field in {"amount", "amt", "price", "tk"}:
            ok, html = self.service.update_entry_amount(uid, tx_id, value)
        elif field in {"desc", "description", "note"}:
            ok, html = self.service.update_entry_description(uid, tx_id, value)
        else:
            await self._send_html(update, "Editable fields: <code>person</code>, <code>amount</code>, or <code>desc</code>.")
            return

        markup = self._entry_keyboard(uid, tx_id) if ok else None
        await self._send_html(update, html, reply_markup=markup)

    async def cmd_rename(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        raw = " ".join(context.args).strip() if context.args else ""
        sep = "->" if "->" in raw else ("|" if "|" in raw else None)
        if not sep:
            await self._send_html(
                update,
                "Usage: <code>/rename &lt;old name&gt; -&gt; &lt;new name&gt;</code>\n"
                "Example: <code>/rename tanvir -&gt; Tanvir Siam</code>",
            )
            return
        old_name, new_name = [p.strip() for p in raw.split(sep, 1)]
        html = self.service.rename_person_html(update.effective_user.id, old_name, new_name)
        await self._send_html(update, html)

    # ------------------------------------------------------------------
    # Natural-language message handler
    # ------------------------------------------------------------------
    async def handle_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        assert update.effective_user is not None
        assert update.effective_message is not None
        text = (update.effective_message.text or "").strip()
        if not text:
            return

        user_id = update.effective_user.id

        # Check if we are waiting for a corrected amount, description, or person from an inline button
        if user_id in self._pending_edits:
            field, tx_id, orig_chat_id, orig_msg_id = self._pending_edits[user_id]
            if field == "amount":
                ok, response_html = self.service.update_entry_amount(user_id, tx_id, text)
            elif field == "person":
                ok, response_html = self.service.update_entry_person(user_id, tx_id, text)
            else:
                ok, response_html = self.service.update_entry_description(user_id, tx_id, text)
            if not ok:
                await self._send_html(update, response_html)
                return
            self._pending_edits.pop(user_id, None)
            try:
                await context.bot.edit_message_text(
                    chat_id=orig_chat_id,
                    message_id=orig_msg_id,
                    text=response_html,
                    parse_mode=ParseMode.HTML,
                    reply_markup=self._entry_keyboard(user_id, tx_id),
                )
            except BadRequest:
                pass
            label = {"amount": "amount", "person": "person name"}.get(field, "description")
            await self._send_html(update, f"Updated {label} for <b>#{tx_id}</b>.")
            return

        if update.effective_chat:
            await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)

        result = await self.service.handle_natural_language(user_id, text)
        markup: Optional[InlineKeyboardMarkup] = None
        if result.logged_txs:
            markup = build_batch_keyboard(result.logged_txs)
        elif result.balance_undo is not None:
            markup = build_balance_undo_keyboard(
                result.balance_undo[0], result.balance_undo[1], self.settings.default_currency
            )
        await self._send_response(update, result, reply_markup=markup)

    # ------------------------------------------------------------------
    # Inline button callbacks
    # ------------------------------------------------------------------
    async def handle_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            await self._reject_unauthorized(update)
            return
        query = update.callback_query
        assert query is not None
        assert update.effective_user is not None
        user_id = update.effective_user.id
        data = query.data or ""
        parts = data.split(":", 2)
        action = parts[0]

        if action == "setwal" and len(parts) == 3:
            tx_id = int(parts[1])
            wallet_slug = parts[2]
            try:
                html = self.service.update_entry_wallet(user_id, tx_id, wallet_slug)
            except ValueError as exc:
                await query.answer(str(exc), show_alert=True)
                return
            await query.answer("Wallet updated")
            if html:
                await query.edit_message_text(html, parse_mode=ParseMode.HTML, reply_markup=self._entry_keyboard(user_id, tx_id))
            return

        if action == "flipdir" and len(parts) >= 2:
            tx_id = int(parts[1])
            try:
                flipped = self.service.flip_entry_direction(user_id, tx_id)
            except ValueError as exc:
                await query.answer(str(exc), show_alert=True)
                return
            await query.answer("Direction switched")
            if flipped is not None:
                tx, html = flipped
                await query.edit_message_text(
                    html,
                    parse_mode=ParseMode.HTML,
                    reply_markup=build_entry_keyboard(tx.id, kind=tx.kind),
                )
            return

        if action == "undobal" and len(parts) == 3:
            wallet_slug = parts[1]
            try:
                prev_minor = int(parts[2])
                wb = self.db.set_wallet_balance(user_id, wallet_slug, prev_minor)
            except ValueError as exc:
                await query.answer(str(exc), show_alert=True)
                return
            await query.answer("Balance restored")
            await query.edit_message_text(
                f"<b>Balance restored</b>\n"
                f"<b>{escape(wb.display_name)}:</b> {escape(format_amount(wb.balance_minor, self.settings.default_currency))}",
                parse_mode=ParseMode.HTML,
            )
            return

        await query.answer()

        if action == "menu" and len(parts) >= 2:
            tx_id = int(parts[1])
            html = self.service.render_entry_html(user_id, tx_id)
            if html:
                await query.edit_message_text(html, parse_mode=ParseMode.HTML, reply_markup=self._entry_keyboard(user_id, tx_id))
            return

        if action == "open" and len(parts) >= 2:
            tx_id = int(parts[1])
            html = self.service.render_entry_html(user_id, tx_id)
            if html and query.message:
                await query.message.reply_text(
                    html,
                    parse_mode=ParseMode.HTML,
                    reply_markup=self._entry_keyboard(user_id, tx_id),
                )
            return

        if action == "catmenu" and len(parts) >= 2:
            tx_id = int(parts[1])
            tx = self.db.get_transaction(user_id, tx_id)
            if tx is None:
                await query.edit_message_text("<i>Entry not found or already undone.</i>", parse_mode=ParseMode.HTML)
                return
            await query.edit_message_reply_markup(reply_markup=build_category_keyboard(tx_id, tx.kind))
            return

        if action == "setcat" and len(parts) == 3:
            tx_id = int(parts[1])
            category = parts[2]
            html = self.service.update_entry_category(user_id, tx_id, category)
            if html:
                await query.edit_message_text(html, parse_mode=ParseMode.HTML, reply_markup=self._entry_keyboard(user_id, tx_id))
            return

        if action == "walmenu" and len(parts) >= 2:
            tx_id = int(parts[1])
            tx = self.db.get_transaction(user_id, tx_id)
            if tx is None:
                await query.edit_message_text("<i>Entry not found or already undone.</i>", parse_mode=ParseMode.HTML)
                return
            wallets = self.db.list_wallet_names(user_id)
            allow_iou = tx.kind in {"borrow", "lend"}
            await query.edit_message_reply_markup(
                reply_markup=build_wallet_keyboard(tx_id, wallets, allow_iou=allow_iou)
            )
            return

        if action == "setiou" and len(parts) >= 2:
            tx_id = int(parts[1])
            html = self.service.set_entry_iou_only(user_id, tx_id)
            if html:
                await query.edit_message_text(html, parse_mode=ParseMode.HTML, reply_markup=self._entry_keyboard(user_id, tx_id))
            return

        if action == "amtprompt" and len(parts) >= 2:
            tx_id = int(parts[1])
            if query.message:
                self._pending_edits[user_id] = ("amount", tx_id, query.message.chat_id, query.message.message_id)
                cancel_kb = InlineKeyboardMarkup(
                    [[InlineKeyboardButton("Cancel", callback_data=f"editcancel:{tx_id}")]]
                )
                await query.edit_message_reply_markup(reply_markup=cancel_kb)
                await query.message.reply_text(
                    f"Send the new amount for <b>#{tx_id}</b> (e.g. <code>250</code>):",
                    parse_mode=ParseMode.HTML,
                )
            return

        if action == "descprompt" and len(parts) >= 2:
            tx_id = int(parts[1])
            if query.message:
                self._pending_edits[user_id] = ("description", tx_id, query.message.chat_id, query.message.message_id)
                cancel_kb = InlineKeyboardMarkup(
                    [[InlineKeyboardButton("Cancel", callback_data=f"editcancel:{tx_id}")]]
                )
                await query.edit_message_reply_markup(reply_markup=cancel_kb)
                await query.message.reply_text(
                    f"Send the new description for <b>#{tx_id}</b> (e.g. <code>Vegetables</code> or <code>RUET to aunt's home</code>):",
                    parse_mode=ParseMode.HTML,
                )
            return

        if action == "personprompt" and len(parts) >= 2:
            tx_id = int(parts[1])
            if query.message:
                self._pending_edits[user_id] = ("person", tx_id, query.message.chat_id, query.message.message_id)
                cancel_kb = InlineKeyboardMarkup(
                    [[InlineKeyboardButton("Cancel", callback_data=f"editcancel:{tx_id}")]]
                )
                await query.edit_message_reply_markup(reply_markup=cancel_kb)
                await query.message.reply_text(
                    f"Send the new person name for <b>#{tx_id}</b> (e.g. <code>Tanvir Siam</code>):",
                    parse_mode=ParseMode.HTML,
                )
            return

        if action in {"amtcancel", "editcancel"} and len(parts) >= 2:
            tx_id = int(parts[1])
            self._pending_edits.pop(user_id, None)
            await query.edit_message_reply_markup(reply_markup=self._entry_keyboard(user_id, tx_id))
            return

        if action == "undo" and len(parts) >= 2:
            tx_id = int(parts[1])
            self._pending_edits.pop(user_id, None)
            html = self.service.undo_entry(user_id, tx_id)
            if html:
                await query.edit_message_text(
                    html,
                    parse_mode=ParseMode.HTML,
                    reply_markup=build_restore_keyboard(tx_id),
                )
            return

        if action == "restore" and len(parts) >= 2:
            tx_id = int(parts[1])
            html = self.service.restore_entry(user_id, tx_id)
            if html:
                await query.edit_message_text(
                    html,
                    parse_mode=ParseMode.HTML,
                    reply_markup=self._entry_keyboard(user_id, tx_id),
                )
            return

        if action == "undoall" and len(parts) >= 2:
            tx_ids = [int(x) for x in parts[1].split(",") if x.isdigit()]
            count = 0
            for tid in tx_ids:
                if self.db.soft_delete_transaction(user_id, tid) is not None:
                    count += 1
            kb = InlineKeyboardMarkup(
                [[InlineKeyboardButton("Restore All", callback_data=f"restoreall:{parts[1]}")]]
            )
            await query.edit_message_text(
                f"<i>Undone {count} entries. Tap Restore All to bring them back.</i>",
                parse_mode=ParseMode.HTML,
                reply_markup=kb,
            )
            return

        if action == "restoreall" and len(parts) >= 2:
            tx_ids = [int(x) for x in parts[1].split(",") if x.isdigit()]
            restored: list[TransactionRecord] = []
            for tid in tx_ids:
                tx = self.db.restore_transaction(user_id, tid)
                if tx is not None:
                    restored.append(tx)
            if restored:
                from .formatter import format_logged_batch

                bal_map = {w.id: w for w in self.db.get_wallet_balances(user_id)}
                html = format_logged_batch(restored, bal_map, self.settings.default_currency)
                await query.edit_message_text(
                    html,
                    parse_mode=ParseMode.HTML,
                    reply_markup=build_batch_keyboard(restored),
                )
            return

    # ------------------------------------------------------------------
    # Application builder
    # ------------------------------------------------------------------
    def build_application(self) -> Application:
        async def post_init(app: Application) -> None:
            commands = [
                BotCommand("balance", "Wallet balances table"),
                BotCommand("summary", "Spending & income summary"),
                BotCommand("record", "Detailed records (day/week/month/date)"),
                BotCommand("export", "Export detailed CSV (all/month/week/date)"),
                BotCommand("recent", "Recent transactions table"),
                BotCommand("debts", "Money you owe & owed to you"),
                BotCommand("person", "Detailed debt log for one person"),
                BotCommand("edit", "Edit entry person, amount, or desc"),
                BotCommand("rename", "Rename/merge a person across debts"),
                BotCommand("setbalance", "Set a wallet's balance"),
                BotCommand("addwallet", "Add a new wallet"),
                BotCommand("desc", "Edit an entry's description"),
                BotCommand("undo", "Undo last logged entry"),
                BotCommand("backup", "Backup database & send .db file"),
                BotCommand("reminder", "Configure daily 11 PM reminder"),
                BotCommand("status", "Check DB & Ollama health"),
                BotCommand("help", "Show usage examples"),
            ]
            await app.bot.set_my_commands(commands)
            ok, msg = await self.parser.check_health()
            if ok:
                logger.info(msg)
            else:
                logger.warning(msg)
            self._scheduler = DailyScheduler(
                settings=self.settings,
                db=self.db,
                service=self.service,
                bot=app.bot,
            )
            self._scheduler.start()

        async def post_shutdown(app: Application) -> None:
            if self._scheduler is not None:
                await self._scheduler.stop()
            await self.parser.aclose()
            self.db.close()

        app = (
            Application.builder()
            .token(self.settings.telegram_bot_token)
            .post_init(post_init)
            .post_shutdown(post_shutdown)
            .build()
        )

        app.add_handler(CommandHandler(["start", "help"], self.cmd_start))
        app.add_handler(CommandHandler(["balance", "balances", "wallets"], self.cmd_balance))
        app.add_handler(CommandHandler("summary", self.cmd_summary))
        app.add_handler(CommandHandler(["record", "records"], self.cmd_record))
        app.add_handler(CommandHandler(["export", "csv"], self.cmd_export))
        app.add_handler(CommandHandler(["recent", "table"], self.cmd_recent))
        app.add_handler(CommandHandler(["debts", "owe"], self.cmd_debts))
        app.add_handler(CommandHandler(["person", "personlog"], self.cmd_person))
        app.add_handler(CommandHandler("edit", self.cmd_edit))
        app.add_handler(CommandHandler("rename", self.cmd_rename))
        app.add_handler(CommandHandler("setbalance", self.cmd_setbalance))
        app.add_handler(CommandHandler("addwallet", self.cmd_addwallet))
        app.add_handler(CommandHandler(["desc", "description"], self.cmd_desc))
        app.add_handler(CommandHandler("undo", self.cmd_undo))
        app.add_handler(CommandHandler("backup", self.cmd_backup))
        app.add_handler(CommandHandler("reminder", self.cmd_reminder))
        app.add_handler(CommandHandler("status", self.cmd_status))
        app.add_handler(CallbackQueryHandler(self.handle_callback))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_text))

        return app
