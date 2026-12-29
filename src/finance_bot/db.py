"""SQLite persistence and deterministic financial math engine."""

from __future__ import annotations

import calendar
import re
import sqlite3
import threading
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Literal, Optional
from zoneinfo import ZoneInfo

from .models import (
    CategorySummaryRow,
    DEFAULT_WALLETS,
    DebtActivityRow,
    DebtSummaryRow,
    PeriodSummary,
    PeriodType,
    TransactionKind,
    TransactionRecord,
    WalletBalance,
)

WALLET_ALIASES: dict[str, str] = {
    "cash": "cash",
    "pocket": "cash",
    "hand": "cash",
    "in hand": "cash",
    "bkash": "bkash",
    "b-kash": "bkash",
    "b kash": "bkash",
    "bikash": "bkash",
    "nagad": "nagad",
    "nogod": "nagad",
    "bank": "bank",
    "bank account": "bank",
    "card": "bank",
    "debit": "bank",
    "debit card": "bank",
}


def normalize_wallet_slug(name: str) -> str:
    """Normalize a user-provided wallet name to a canonical lowercase slug."""
    cleaned = " ".join(name.strip().lower().split())
    if cleaned in WALLET_ALIASES:
        return WALLET_ALIASES[cleaned]
    return cleaned.replace(" ", "_")


def format_person_name(name: str) -> str:
    """Normalize a person's name so every word starts with a capital letter ('tanvir siam' -> 'Tanvir Siam')."""
    words = [w for w in name.strip().split() if w]
    return " ".join(w[0].upper() + w[1:] for w in words)


def resolve_period(
    period: PeriodType,
    today: date,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> tuple[Optional[str], Optional[str], str]:
    """Resolve a named or custom period into (date_from_iso, date_to_iso, label)."""
    if period == "today":
        iso = today.isoformat()
        return iso, iso, f"Today ({iso})"
    if period == "yesterday":
        y = today - timedelta(days=1)
        iso = y.isoformat()
        return iso, iso, f"Yesterday ({iso})"
    if period == "this_week":
        start = today - timedelta(days=today.weekday())
        return start.isoformat(), today.isoformat(), f"This Week ({start.isoformat()} to {today.isoformat()})"
    if period == "last_7_days":
        start = today - timedelta(days=6)
        return start.isoformat(), today.isoformat(), f"Last 7 Days ({start.isoformat()} to {today.isoformat()})"
    if period == "this_month":
        start = today.replace(day=1)
        return start.isoformat(), today.isoformat(), today.strftime("%B %Y")
    if period == "last_month":
        first_this = today.replace(day=1)
        last_prev = first_this - timedelta(days=1)
        first_prev = last_prev.replace(day=1)
        return first_prev.isoformat(), last_prev.isoformat(), first_prev.strftime("%B %Y")
    if period == "this_year":
        start = today.replace(month=1, day=1)
        return start.isoformat(), today.isoformat(), str(today.year)
    if period == "custom":
        label_from = date_from or "..."
        label_to = date_to or "..."
        return date_from, date_to, f"{label_from} to {label_to}"
    return None, None, "All Time"


_MONTH_NAMES: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_ISO_YMD_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_ISO_YM_RE = re.compile(r"^(\d{4})-(\d{1,2})$")
_DMY_RE = re.compile(r"^(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?$")
_D_MON_RE = re.compile(r"^(\d{1,2})\s+([A-Za-z]+)(?:\s+(\d{4}))?$")
_MON_D_RE = re.compile(r"^([A-Za-z]+)\s+(\d{1,2})(?:,?\s+(\d{4}))?$")


def parse_record_scope(raw: Optional[str], today: date) -> tuple[Optional[str], Optional[str], str]:
    """Parse '/record <scope>' argument into (date_from_iso, date_to_iso, label)."""
    cleaned = " ".join((raw or "day").strip().split())
    low = cleaned.lower()

    named_map: dict[str, PeriodType] = {
        "day": "today",
        "today": "today",
        "yesterday": "yesterday",
        "week": "this_week",
        "this_week": "this_week",
        "this week": "this_week",
        "7d": "last_7_days",
        "last_7_days": "last_7_days",
        "month": "this_month",
        "this_month": "this_month",
        "this month": "this_month",
        "last_month": "last_month",
        "last month": "last_month",
        "year": "this_year",
        "this_year": "this_year",
        "this year": "this_year",
        "all": "all",
    }
    if low in named_map:
        return resolve_period(named_map[low], today)

    # YYYY-MM-DD
    m = _ISO_YMD_RE.match(cleaned)
    if m:
        d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        iso = d.isoformat()
        return iso, iso, d.strftime("%d %b %Y (%a)")

    # YYYY-MM (whole month)
    m = _ISO_YM_RE.match(cleaned)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        last_day = calendar.monthrange(y, mo)[1]
        start = date(y, mo, 1)
        end = date(y, mo, last_day)
        return start.isoformat(), end.isoformat(), start.strftime("%B %Y")

    # DD-MM-YYYY, DD/MM/YYYY, DD-MM, DD/MM
    m = _DMY_RE.match(cleaned)
    if m:
        day_num, mo_num = int(m.group(1)), int(m.group(2))
        y_str = m.group(3)
        if y_str is None:
            year_num = today.year
        elif len(y_str) == 2:
            year_num = 2000 + int(y_str)
        else:
            year_num = int(y_str)
        d = date(year_num, mo_num, day_num)
        iso = d.isoformat()
        return iso, iso, d.strftime("%d %b %Y (%a)")

    # "25 dec" / "25 dec 2026"
    m = _D_MON_RE.match(cleaned)
    if m and m.group(2).lower() in _MONTH_NAMES:
        d = date(int(m.group(3) or today.year), _MONTH_NAMES[m.group(2).lower()], int(m.group(1)))
        iso = d.isoformat()
        return iso, iso, d.strftime("%d %b %Y (%a)")

    # "dec 25" / "dec 25 2026"
    m = _MON_D_RE.match(cleaned)
    if m and m.group(1).lower() in _MONTH_NAMES:
        d = date(int(m.group(3) or today.year), _MONTH_NAMES[m.group(1).lower()], int(m.group(2)))
        iso = d.isoformat()
        return iso, iso, d.strftime("%d %b %Y (%a)")

    raise ValueError(
        f"Unrecognized date/period '{cleaned}'. "
        "Use: day, yesterday, week, month, last_month, year, all, or a date like 2026-12-25, 25-12-2026, 25/12, 25 dec, or 2026-11."
    )


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS wallets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    display_name TEXT NOT NULL,
    initial_balance_minor INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE(user_id, name)
);

CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('expense', 'income', 'transfer', 'borrow', 'lend', 'repay', 'collect')),
    amount_minor INTEGER NOT NULL CHECK(amount_minor > 0),
    currency TEXT NOT NULL DEFAULT 'BDT',
    category TEXT NOT NULL DEFAULT 'Other',
    description TEXT NOT NULL DEFAULT '',
    wallet_id INTEGER REFERENCES wallets(id),
    to_wallet_id INTEGER REFERENCES wallets(id),
    affects_wallet INTEGER NOT NULL DEFAULT 1 CHECK(affects_wallet IN (0, 1)),
    counterparty TEXT,
    occurred_at TEXT NOT NULL,
    raw_text TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    deleted_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_tx_user_date
    ON transactions(user_id, occurred_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_tx_user_kind
    ON transactions(user_id, kind);
CREATE INDEX IF NOT EXISTS idx_tx_user_counterparty
    ON transactions(user_id, lower(counterparty));

CREATE TABLE IF NOT EXISTS user_preferences (
    user_id INTEGER PRIMARY KEY,
    chat_id INTEGER NOT NULL,
    reminder_enabled INTEGER,
    reminder_time TEXT,
    updated_at TEXT NOT NULL
);
"""

_TX_SELECT = """
SELECT
    t.id,
    t.user_id,
    t.kind,
    t.amount_minor,
    t.currency,
    t.category,
    t.description,
    t.wallet_id,
    w1.name AS wallet_name,
    w1.display_name AS wallet_display,
    t.to_wallet_id,
    w2.name AS to_wallet_name,
    w2.display_name AS to_wallet_display,
    t.affects_wallet,
    t.counterparty,
    t.occurred_at,
    t.raw_text,
    t.created_at,
    t.deleted_at
FROM transactions t
LEFT JOIN wallets w1 ON w1.id = t.wallet_id
LEFT JOIN wallets w2 ON w2.id = t.to_wallet_id
"""


class FinanceDB:
    """Thread-safe SQLite database wrapper for personal finance tracking."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        default_currency: str = "BDT",
        default_wallet: str = "cash",
        timezone: str = "Asia/Dhaka",
    ) -> None:
        self.db_path = str(db_path)
        self.default_currency = default_currency
        self.default_wallet = normalize_wallet_slug(default_wallet)
        self.tzinfo = ZoneInfo(timezone)
        self._lock = threading.RLock()

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA busy_timeout = 5000;")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _now_iso(self) -> str:
        return datetime.now(self.tzinfo).isoformat(timespec="seconds")

    def today(self) -> date:
        return datetime.now(self.tzinfo).date()

    # ------------------------------------------------------------------
    # Wallets
    # ------------------------------------------------------------------
    def ensure_user_wallets(self, user_id: int) -> None:
        now = self._now_iso()
        with self._lock:
            for slug, display in DEFAULT_WALLETS:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO wallets (user_id, name, display_name, initial_balance_minor, created_at)
                    VALUES (?, ?, ?, 0, ?)
                    """,
                    (user_id, slug, display, now),
                )
            self._conn.commit()

    def add_wallet(
        self,
        user_id: int,
        display_name: str,
        initial_balance_minor: int = 0,
    ) -> WalletBalance:
        self.ensure_user_wallets(user_id)
        cleaned_display = " ".join(display_name.strip().split())
        if not cleaned_display:
            raise ValueError("Wallet name cannot be empty.")
        slug = normalize_wallet_slug(cleaned_display)
        now = self._now_iso()
        with self._lock:
            existing = self._conn.execute(
                "SELECT id FROM wallets WHERE user_id = ? AND name = ?",
                (user_id, slug),
            ).fetchone()
            if existing is not None:
                raise ValueError(f"Wallet '{cleaned_display}' already exists.")
            cur = self._conn.execute(
                """
                INSERT INTO wallets (user_id, name, display_name, initial_balance_minor, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, slug, cleaned_display, initial_balance_minor, now),
            )
            self._conn.commit()
            wallet_id = int(cur.lastrowid)
        return self.get_wallet_balance_by_id(user_id, wallet_id)

    def _resolve_wallet_row(self, user_id: int, wallet_name: Optional[str]) -> sqlite3.Row:
        self.ensure_user_wallets(user_id)
        if not wallet_name or wallet_name.strip().lower() in {"default", "none", "null", "unknown", "unspecified"}:
            slug = self.default_wallet
        else:
            raw_slug = " ".join(wallet_name.strip().lower().split()).replace(" ", "_")
            # Check exact custom wallet first before alias mapping
            row = self._conn.execute(
                "SELECT * FROM wallets WHERE user_id = ? AND (name = ? OR lower(display_name) = ?)",
                (user_id, raw_slug, wallet_name.strip().lower()),
            ).fetchone()
            if row is not None:
                return row
            slug = normalize_wallet_slug(wallet_name)

        row = self._conn.execute(
            "SELECT * FROM wallets WHERE user_id = ? AND name = ?",
            (user_id, slug),
        ).fetchone()
        if row is not None:
            return row
        raise ValueError(f"Unknown wallet '{wallet_name}'. Use /addwallet {wallet_name} to create it.")

    def list_wallet_names(self, user_id: int) -> list[tuple[str, str]]:
        self.ensure_user_wallets(user_id)
        with self._lock:
            rows = self._conn.execute(
                "SELECT name, display_name FROM wallets WHERE user_id = ? ORDER BY id ASC",
                (user_id,),
            ).fetchall()
        return [(str(r["name"]), str(r["display_name"])) for r in rows]

    def get_wallet_balances(self, user_id: int) -> list[WalletBalance]:
        self.ensure_user_wallets(user_id)
        sql = """
        SELECT
            w.id,
            w.name,
            w.display_name,
            w.initial_balance_minor,
            w.initial_balance_minor + COALESCE((
                SELECT SUM(
                    CASE
                        WHEN t.kind = 'income' AND t.wallet_id = w.id THEN t.amount_minor
                        WHEN t.kind = 'expense' AND t.wallet_id = w.id THEN -t.amount_minor
                        WHEN t.kind = 'transfer' AND t.wallet_id = w.id THEN -t.amount_minor
                        WHEN t.kind = 'transfer' AND t.to_wallet_id = w.id THEN t.amount_minor
                        WHEN t.kind = 'borrow' AND t.wallet_id = w.id AND t.affects_wallet = 1 THEN t.amount_minor
                        WHEN t.kind = 'lend' AND t.wallet_id = w.id AND t.affects_wallet = 1 THEN -t.amount_minor
                        WHEN t.kind = 'repay' AND t.wallet_id = w.id AND t.affects_wallet = 1 THEN -t.amount_minor
                        WHEN t.kind = 'collect' AND t.wallet_id = w.id AND t.affects_wallet = 1 THEN t.amount_minor
                        ELSE 0
                    END
                )
                FROM transactions t
                WHERE t.user_id = w.user_id
                  AND t.deleted_at IS NULL
                  AND (t.wallet_id = w.id OR t.to_wallet_id = w.id)
            ), 0) AS balance_minor
        FROM wallets w
        WHERE w.user_id = ?
        ORDER BY w.id ASC
        """
        with self._lock:
            rows = self._conn.execute(sql, (user_id,)).fetchall()
        return [
            WalletBalance(
                id=int(r["id"]),
                name=str(r["name"]),
                display_name=str(r["display_name"]),
                initial_balance_minor=int(r["initial_balance_minor"]),
                balance_minor=int(r["balance_minor"]),
            )
            for r in rows
        ]

    def get_wallet_balance_by_id(self, user_id: int, wallet_id: int) -> WalletBalance:
        for wb in self.get_wallet_balances(user_id):
            if wb.id == wallet_id:
                return wb
        raise ValueError(f"Wallet id {wallet_id} not found.")

    def set_wallet_balance(
        self,
        user_id: int,
        wallet_name: str,
        target_balance_minor: int,
    ) -> WalletBalance:
        """Adjust a wallet's initial balance so its computed balance equals target_balance_minor."""
        with self._lock:
            wallet_row = self._resolve_wallet_row(user_id, wallet_name)
            wallet_id = int(wallet_row["id"])
            current = self.get_wallet_balance_by_id(user_id, wallet_id)
            ledger_delta = current.balance_minor - current.initial_balance_minor
            new_initial = target_balance_minor - ledger_delta
            self._conn.execute(
                "UPDATE wallets SET initial_balance_minor = ? WHERE id = ? AND user_id = ?",
                (new_initial, wallet_id, user_id),
            )
            self._conn.commit()
        return self.get_wallet_balance_by_id(user_id, wallet_id)

    # ------------------------------------------------------------------
    # Transactions (CRUD + Undo / Restore)
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_tx(row: sqlite3.Row) -> TransactionRecord:
        return TransactionRecord(
            id=int(row["id"]),
            user_id=int(row["user_id"]),
            kind=row["kind"],
            amount_minor=int(row["amount_minor"]),
            currency=str(row["currency"]),
            category=str(row["category"]),
            description=str(row["description"]),
            wallet_id=int(row["wallet_id"]) if row["wallet_id"] is not None else None,
            wallet_name=str(row["wallet_name"]) if row["wallet_name"] is not None else None,
            wallet_display=str(row["wallet_display"]) if row["wallet_display"] is not None else None,
            to_wallet_id=int(row["to_wallet_id"]) if row["to_wallet_id"] is not None else None,
            to_wallet_name=str(row["to_wallet_name"]) if row["to_wallet_name"] is not None else None,
            to_wallet_display=str(row["to_wallet_display"]) if row["to_wallet_display"] is not None else None,
            affects_wallet=bool(row["affects_wallet"]),
            counterparty=format_person_name(str(row["counterparty"])) if row["counterparty"] is not None else None,
            occurred_at=str(row["occurred_at"]),
            raw_text=str(row["raw_text"]),
            created_at=str(row["created_at"]),
            deleted_at=str(row["deleted_at"]) if row["deleted_at"] is not None else None,
        )

    def add_transaction(
        self,
        user_id: int,
        *,
        kind: TransactionKind,
        amount_minor: int,
        category: str = "Other",
        description: str = "",
        wallet_name: Optional[str] = None,
        to_wallet_name: Optional[str] = None,
        affects_wallet: bool = True,
        counterparty: Optional[str] = None,
        occurred_at: Optional[str] = None,
        raw_text: str = "",
        currency: Optional[str] = None,
    ) -> TransactionRecord:
        if amount_minor <= 0:
            raise ValueError("Amount must be greater than zero.")

        with self._lock:
            self.ensure_user_wallets(user_id)

            wallet_id: Optional[int] = None
            to_wallet_id: Optional[int] = None

            if kind == "transfer":
                affects_wallet = True
                w_from = self._resolve_wallet_row(user_id, wallet_name)
                if not to_wallet_name:
                    raise ValueError("Transfer requires a destination wallet.")
                w_to = self._resolve_wallet_row(user_id, to_wallet_name)
                if int(w_from["id"]) == int(w_to["id"]):
                    raise ValueError("Source and destination wallets must be different.")
                wallet_id = int(w_from["id"])
                to_wallet_id = int(w_to["id"])
                category = "Transfer"
            elif kind in {"expense", "income"}:
                affects_wallet = True
                w = self._resolve_wallet_row(user_id, wallet_name)
                wallet_id = int(w["id"])
            elif kind in {"borrow", "lend", "repay", "collect"}:
                if not counterparty or not counterparty.strip():
                    raise ValueError(f"'{kind}' requires a person/counterparty name.")
                counterparty = format_person_name(counterparty)
                if kind in {"repay", "collect"}:
                    affects_wallet = True
                if affects_wallet:
                    w = self._resolve_wallet_row(user_id, wallet_name)
                    wallet_id = int(w["id"])
                else:
                    wallet_id = None
                if not category or category == "Other":
                    category = "Debt"
            else:
                raise ValueError(f"Unsupported transaction kind: {kind}")

            tx_date = occurred_at or self.today().isoformat()
            now = self._now_iso()
            cur = self._conn.execute(
                """
                INSERT INTO transactions (
                    user_id, kind, amount_minor, currency, category, description,
                    wallet_id, to_wallet_id, affects_wallet, counterparty,
                    occurred_at, raw_text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    kind,
                    amount_minor,
                    currency or self.default_currency,
                    category.strip().title() if category else "Other",
                    description.strip(),
                    wallet_id,
                    to_wallet_id,
                    1 if affects_wallet else 0,
                    counterparty,
                    tx_date,
                    raw_text,
                    now,
                ),
            )
            self._conn.commit()
            tx_id = int(cur.lastrowid)

        record = self.get_transaction(user_id, tx_id)
        assert record is not None
        return record

    def get_transaction(
        self,
        user_id: int,
        tx_id: int,
        *,
        include_deleted: bool = False,
    ) -> Optional[TransactionRecord]:
        sql = f"{_TX_SELECT} WHERE t.user_id = ? AND t.id = ?"
        if not include_deleted:
            sql += " AND t.deleted_at IS NULL"
        with self._lock:
            row = self._conn.execute(sql, (user_id, tx_id)).fetchone()
        return self._row_to_tx(row) if row is not None else None

    def get_latest_transaction(self, user_id: int) -> Optional[TransactionRecord]:
        sql = f"{_TX_SELECT} WHERE t.user_id = ? AND t.deleted_at IS NULL ORDER BY t.id DESC LIMIT 1"
        with self._lock:
            row = self._conn.execute(sql, (user_id,)).fetchone()
        return self._row_to_tx(row) if row is not None else None

    def update_transaction(
        self,
        user_id: int,
        tx_id: int,
        *,
        category: Optional[str] = None,
        wallet_name: Optional[str] = None,
        to_wallet_name: Optional[str] = None,
        amount_minor: Optional[int] = None,
        description: Optional[str] = None,
        counterparty: Optional[str] = None,
        affects_wallet: Optional[bool] = None,
    ) -> Optional[TransactionRecord]:
        with self._lock:
            existing = self.get_transaction(user_id, tx_id, include_deleted=False)
            if existing is None:
                return None

            updates: list[str] = []
            params: list[object] = []

            if category is not None:
                updates.append("category = ?")
                params.append(category.strip().title())

            if wallet_name is not None:
                w = self._resolve_wallet_row(user_id, wallet_name)
                if existing.kind == "transfer" and existing.to_wallet_id == int(w["id"]):
                    raise ValueError("Source and destination wallets cannot be the same.")
                updates.append("wallet_id = ?")
                params.append(int(w["id"]))
                if not existing.affects_wallet:
                    updates.append("affects_wallet = 1")

            if to_wallet_name is not None:
                if existing.kind != "transfer":
                    raise ValueError("Only transfers have a destination wallet.")
                w_to = self._resolve_wallet_row(user_id, to_wallet_name)
                if existing.wallet_id == int(w_to["id"]):
                    raise ValueError("Source and destination wallets cannot be the same.")
                updates.append("to_wallet_id = ?")
                params.append(int(w_to["id"]))

            if amount_minor is not None:
                if amount_minor <= 0:
                    raise ValueError("Amount must be greater than zero.")
                updates.append("amount_minor = ?")
                params.append(amount_minor)

            if description is not None:
                updates.append("description = ?")
                params.append(description.strip())

            if counterparty is not None:
                if existing.kind not in {"borrow", "lend", "repay", "collect"}:
                    raise ValueError("Only debt entries have a person name.")
                formatted_person = format_person_name(counterparty)
                if not formatted_person:
                    raise ValueError("Person name cannot be empty.")
                updates.append("counterparty = ?")
                params.append(formatted_person)

            if affects_wallet is not None and wallet_name is None:
                updates.append("affects_wallet = ?")
                params.append(1 if affects_wallet else 0)
                if not affects_wallet:
                    updates.append("wallet_id = NULL")
                elif existing.wallet_id is None:
                    w = self._resolve_wallet_row(user_id, None)
                    updates.append("wallet_id = ?")
                    params.append(int(w["id"]))

            if updates:
                params.extend([user_id, tx_id])
                self._conn.execute(
                    f"UPDATE transactions SET {', '.join(updates)} WHERE user_id = ? AND id = ? AND deleted_at IS NULL",
                    params,
                )
                self._conn.commit()

        return self.get_transaction(user_id, tx_id)

    def rename_counterparty(self, user_id: int, old_name: str, new_name: str) -> tuple[str, int]:
        """Bulk-rename or merge a counterparty across all active debt entries. Returns (canonical_new_name, updated_rows)."""
        old_clean = " ".join(old_name.strip().split())
        new_clean = format_person_name(new_name)
        if not old_clean or not new_clean:
            raise ValueError("Both old and new person names are required.")
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE transactions
                SET counterparty = ?
                WHERE user_id = ?
                  AND deleted_at IS NULL
                  AND kind IN ('borrow', 'lend', 'repay', 'collect')
                  AND lower(trim(counterparty)) = lower(trim(?))
                """,
                (new_clean, user_id, old_clean),
            )
            self._conn.commit()
            return new_clean, int(cur.rowcount)

    def flip_debt_direction(self, user_id: int, tx_id: int) -> Optional[TransactionRecord]:
        """Flip debt direction: borrow <-> lend, repay <-> collect."""
        flip_map: dict[str, str] = {
            "borrow": "lend",
            "lend": "borrow",
            "repay": "collect",
            "collect": "repay",
        }
        with self._lock:
            existing = self.get_transaction(user_id, tx_id, include_deleted=False)
            if existing is None:
                return None
            new_kind = flip_map.get(existing.kind)
            if new_kind is None:
                raise ValueError("Only debt entries can flip direction.")
            self._conn.execute(
                "UPDATE transactions SET kind = ? WHERE user_id = ? AND id = ? AND deleted_at IS NULL",
                (new_kind, user_id, tx_id),
            )
            self._conn.commit()
        return self.get_transaction(user_id, tx_id)

    def soft_delete_transaction(self, user_id: int, tx_id: int) -> Optional[TransactionRecord]:
        now = self._now_iso()
        with self._lock:
            existing = self.get_transaction(user_id, tx_id, include_deleted=False)
            if existing is None:
                return None
            self._conn.execute(
                "UPDATE transactions SET deleted_at = ? WHERE user_id = ? AND id = ? AND deleted_at IS NULL",
                (now, user_id, tx_id),
            )
            self._conn.commit()
        return self.get_transaction(user_id, tx_id, include_deleted=True)

    def restore_transaction(self, user_id: int, tx_id: int) -> Optional[TransactionRecord]:
        with self._lock:
            existing = self.get_transaction(user_id, tx_id, include_deleted=True)
            if existing is None or existing.deleted_at is None:
                return None
            self._conn.execute(
                "UPDATE transactions SET deleted_at = NULL WHERE user_id = ? AND id = ?",
                (user_id, tx_id),
            )
            self._conn.commit()
        return self.get_transaction(user_id, tx_id)

    # ------------------------------------------------------------------
    # Deterministic Queries & Summaries
    # ------------------------------------------------------------------
    def query_transactions(
        self,
        user_id: int,
        *,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        category: Optional[str] = None,
        wallet_name: Optional[str] = None,
        kind: Optional[TransactionKind] = None,
        person: Optional[str] = None,
        limit: Optional[int] = 20,
        ascending: bool = False,
    ) -> list[TransactionRecord]:
        clauses = ["t.user_id = ?", "t.deleted_at IS NULL"]
        params: list[object] = [user_id]

        if date_from:
            clauses.append("t.occurred_at >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("t.occurred_at <= ?")
            params.append(date_to)
        if category:
            clauses.append("lower(t.category) = lower(?)")
            params.append(category.strip())
        if wallet_name:
            slug = normalize_wallet_slug(wallet_name)
            clauses.append(
                "(lower(w1.name) = ? OR lower(w1.display_name) = lower(?) "
                "OR lower(w2.name) = ? OR lower(w2.display_name) = lower(?))"
            )
            params.extend([slug, wallet_name.strip(), slug, wallet_name.strip()])
        if kind:
            clauses.append("t.kind = ?")
            params.append(kind)
        if person:
            clauses.append("lower(t.counterparty) LIKE lower(?)")
            params.append(f"%{person.strip()}%")

        order_dir = "ASC" if ascending else "DESC"
        sql = (
            f"{_TX_SELECT} "
            f"WHERE {' AND '.join(clauses)} "
            f"ORDER BY t.occurred_at {order_dir}, t.id {order_dir}"
        )
        if limit is not None:
            params.append(max(1, min(limit, 500)))
            sql += " LIMIT ?"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_tx(r) for r in rows]

    def get_period_summary(
        self,
        user_id: int,
        *,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        period_label: str = "Summary",
        category: Optional[str] = None,
        wallet_name: Optional[str] = None,
    ) -> PeriodSummary:
        clauses = ["t.user_id = ?", "t.deleted_at IS NULL", "t.kind IN ('expense', 'income')"]
        params: list[object] = [user_id]

        if date_from:
            clauses.append("t.occurred_at >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("t.occurred_at <= ?")
            params.append(date_to)
        if category:
            clauses.append("lower(t.category) = lower(?)")
            params.append(category.strip())
        if wallet_name:
            slug = normalize_wallet_slug(wallet_name)
            clauses.append("(lower(w.name) = ? OR lower(w.display_name) = lower(?))")
            params.extend([slug, wallet_name.strip()])

        sql = f"""
        SELECT
            t.kind,
            t.category,
            SUM(t.amount_minor) AS total_minor,
            COUNT(*) AS tx_count
        FROM transactions t
        LEFT JOIN wallets w ON w.id = t.wallet_id
        WHERE {' AND '.join(clauses)}
        GROUP BY t.kind, t.category
        ORDER BY total_minor DESC, t.category ASC
        """
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        total_income = 0
        total_expense = 0
        tx_count = 0
        expense_cats: list[CategorySummaryRow] = []
        income_cats: list[CategorySummaryRow] = []

        for r in rows:
            amount = int(r["total_minor"])
            cnt = int(r["tx_count"])
            tx_count += cnt
            row_obj = CategorySummaryRow(category=str(r["category"]), total_minor=amount, count=cnt)
            if r["kind"] == "expense":
                total_expense += amount
                expense_cats.append(row_obj)
            elif r["kind"] == "income":
                total_income += amount
                income_cats.append(row_obj)

        # Also summarize debt activity (lend, borrow, repay, collect) in the same period
        debt_clauses = [
            "t.user_id = ?",
            "t.deleted_at IS NULL",
            "t.kind IN ('borrow', 'lend', 'repay', 'collect')",
        ]
        debt_params: list[object] = [user_id]
        if date_from:
            debt_clauses.append("t.occurred_at >= ?")
            debt_params.append(date_from)
        if date_to:
            debt_clauses.append("t.occurred_at <= ?")
            debt_params.append(date_to)
        if category:
            debt_clauses.append("lower(t.category) = lower(?)")
            debt_params.append(category.strip())
        if wallet_name:
            slug = normalize_wallet_slug(wallet_name)
            debt_clauses.append("(lower(w.name) = ? OR lower(w.display_name) = lower(?))")
            debt_params.extend([slug, wallet_name.strip()])

        debt_sql = f"""
        SELECT
            t.kind,
            COALESCE(NULLIF(TRIM(t.counterparty), ''), 'Unknown') AS person,
            SUM(t.amount_minor) AS total_minor,
            COUNT(*) AS tx_count
        FROM transactions t
        LEFT JOIN wallets w ON w.id = t.wallet_id
        WHERE {' AND '.join(debt_clauses)}
        GROUP BY t.kind, lower(trim(COALESCE(t.counterparty, '')))
        ORDER BY total_minor DESC
        """
        with self._lock:
            debt_rows_raw = self._conn.execute(debt_sql, debt_params).fetchall()

        debt_by_kind_people: dict[str, list[str]] = {}
        debt_by_kind_total: dict[str, int] = {}
        debt_by_kind_count: dict[str, int] = {}
        for r in debt_rows_raw:
            k = str(r["kind"])
            person = format_person_name(str(r["person"]))
            amt = int(r["total_minor"])
            cnt = int(r["tx_count"])
            tx_count += cnt
            debt_by_kind_total[k] = debt_by_kind_total.get(k, 0) + amt
            debt_by_kind_count[k] = debt_by_kind_count.get(k, 0) + cnt
            debt_by_kind_people.setdefault(k, []).append(person)

        kind_titles = {
            "lend": "Lent",
            "borrow": "Borrowed",
            "repay": "Repaid",
            "collect": "Collected",
        }
        debt_activity: list[DebtActivityRow] = []
        for k in ("lend", "borrow", "repay", "collect"):
            if k not in debt_by_kind_total:
                continue
            people = debt_by_kind_people[k]
            if len(people) <= 2:
                who = ", ".join(people)
            else:
                who = f"{len(people)} people"
            debt_activity.append(
                DebtActivityRow(
                    kind=k,  # type: ignore[arg-type]
                    label=f"{kind_titles[k]} ({who})",
                    total_minor=debt_by_kind_total[k],
                    count=debt_by_kind_count[k],
                )
            )

        return PeriodSummary(
            period_label=period_label,
            date_from=date_from,
            date_to=date_to,
            total_income_minor=total_income,
            total_expense_minor=total_expense,
            net_minor=total_income - total_expense,
            expense_by_category=expense_cats,
            income_by_category=income_cats,
            transaction_count=tx_count,
            debt_activity=debt_activity,
            total_lent_minor=debt_by_kind_total.get("lend", 0),
            total_borrowed_minor=debt_by_kind_total.get("borrow", 0),
            total_repaid_minor=debt_by_kind_total.get("repay", 0),
            total_collected_minor=debt_by_kind_total.get("collect", 0),
        )

    def get_debt_summary(
        self,
        user_id: int,
        *,
        direction: Literal["owed_by_me", "owed_to_me", "all"] = "all",
        person: Optional[str] = None,
    ) -> list[DebtSummaryRow]:
        clauses = [
            "user_id = ?",
            "deleted_at IS NULL",
            "kind IN ('borrow', 'lend', 'repay', 'collect')",
            "counterparty IS NOT NULL",
            "TRIM(counterparty) != ''",
        ]
        params: list[object] = [user_id]
        if person:
            clauses.append("lower(counterparty) LIKE lower(?)")
            params.append(f"%{person.strip()}%")

        sql = f"""
        SELECT
            lower(trim(counterparty)) AS key_name,
            MAX(counterparty) AS display_name,
            SUM(CASE WHEN kind = 'borrow' THEN amount_minor ELSE 0 END) -
            SUM(CASE WHEN kind = 'repay' THEN amount_minor ELSE 0 END) AS i_owe_minor,
            SUM(CASE WHEN kind = 'lend' THEN amount_minor ELSE 0 END) -
            SUM(CASE WHEN kind = 'collect' THEN amount_minor ELSE 0 END) AS owed_to_me_minor,
            COUNT(*) AS entry_count
        FROM transactions
        WHERE {' AND '.join(clauses)}
        GROUP BY lower(trim(counterparty))
        """
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        results: list[DebtSummaryRow] = []
        for r in rows:
            i_owe = int(r["i_owe_minor"])
            owed_to_me = int(r["owed_to_me_minor"])
            net = owed_to_me - i_owe
            if net == 0 and person is None:
                continue
            if direction == "owed_by_me" and net >= 0:
                continue
            if direction == "owed_to_me" and net <= 0:
                continue
            results.append(
                DebtSummaryRow(
                    counterparty=format_person_name(str(r["display_name"])),
                    i_owe_minor=max(0, -net),
                    owed_to_me_minor=max(0, net),
                    net_minor=net,
                    entry_count=int(r["entry_count"]),
                )
            )

        if direction == "owed_by_me":
            results.sort(key=lambda x: (-x.i_owe_minor, x.counterparty.lower()))
        elif direction == "owed_to_me":
            results.sort(key=lambda x: (-x.owed_to_me_minor, x.counterparty.lower()))
        else:
            results.sort(key=lambda x: (-abs(x.net_minor), x.counterparty.lower()))
        return results

    def get_person_net_debt_minor(self, user_id: int, counterparty: str) -> int:
        """Return exact net debt in minor units for one counterparty (>0 owes me, <0 I owe, 0 settled)."""
        sql = """
        SELECT
            COALESCE(SUM(CASE WHEN kind = 'lend' THEN amount_minor ELSE 0 END), 0) -
            COALESCE(SUM(CASE WHEN kind = 'collect' THEN amount_minor ELSE 0 END), 0) -
            (
                COALESCE(SUM(CASE WHEN kind = 'borrow' THEN amount_minor ELSE 0 END), 0) -
                COALESCE(SUM(CASE WHEN kind = 'repay' THEN amount_minor ELSE 0 END), 0)
            ) AS net_minor
        FROM transactions
        WHERE user_id = ?
          AND deleted_at IS NULL
          AND kind IN ('borrow', 'lend', 'repay', 'collect')
          AND lower(trim(counterparty)) = lower(trim(?))
        """
        with self._lock:
            row = self._conn.execute(sql, (user_id, counterparty)).fetchone()
        return int(row["net_minor"]) if row is not None and row["net_minor"] is not None else 0

    def list_counterparties_with_net(self, user_id: int) -> dict[str, int]:
        """Return {display_name: net_minor} for all known counterparties (>0 owes me, <0 I owe)."""
        sql = """
        SELECT
            MAX(TRIM(counterparty)) AS display_name,
            COALESCE(SUM(CASE WHEN kind = 'lend' THEN amount_minor ELSE 0 END), 0) -
            COALESCE(SUM(CASE WHEN kind = 'collect' THEN amount_minor ELSE 0 END), 0) -
            (
                COALESCE(SUM(CASE WHEN kind = 'borrow' THEN amount_minor ELSE 0 END), 0) -
                COALESCE(SUM(CASE WHEN kind = 'repay' THEN amount_minor ELSE 0 END), 0)
            ) AS net_minor
        FROM transactions
        WHERE user_id = ?
          AND deleted_at IS NULL
          AND kind IN ('borrow', 'lend', 'repay', 'collect')
          AND counterparty IS NOT NULL
          AND TRIM(counterparty) != ''
        GROUP BY lower(trim(counterparty))
        ORDER BY COUNT(*) DESC, display_name ASC
        """
        with self._lock:
            rows = self._conn.execute(sql, (user_id,)).fetchall()
        return {format_person_name(str(r["display_name"])): int(r["net_minor"]) for r in rows}

    def get_stats(self, user_id: int) -> dict[str, int]:
        self.ensure_user_wallets(user_id)
        with self._lock:
            tx_active = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM transactions WHERE user_id = ? AND deleted_at IS NULL",
                    (user_id,),
                ).fetchone()[0]
            )
            tx_deleted = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM transactions WHERE user_id = ? AND deleted_at IS NOT NULL",
                    (user_id,),
                ).fetchone()[0]
            )
            wallet_count = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM wallets WHERE user_id = ?",
                    (user_id,),
                ).fetchone()[0]
            )
        return {
            "active_transactions": tx_active,
            "deleted_transactions": tx_deleted,
            "wallets": wallet_count,
        }

    # ------------------------------------------------------------------
    # User preferences (reminder schedule & chat targets)
    # ------------------------------------------------------------------
    def touch_user_chat(self, user_id: int, chat_id: int) -> None:
        """Record the user's Telegram chat_id for proactive reminders and backups."""
        now = self._now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO user_preferences (user_id, chat_id, reminder_enabled, reminder_time, updated_at)
                VALUES (?, ?, NULL, NULL, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    chat_id = excluded.chat_id,
                    updated_at = excluded.updated_at
                """,
                (user_id, chat_id, now),
            )
            self._conn.commit()

    def get_reminder_settings(
        self,
        user_id: int,
        *,
        default_enabled: bool = True,
        default_time: str = "23:00",
    ) -> tuple[bool, str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT reminder_enabled, reminder_time FROM user_preferences WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        if row is None:
            return default_enabled, default_time
        enabled = default_enabled if row["reminder_enabled"] is None else bool(row["reminder_enabled"])
        rem_time = str(row["reminder_time"]) if row["reminder_time"] else default_time
        return enabled, rem_time

    def set_reminder_settings(
        self,
        user_id: int,
        chat_id: int,
        *,
        enabled: Optional[bool] = None,
        reminder_time: Optional[str] = None,
        default_enabled: bool = True,
        default_time: str = "23:00",
    ) -> tuple[bool, str]:
        now = self._now_iso()
        with self._lock:
            cur_enabled, cur_time = self.get_reminder_settings(
                user_id, default_enabled=default_enabled, default_time=default_time
            )
            new_enabled = cur_enabled if enabled is None else enabled
            new_time = cur_time if reminder_time is None else reminder_time
            self._conn.execute(
                """
                INSERT INTO user_preferences (user_id, chat_id, reminder_enabled, reminder_time, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    chat_id = excluded.chat_id,
                    reminder_enabled = excluded.reminder_enabled,
                    reminder_time = excluded.reminder_time,
                    updated_at = excluded.updated_at
                """,
                (user_id, chat_id, 1 if new_enabled else 0, new_time, now),
            )
            self._conn.commit()
        return new_enabled, new_time

    def list_reminder_targets(
        self,
        *,
        fallback_user_ids: Iterable[int],
        default_enabled: bool = True,
        default_time: str = "23:00",
    ) -> list[tuple[int, int, bool, str]]:
        """Return [(user_id, chat_id, enabled, hhmm), ...] merging DB prefs with ALLOWED_USER_IDS."""
        targets: dict[int, tuple[int, int, bool, str]] = {}
        with self._lock:
            rows = self._conn.execute(
                "SELECT user_id, chat_id, reminder_enabled, reminder_time FROM user_preferences"
            ).fetchall()
        for r in rows:
            uid = int(r["user_id"])
            cid = int(r["chat_id"])
            enabled = default_enabled if r["reminder_enabled"] is None else bool(r["reminder_enabled"])
            rem_time = str(r["reminder_time"]) if r["reminder_time"] else default_time
            targets[uid] = (uid, cid, enabled, rem_time)

        for uid in fallback_user_ids:
            if uid not in targets:
                # For private 1:1 Telegram DMs, chat_id == user_id
                targets[uid] = (uid, uid, default_enabled, default_time)

        return list(targets.values())

    def list_backup_chat_ids(self, *, fallback_user_ids: Iterable[int]) -> list[int]:
        """Return distinct chat IDs that should receive automated Telegram database backups."""
        chat_ids: list[int] = []
        seen: set[int] = set()
        with self._lock:
            rows = self._conn.execute("SELECT user_id, chat_id FROM user_preferences ORDER BY user_id ASC").fetchall()
        for r in rows:
            cid = int(r["chat_id"])
            if cid not in seen:
                seen.add(cid)
                chat_ids.append(cid)
        for uid in sorted(fallback_user_ids):
            if uid not in seen:
                seen.add(uid)
                chat_ids.append(uid)
        return chat_ids

    # ------------------------------------------------------------------
    # Hot online SQLite backup + rotation
    # ------------------------------------------------------------------
    def list_backups(self, backup_dir: str | Path) -> list[Path]:
        bdir = Path(backup_dir)
        if not bdir.exists():
            return []
        files = [p for p in bdir.glob("finance_*.db") if p.is_file()]
        files.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
        return files

    def create_backup(
        self,
        backup_dir: str | Path,
        *,
        keep_count: int = 14,
        tag: str = "",
    ) -> Path:
        """Create a consistent hot SQLite backup using sqlite3.Connection.backup() and rotate old copies."""
        bdir = Path(backup_dir)
        bdir.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now(self.tzinfo).strftime("%Y-%m-%d_%H%M%S")
        suffix = f"_{tag}" if tag else ""
        dest = bdir / f"finance_{stamp}{suffix}.db"
        # Avoid filename collision if two backups happen within the same second
        counter = 1
        while dest.exists():
            dest = bdir / f"finance_{stamp}{suffix}_{counter}.db"
            counter += 1

        tmp_dest = dest.with_suffix(".db.tmp")
        with self._lock:
            dst_conn = sqlite3.connect(str(tmp_dest))
            try:
                self._conn.backup(dst_conn)
                dst_conn.commit()
            finally:
                dst_conn.close()
            tmp_dest.replace(dest)

        # Rotate old backup files beyond keep_count
        if keep_count > 0:
            existing = self.list_backups(bdir)
            for old_file in existing[keep_count:]:
                try:
                    old_file.unlink()
                except OSError:
                    pass

        return dest
