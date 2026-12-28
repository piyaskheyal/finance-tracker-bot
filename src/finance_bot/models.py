"""Domain models, constants, and structured parsing schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

TransactionKind = Literal[
    "expense",
    "income",
    "transfer",
    "borrow",
    "lend",
    "repay",
    "collect",
]

QueryType = Literal[
    "transactions",
    "summary",
    "balances",
    "debts_owed_by_me",
    "debts_owed_to_me",
    "debts_all",
    "person_history",
]

PeriodType = Literal[
    "today",
    "yesterday",
    "this_week",
    "last_7_days",
    "this_month",
    "last_month",
    "this_year",
    "all",
    "custom",
]

DEFAULT_WALLETS: tuple[tuple[str, str], ...] = (
    ("cash", "Cash"),
    ("bkash", "bKash"),
    ("nagad", "Nagad"),
    ("bank", "Bank"),
)

EXPENSE_CATEGORIES: tuple[str, ...] = (
    "Food",
    "Transport",
    "Groceries",
    "Bills",
    "Shopping",
    "Health",
    "Entertainment",
    "Education",
    "Rent",
    "Personal",
    "Other",
)

INCOME_CATEGORIES: tuple[str, ...] = (
    "Salary",
    "Freelance",
    "Business",
    "Gift",
    "Refund",
    "Investment",
    "Other",
)

ALL_CATEGORIES: tuple[str, ...] = tuple(
    dict.fromkeys([*EXPENSE_CATEGORIES, *INCOME_CATEGORIES, "Transfer", "Debt"])
)

MINOR_UNIT_SCALE = Decimal("100")


def to_minor_units(amount: Decimal | float | int | str) -> int:
    """Convert a major currency amount (e.g. 10.50 BDT) into exact integer paisa (1050)."""
    dec = Decimal(str(amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return int(dec * MINOR_UNIT_SCALE)


def from_minor_units(minor: int) -> Decimal:
    """Convert integer paisa back to exact Decimal major currency units."""
    return (Decimal(minor) / MINOR_UNIT_SCALE).quantize(Decimal("0.01"))


class ParsedEntry(BaseModel):
    """A single structured financial event extracted from natural language."""

    kind: TransactionKind
    amount: Decimal = Field(gt=Decimal("0"))
    category: str = "Other"
    description: str = ""
    wallet: Optional[str] = None
    to_wallet: Optional[str] = None
    affects_wallet: bool = True
    counterparty: Optional[str] = None
    date: Optional[str] = None  # YYYY-MM-DD

    @field_validator("amount", mode="before")
    @classmethod
    def _coerce_amount(cls, v: object) -> Decimal:
        if isinstance(v, Decimal):
            return v
        if isinstance(v, (int, float)):
            return Decimal(str(v))
        if isinstance(v, str):
            cleaned = v.strip().replace(",", "")
            return Decimal(cleaned)
        raise ValueError(f"Invalid amount: {v!r}")

    @field_validator("category", mode="before")
    @classmethod
    def _clean_category(cls, v: object) -> str:
        if not v or not isinstance(v, str):
            return "Other"
        return v.strip().title()

    @field_validator("wallet", "to_wallet", mode="before")
    @classmethod
    def _clean_wallet(cls, v: object) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip().lower()
        return s or None

    @field_validator("counterparty", mode="before")
    @classmethod
    def _clean_counterparty(cls, v: object) -> Optional[str]:
        if v is None:
            return None
        s = " ".join(str(v).strip().split())
        return s or None

    @field_validator("description", mode="before")
    @classmethod
    def _clean_description(cls, v: object) -> str:
        if v is None:
            return ""
        return " ".join(str(v).strip().split())


class ParsedQuery(BaseModel):
    """A structured database query extracted from natural language."""

    query_type: QueryType
    period: PeriodType = "this_month"
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    category: Optional[str] = None
    wallet: Optional[str] = None
    kind: Optional[TransactionKind] = None
    person: Optional[str] = None
    limit: int = Field(default=20, ge=1, le=100)


class BalanceUpdate(BaseModel):
    """A request to set a wallet's current balance to a specific amount."""

    wallet: str
    amount: Decimal

    @field_validator("wallet", mode="before")
    @classmethod
    def _clean_wallet(cls, v: object) -> str:
        return str(v).strip().lower()

    @field_validator("amount", mode="before")
    @classmethod
    def _coerce_amount(cls, v: object) -> Decimal:
        return Decimal(str(v).strip().replace(",", ""))


class ParsedMessage(BaseModel):
    """Top-level result produced by the natural-language parser."""

    intent: Literal["log", "query", "set_balance", "unknown"]
    entries: list[ParsedEntry] = Field(default_factory=list)
    query: Optional[ParsedQuery] = None
    balance_update: Optional[BalanceUpdate] = None
    clarification: Optional[str] = None


@dataclass(frozen=True)
class WalletBalance:
    id: int
    name: str
    display_name: str
    initial_balance_minor: int
    balance_minor: int

    @property
    def balance(self) -> Decimal:
        return from_minor_units(self.balance_minor)


@dataclass(frozen=True)
class TransactionRecord:
    id: int
    user_id: int
    kind: TransactionKind
    amount_minor: int
    currency: str
    category: str
    description: str
    wallet_id: Optional[int]
    wallet_name: Optional[str]
    wallet_display: Optional[str]
    to_wallet_id: Optional[int]
    to_wallet_name: Optional[str]
    to_wallet_display: Optional[str]
    affects_wallet: bool
    counterparty: Optional[str]
    occurred_at: str  # YYYY-MM-DD
    raw_text: str
    created_at: str
    deleted_at: Optional[str]

    @property
    def amount(self) -> Decimal:
        return from_minor_units(self.amount_minor)


@dataclass(frozen=True)
class DebtSummaryRow:
    counterparty: str
    i_owe_minor: int
    owed_to_me_minor: int
    net_minor: int  # < 0 means I owe them; > 0 means they owe me
    entry_count: int

    @property
    def i_owe(self) -> Decimal:
        return from_minor_units(self.i_owe_minor)

    @property
    def owed_to_me(self) -> Decimal:
        return from_minor_units(self.owed_to_me_minor)

    @property
    def net(self) -> Decimal:
        return from_minor_units(self.net_minor)


@dataclass(frozen=True)
class CategorySummaryRow:
    category: str
    total_minor: int
    count: int

    @property
    def total(self) -> Decimal:
        return from_minor_units(self.total_minor)


@dataclass(frozen=True)
class DebtActivityRow:
    kind: Literal["borrow", "lend", "repay", "collect"]
    label: str
    total_minor: int
    count: int

    @property
    def total(self) -> Decimal:
        return from_minor_units(self.total_minor)


@dataclass(frozen=True)
class PeriodSummary:
    period_label: str
    date_from: Optional[str]
    date_to: Optional[str]
    total_income_minor: int
    total_expense_minor: int
    net_minor: int
    expense_by_category: list[CategorySummaryRow]
    income_by_category: list[CategorySummaryRow]
    transaction_count: int
    debt_activity: list[DebtActivityRow] = field(default_factory=list)
    total_lent_minor: int = 0
    total_borrowed_minor: int = 0
    total_repaid_minor: int = 0
    total_collected_minor: int = 0
