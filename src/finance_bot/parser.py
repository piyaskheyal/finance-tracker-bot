"""Natural-language parser powered by a local Ollama model (default: qwen3:1.7b)."""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import date, timedelta
from typing import Any, Optional

import httpx
from pydantic import ValidationError

from .models import (
    EXPENSE_CATEGORIES,
    INCOME_CATEGORIES,
    ParsedMessage,
)

logger = logging.getLogger(__name__)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MANUAL_DESC_RE = re.compile(r"(?:^|\s)(?:desc|description|note)\s*[:=-]\s*(.+)$", re.IGNORECASE)


def extract_manual_description(text: str) -> tuple[str, Optional[str]]:
    """Extract an explicit trailing 'desc: ...' or 'note: ...' manual description."""
    match = _MANUAL_DESC_RE.search(text)
    if not match:
        return text.strip(), None
    manual_desc = " ".join(match.group(1).strip().split())
    prefix = text[: match.start()].strip(" ,;-")
    if not manual_desc or not prefix:
        return text.strip(), None
    return prefix, manual_desc

CATEGORY_SYNONYMS: dict[str, str] = {
    "food": "Food",
    "foods": "Food",
    "dining": "Food",
    "restaurant": "Food",
    "snack": "Food",
    "snacks": "Food",
    "tea": "Food",
    "coffee": "Food",
    "meal": "Food",
    "lunch": "Food",
    "dinner": "Food",
    "breakfast": "Food",
    "transport": "Transport",
    "transportation": "Transport",
    "travel": "Transport",
    "commute": "Transport",
    "rickshaw": "Transport",
    "bus": "Transport",
    "cng": "Transport",
    "uber": "Transport",
    "pathao": "Transport",
    "fuel": "Transport",
    "grocery": "Groceries",
    "groceries": "Groceries",
    "bazar": "Groceries",
    "bazaar": "Groceries",
    "market": "Groceries",
    "bill": "Bills",
    "bills": "Bills",
    "utility": "Bills",
    "utilities": "Bills",
    "internet": "Bills",
    "wifi": "Bills",
    "electricity": "Bills",
    "recharge": "Bills",
    "mobile": "Bills",
    "shopping": "Shopping",
    "clothes": "Shopping",
    "electronics": "Shopping",
    "health": "Health",
    "medical": "Health",
    "medicine": "Health",
    "doctor": "Health",
    "pharmacy": "Health",
    "entertainment": "Entertainment",
    "movie": "Entertainment",
    "games": "Entertainment",
    "education": "Education",
    "books": "Education",
    "tuition": "Education",
    "course": "Education",
    "rent": "Rent",
    "housing": "Rent",
    "personal": "Personal",
    "salary": "Salary",
    "wage": "Salary",
    "freelance": "Freelance",
    "business": "Business",
    "gift": "Gift",
    "refund": "Refund",
    "cashback": "Refund",
    "investment": "Investment",
    "transfer": "Transfer",
    "debt": "Debt",
    "loan": "Debt",
    "other": "Other",
}

OLLAMA_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intent": {
            "type": "string",
            "enum": ["log", "query", "set_balance", "unknown"],
        },
        "entries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": [
                            "expense",
                            "income",
                            "transfer",
                            "borrow",
                            "lend",
                            "repay",
                            "collect",
                        ],
                    },
                    "amount": {"type": "number"},
                    "category": {"type": "string"},
                    "description": {"type": "string"},
                    "wallet": {"type": ["string", "null"]},
                    "to_wallet": {"type": ["string", "null"]},
                    "affects_wallet": {"type": "boolean"},
                    "counterparty": {"type": ["string", "null"]},
                    "date": {"type": ["string", "null"]},
                },
                "required": ["kind", "amount", "category", "description"],
            },
        },
        "query": {
            "type": ["object", "null"],
            "properties": {
                "query_type": {
                    "type": "string",
                    "enum": [
                        "transactions",
                        "summary",
                        "balances",
                        "debts_owed_by_me",
                        "debts_owed_to_me",
                        "debts_all",
                        "person_history",
                    ],
                },
                "period": {
                    "type": "string",
                    "enum": [
                        "today",
                        "yesterday",
                        "this_week",
                        "last_7_days",
                        "this_month",
                        "last_month",
                        "this_year",
                        "all",
                        "custom",
                    ],
                },
                "date_from": {"type": ["string", "null"]},
                "date_to": {"type": ["string", "null"]},
                "category": {"type": ["string", "null"]},
                "wallet": {"type": ["string", "null"]},
                "kind": {"type": ["string", "null"]},
                "person": {"type": ["string", "null"]},
                "limit": {"type": "integer"},
            },
            "required": ["query_type"],
        },
        "balance_update": {
            "type": ["object", "null"],
            "properties": {
                "wallet": {"type": "string"},
                "amount": {"type": "number"},
            },
            "required": ["wallet", "amount"],
        },
        "clarification": {"type": ["string", "null"]},
    },
    "required": ["intent"],
}


class OllamaConnectionError(RuntimeError):
    """Raised when the Ollama server cannot be reached or returns an HTTP error."""


class ParserOutputError(RuntimeError):
    """Raised when the model returns output that cannot be validated as ParsedMessage."""


def build_system_prompt(
    *,
    today: date,
    wallets: list[str],
    default_wallet: str,
    default_currency: str,
) -> str:
    yesterday = today - timedelta(days=1)
    wallet_list = ", ".join(wallets) if wallets else "cash, bkash, nagad, bank"
    expense_cats = ", ".join(EXPENSE_CATEGORIES)
    income_cats = ", ".join(INCOME_CATEGORIES)

    return f"""Return ONLY a compact JSON object for a personal finance tracker ({default_currency}). Never do math.

Today: {today.isoformat()} ({today.strftime('%A')}) | Yesterday: {yesterday.isoformat()}
Wallets: {wallet_list} (default: {default_wallet})
Expense categories: {expense_cats}
Income categories: {income_cats}

Intents:
1. "log": entries=[{{"kind","amount","category","description","wallet","to_wallet","affects_wallet","counterparty","date"}}]
   - Kinds: expense, income, transfer (wallet -> to_wallet), borrow (I owe counterparty; affects_wallet=false for IOU like "owe Rahim 500", true if cash received), lend (counterparty owes me), repay (I pay back counterparty), collect (counterparty pays me back).
   - "description": ALWAYS include a short, useful label (1-6 words) of what/where the money went (e.g. "Vegetables", "Rickshaw (RUET to aunt's home)").
   - "tk", "taka", "bdt", "৳", or bare numbers are amounts in {default_currency}. Omit wallet if not mentioned.
   - Only include "date" (YYYY-MM-DD) if user specifies a date (e.g. "yesterday" -> "{yesterday.isoformat()}").
2. "query": query={{"query_type","period","category","wallet","kind","person","limit"}}
   - query_type: balances ("how much money do I/we have", "wallet balances"), debts_owed_by_me ("how much I owe", "who do I owe"), debts_owed_to_me ("who owes me"), debts_all ("all debts"), summary ("how much did I spend", "summary"), transactions ("show food expenses", "recent table"), person_history ("Rahim history").
   - period: today, yesterday, this_week, last_7_days, this_month, last_month, this_year, all.
3. "set_balance": balance_update={{"wallet","amount"}}
4. "unknown": clarification="short hint"

Examples:
"bought vegetables 100 tk" -> {{"intent":"log","entries":[{{"kind":"expense","amount":100,"category":"Food","description":"Vegetables"}}]}}
"rickshaw fare 60 tk cash from ruet to aunt's home" -> {{"intent":"log","entries":[{{"kind":"expense","amount":60,"category":"Transport","description":"Rickshaw (RUET to aunt's home)","wallet":"cash"}}]}}
"Food order 100tk bkash" -> {{"intent":"log","entries":[{{"kind":"expense","amount":100,"category":"Food","description":"Food order","wallet":"bkash"}}]}}
"bus 100 and coffee 80" -> {{"intent":"log","entries":[{{"kind":"expense","amount":100,"category":"Transport","description":"Bus"}},{{"kind":"expense","amount":80,"category":"Food","description":"Coffee"}}]}}
"moved 2000 from bank to nagad" -> {{"intent":"log","entries":[{{"kind":"transfer","amount":2000,"category":"Transfer","description":"bank to nagad","wallet":"bank","to_wallet":"nagad"}}]}}
"owe Rahim 500 for dinner" -> {{"intent":"log","entries":[{{"kind":"borrow","amount":500,"category":"Debt","description":"dinner","counterparty":"Rahim","affects_wallet":false}}]}}
"how much money do we have" -> {{"intent":"query","query":{{"query_type":"balances"}}}}
"how much I owe money" -> {{"intent":"query","query":{{"query_type":"debts_owed_by_me","period":"all"}}}}
"show food expenses this week" -> {{"intent":"query","query":{{"query_type":"transactions","period":"this_week","category":"Food","kind":"expense"}}}}
"set cash balance 5000" -> {{"intent":"set_balance","balance_update":{{"wallet":"cash","amount":5000}}}}
"""


def _normalize_category(raw: str | None, kind: str) -> str:
    if kind == "transfer":
        return "Transfer"
    if kind in {"borrow", "lend", "repay", "collect"}:
        return "Debt"
    if not raw:
        return "Other"
    key = raw.strip().lower()
    if key in CATEGORY_SYNONYMS:
        return CATEGORY_SYNONYMS[key]
    return raw.strip().title()


def _sanitize_date(raw: Any) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if not _ISO_DATE_RE.match(s):
        return None
    try:
        date.fromisoformat(s)
        return s
    except ValueError:
        return None


def _clean_nullable_str(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in {"null", "none", "n/a", "unknown", "unspecified"}:
        return None
    return s


_WALLET_PLACEHOLDERS = {
    "null",
    "none",
    "n/a",
    "default",
    "unknown",
    "unspecified",
    "auto",
    "primary",
    "main",
    "wallet",
}


def _clean_wallet_str(raw: Any) -> Optional[str]:
    cleaned = _clean_nullable_str(raw)
    if cleaned is None:
        return None
    if cleaned.lower() in _WALLET_PLACEHOLDERS:
        return None
    return cleaned.lower()


def _sanitize_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize small-model output quirks before Pydantic validation."""
    out = dict(data)
    intent = str(out.get("intent", "unknown")).strip().lower()
    if intent not in {"log", "query", "set_balance", "unknown"}:
        intent = "unknown"
    out["intent"] = intent

    raw_entries = out.get("entries")
    if not isinstance(raw_entries, list):
        raw_entries = []

    cleaned_entries: list[dict[str, Any]] = []
    for item in raw_entries:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind", "expense")).strip().lower()
        if kind not in {"expense", "income", "transfer", "borrow", "lend", "repay", "collect"}:
            continue
        amount = item.get("amount")
        if amount is None:
            continue
        wallet = _clean_wallet_str(item.get("wallet"))
        to_wallet = _clean_wallet_str(item.get("to_wallet"))
        counterparty = _clean_nullable_str(item.get("counterparty"))
        affects_wallet = item.get("affects_wallet")
        if affects_wallet is None:
            affects_wallet = True
        else:
            affects_wallet = bool(affects_wallet)
        if kind in {"expense", "income", "transfer", "repay", "collect"}:
            affects_wallet = True

        cleaned_entries.append(
            {
                "kind": kind,
                "amount": amount,
                "category": _normalize_category(item.get("category"), kind),
                "description": str(item.get("description") or "").strip(),
                "wallet": wallet,
                "to_wallet": to_wallet,
                "affects_wallet": affects_wallet,
                "counterparty": counterparty,
                "date": _sanitize_date(item.get("date")),
            }
        )
    out["entries"] = cleaned_entries

    raw_query = out.get("query")
    if isinstance(raw_query, dict):
        q = dict(raw_query)
        q_type = str(q.get("query_type") or "summary").strip().lower()
        valid_q_types = {
            "transactions",
            "summary",
            "balances",
            "debts_owed_by_me",
            "debts_owed_to_me",
            "debts_all",
            "person_history",
        }
        if q_type not in valid_q_types:
            q_type = "summary"
        q["query_type"] = q_type

        period = str(q.get("period") or "").strip().lower()
        valid_periods = {
            "today",
            "yesterday",
            "this_week",
            "last_7_days",
            "this_month",
            "last_month",
            "this_year",
            "all",
            "custom",
        }
        if period not in valid_periods:
            if q_type in {"debts_owed_by_me", "debts_owed_to_me", "debts_all", "person_history", "balances"}:
                period = "all"
            else:
                period = "this_month"
        q["period"] = period
        q["date_from"] = _sanitize_date(q.get("date_from"))
        q["date_to"] = _sanitize_date(q.get("date_to"))
        raw_cat = _clean_nullable_str(q.get("category"))
        q["category"] = _normalize_category(raw_cat, "expense") if raw_cat else None
        q["wallet"] = _clean_wallet_str(q.get("wallet"))
        raw_kind = _clean_nullable_str(q.get("kind"))
        if raw_kind and raw_kind.lower() in {
            "expense",
            "income",
            "transfer",
            "borrow",
            "lend",
            "repay",
            "collect",
        }:
            q["kind"] = raw_kind.lower()
        else:
            q["kind"] = None
        q["person"] = _clean_nullable_str(q.get("person"))
        try:
            lim = int(q.get("limit") or 20)
        except (TypeError, ValueError):
            lim = 20
        q["limit"] = max(1, min(lim, 100))
        out["query"] = q
    else:
        out["query"] = None

    raw_bal = out.get("balance_update")
    if isinstance(raw_bal, dict) and raw_bal.get("wallet") and raw_bal.get("amount") is not None:
        out["balance_update"] = {
            "wallet": str(raw_bal["wallet"]).strip().lower(),
            "amount": raw_bal["amount"],
        }
    else:
        out["balance_update"] = None

    out["clarification"] = _clean_nullable_str(out.get("clarification"))

    # Infer intent if model populated a section but mis-labeled intent
    if out["intent"] == "log" and not out["entries"]:
        if out["query"] is not None:
            out["intent"] = "query"
        elif out["balance_update"] is not None:
            out["intent"] = "set_balance"
        else:
            out["intent"] = "unknown"
    elif out["intent"] == "query" and out["query"] is None:
        out["intent"] = "unknown"
    elif out["intent"] == "set_balance" and out["balance_update"] is None:
        out["intent"] = "unknown"

    return out


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Strip <think> tags / code fences and parse the JSON object."""
    cleaned = _THINK_TAG_RE.sub("", raw_text).strip()
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            raise ParserOutputError(f"Model returned invalid JSON: {cleaned[:200]}") from exc

    raise ParserOutputError(f"No JSON object found in model output: {cleaned[:200]}")


class OllamaParser:
    """Async client that parses natural-language finance messages via Ollama."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str = "qwen3:1.7b",
        timeout_seconds: float = 60.0,
        disable_thinking: bool = True,
        num_thread: Optional[int] = None,
        default_wallet: str = "cash",
        default_currency: str = "BDT",
        client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.disable_thinking = disable_thinking
        self.num_thread = num_thread
        self.default_wallet = default_wallet
        self.default_currency = default_currency
        self._external_client = client is not None
        self._client = client or httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_seconds, connect=10.0),
        )

    async def aclose(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    async def check_health(self) -> tuple[bool, str]:
        """Verify Ollama connectivity and whether the configured model is pulled."""
        try:
            resp = await self._client.get("/api/tags")
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            return False, f"Cannot reach Ollama at {self.base_url}: {exc}"

        models = [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)]
        target = self.model.lower()
        found = any(m.lower() == target or m.lower().startswith(f"{target}:") for m in models)
        if found:
            return True, f"Ollama OK ({self.base_url}) — model '{self.model}' ready"
        available = ", ".join(models[:6]) if models else "none"
        return (
            False,
            f"Ollama reachable ({self.base_url}), but model '{self.model}' not found. "
            f"Run: ollama pull {self.model} (installed: {available})",
        )

    async def parse(
        self,
        text: str,
        *,
        today: date,
        wallets: list[str],
    ) -> ParsedMessage:
        parse_text, manual_desc = extract_manual_description(text)
        system_prompt = build_system_prompt(
            today=today,
            wallets=wallets,
            default_wallet=self.default_wallet,
            default_currency=self.default_currency,
        )
        options: dict[str, Any] = {
            "temperature": 0.0,
            "num_ctx": 2048,
            "num_predict": 256,
        }
        if self.num_thread and self.num_thread > 0:
            options["num_thread"] = self.num_thread

        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "keep_alive": "15m",
            "options": options,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": parse_text},
            ],
        }
        if self.disable_thinking:
            payload["think"] = False

        started = time.monotonic()
        try:
            resp = await self._client.post("/api/chat", json=payload)
            # Older Ollama versions may reject the `think` parameter with HTTP 400.
            if resp.status_code == 400 and "think" in payload:
                logger.warning("Ollama rejected 'think' option; retrying without it.")
                payload.pop("think", None)
                resp = await self._client.post("/api/chat", json=payload)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            elapsed = time.monotonic() - started
            detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            logger.error("Ollama request failed after %.1fs: %s", elapsed, detail)
            raise OllamaConnectionError(
                f"Failed to contact Ollama ({self.base_url}) with model '{self.model}' ({detail} after {elapsed:.1f}s)"
            ) from exc

        body = resp.json()
        elapsed = time.monotonic() - started
        logger.info(
            "Ollama parsed in %.2fs (prompt_tokens=%s, eval_tokens=%s, num_thread=%s)",
            elapsed,
            body.get("prompt_eval_count", "?"),
            body.get("eval_count", "?"),
            self.num_thread,
        )
        content = ""
        if isinstance(body.get("message"), dict):
            content = str(body["message"].get("content") or "")
        elif "response" in body:
            content = str(body.get("response") or "")

        if not content.strip():
            raise ParserOutputError("Ollama returned an empty response.")

        raw_obj = extract_json_object(content)
        sanitized = _sanitize_payload(raw_obj)

        try:
            parsed = ParsedMessage.model_validate(sanitized)
        except ValidationError as exc:
            raise ParserOutputError(f"Parsed JSON failed validation: {exc}") from exc

        if manual_desc and parsed.intent == "log" and len(parsed.entries) == 1:
            parsed.entries[0].description = manual_desc
        return parsed
