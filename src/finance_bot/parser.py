"""Natural-language parser powered by a local Ollama model (default: qwen3:1.7b)."""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

import httpx
from pydantic import ValidationError

from .db import WALLET_ALIASES, format_person_name
from .models import (
    EXPENSE_CATEGORIES,
    INCOME_CATEGORIES,
    ParsedEntry,
    ParsedMessage,
    ParsedQuery,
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
    known_people: Optional[list[str]] = None,
) -> str:
    yesterday = today - timedelta(days=1)
    wallet_list = ", ".join(wallets) if wallets else "cash, bkash, nagad, bank"
    expense_cats = ", ".join(EXPENSE_CATEGORIES)
    income_cats = ", ".join(INCOME_CATEGORIES)
    people_line = (
        f"Known people: {', '.join(known_people[:20])} (reuse exact spelling if mentioned)\n"
        if known_people
        else ""
    )

    return f"""Return ONLY a compact JSON object for a personal finance tracker ({default_currency}). Never do math.
NEVER invent amounts that are not in the user's message. If the message has no number/amount, intent MUST be "query" or "unknown".

Today: {today.isoformat()} ({today.strftime('%A')}) | Yesterday: {yesterday.isoformat()}
Wallets: {wallet_list} (if not mentioned, omit wallet)
{people_line}Expense categories: {expense_cats}
Income categories: {income_cats}

Intents:
1. "record": entries=[{{"kind","amount","category","description","wallet","to_wallet","affects_wallet","counterparty","date"}}]
   - Kinds:
     * expense: money spent on goods/services (NOT money given/returned to a person)
     * income: money earned/received
     * transfer: wallet -> to_wallet
     * borrow: I owe someone ("I owe Rahim 500" -> affects_wallet=false; "borrowed 500 from Rahim cash" -> affects_wallet=true)
     * lend: someone owes ME / I gave or lent money to a person ("Shohan owes me 55tk from bkash", "I lend Shohan 55tk bkash", "I gave Karim 500 bkash")
     * repay: I returned/paid back money to a person I owed ("I returned tanvir siam 100tk cash", "paid Rahim 300 back")
     * collect: someone paid ME back ("Shohan paid me back 55 bkash")
   - "description": short useful note (1-6 words) of what/where. NEVER put just a wallet name like "bkash" as description.
   - "tk", "taka", "bdt", "৳", or bare numbers are amounts in {default_currency}.
   - Only include "date" (YYYY-MM-DD) if user specifies a date (e.g. "yesterday" -> "{yesterday.isoformat()}").
2. "query": query={{"query_type","period","category","wallet","kind","person","limit"}}
   - query_type: balances, debts_owed_by_me, debts_owed_to_me, debts_all, summary, transactions, person_history.
   - period: today, yesterday, this_week, last_7_days, this_month, last_month, this_year, all.
3. "set_balance": balance_update={{"wallet","amount"}} (ONLY for overwriting a wallet's total like "set cash balance 5000"; NEVER for "add balance", "deposit", or "cash in", which are "record" with kind="income")
4. "unknown": clarification="short hint"

Examples:
"bought vegetables 100 tk" -> {{"intent":"record","entries":[{{"kind":"expense","amount":100,"category":"Food","description":"Vegetables"}}]}}
"add balance 1400tk bkash" -> {{"intent":"record","entries":[{{"kind":"income","amount":1400,"category":"Other","description":"Added balance","wallet":"bkash"}}]}}
"rickshaw fare 60 tk cash from ruet to aunt's home" -> {{"intent":"record","entries":[{{"kind":"expense","amount":60,"category":"Transport","description":"Rickshaw (RUET to aunt's home)","wallet":"cash"}}]}}
"bus 100 and coffee 80 bkash" -> {{"intent":"record","entries":[{{"kind":"expense","amount":100,"category":"Transport","description":"Bus"}},{{"kind":"expense","amount":80,"category":"Food","description":"Coffee","wallet":"bkash"}}]}}
"moved 2000 from bank to nagad" -> {{"intent":"record","entries":[{{"kind":"transfer","amount":2000,"category":"Transfer","description":"Bank to Nagad","wallet":"bank","to_wallet":"nagad"}}]}}
"I owe Rahim 500 for dinner" -> {{"intent":"record","entries":[{{"kind":"borrow","amount":500,"category":"Debt","description":"Dinner","counterparty":"Rahim","affects_wallet":false}}]}}
"Shohan owes me 55tk from bkash" -> {{"intent":"record","entries":[{{"kind":"lend","amount":55,"category":"Debt","description":"Lent to Shohan","counterparty":"Shohan","wallet":"bkash","affects_wallet":true}}]}}
"I returned tanvir siam 100tk cash" -> {{"intent":"record","entries":[{{"kind":"repay","amount":100,"category":"Debt","description":"Repaid tanvir siam","counterparty":"tanvir siam","wallet":"cash","affects_wallet":true}}]}}
"Shohan paid me back 55 bkash" -> {{"intent":"record","entries":[{{"kind":"collect","amount":55,"category":"Debt","description":"Collected from Shohan","counterparty":"Shohan","wallet":"bkash","affects_wallet":true}}]}}
"how much money do we have" -> {{"intent":"query","query":{{"query_type":"balances"}}}}
"how much I owe money" -> {{"intent":"query","query":{{"query_type":"debts_owed_by_me","period":"all"}}}}
"give me the log of today" -> {{"intent":"query","query":{{"query_type":"transactions","period":"today"}}}}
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
    if intent in {"record", "add"}:
        intent = "log"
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
        known_people: Optional[dict[str, int]] = None,
    ) -> ParsedMessage:
        parse_text, manual_desc = extract_manual_description(text)
        people_map = known_people or {}
        system_prompt = build_system_prompt(
            today=today,
            wallets=wallets,
            default_wallet=self.default_wallet,
            default_currency=self.default_currency,
            known_people=list(people_map.keys()) if people_map else None,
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

        parsed = apply_deterministic_guardrails(
            parse_text,
            parsed,
            wallets=wallets,
            known_people=people_map,
            manual_desc=manual_desc,
        )
        return parsed


# ----------------------------------------------------------------------
# Layer 1: Deterministic Hybrid Guardrails
# ----------------------------------------------------------------------
_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kK])?(?![A-Za-z0-9_]*\d)")
_NUMBER_WORD_RE = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand)\b",
    re.IGNORECASE,
)

_PERSON_STOPWORDS = {
    "i",
    "me",
    "my",
    "we",
    "us",
    "you",
    "who",
    "someone",
    "anyone",
    "nobody",
    "everyone",
    "money",
    "cash",
    "bkash",
    "nagad",
    "bank",
    "from",
    "to",
    "for",
    "via",
    "in",
    "on",
    "by",
    "at",
    "of",
    "with",
    "using",
    "the",
    "a",
    "an",
    "much",
    "how",
    "all",
    "back",
    "tk",
    "taka",
    "bdt",
    "today",
    "yesterday",
    "and",
    "or",
    "because",
}

_NON_PERSON_NOUNS = {
    "rent",
    "bill",
    "bills",
    "electricity",
    "gas",
    "water",
    "wifi",
    "internet",
    "tip",
    "tips",
    "charity",
    "donation",
    "zakat",
    "sadaqah",
    "fare",
    "ticket",
    "food",
    "lunch",
    "dinner",
    "breakfast",
    "tea",
    "coffee",
    "snack",
    "snacks",
    "rickshaw",
    "bus",
    "cng",
    "auto",
    "uber",
    "pathao",
    "shop",
    "store",
    "market",
    "groceries",
    "grocery",
    "vegetables",
    "medicine",
    "doctor",
    "tuition",
    "fee",
    "fees",
    "salary",
    "tax",
    "delivery",
    "order",
    "washing",
    "laundry",
    "haircut",
    "recharge",
    "mobile",
    "phone",
    "balance",
    "wallet",
    "account",
    "debt",
    "loan",
}

_AMT_OPT = r"(?:\d+(?:,\d{3})*(?:\.\d+)?\s*(?:tk|taka|bdt|৳)?)"
_NAME_PHRASE = r"([A-Za-z][A-Za-z0-9_.-]*(?:\s+[A-Za-z][A-Za-z0-9_.-]*){0,2})"

_LEND_OWES_ME_RE = re.compile(rf"(?:^|\b){_NAME_PHRASE}\s+owes?\s+me\b", re.IGNORECASE)
_LEND_VERB_RE = re.compile(
    rf"\b(?:lend|lent)\s+(?:{_AMT_OPT}\s+to\s+|to\s+)?(.+)$",
    re.IGNORECASE,
)
_BORROW_I_OWE_RE = re.compile(r"(?:^|\bi\s+)owe\s+(.+)$", re.IGNORECASE)
_BORROW_FROM_RE = re.compile(r"\bborrow(?:ed)?\b.*\bfrom\s+(.+)$", re.IGNORECASE)
_COLLECT_SUBJECT_RE = re.compile(
    rf"(?:^|\b){_NAME_PHRASE}\s+(?:paid\s+me\s+back|paid\s+back|repaid\s+me|returned\s+me|returned\s+{_AMT_OPT}|gave\s+me|sent\s+me|paid\s+me)\b",
    re.IGNORECASE,
)
_REPAY_I_RETURNED_RE = re.compile(
    rf"(?:^|\bi\s+)(?:returned|repaid)\s+(?:{_AMT_OPT}\s+to\s+|to\s+)?(.+)$",
    re.IGNORECASE,
)
_REPAY_PAID_BACK_RE = re.compile(
    rf"(?:^|\bi\s+)(?:paid|gave|sent)\s+(?:back\s+(?:to\s+)?|{_AMT_OPT}\s+back\s+to\s+)?(.+?)\bback\b",
    re.IGNORECASE,
)
_GAVE_SENT_TO_PERSON_RE = re.compile(
    rf"(?:^|\bi\s+)(?:gave|sent)\s+(?:{_AMT_OPT}\s+to\s+|to\s+)?(.+)$",
    re.IGNORECASE,
)
_FOR_REASON_RE = re.compile(r"\bfor\s+([A-Za-z][A-Za-z0-9\s'-]{1,35}?)(?:\s+(?:from|via|by|in|on|cash|bkash|nagad|bank|yesterday|today)\b|$)", re.IGNORECASE)
_BARE_WALLET_PREFIX_RE = re.compile(r"^(?:from|via|by|in|on|to|with|using)\s+", re.IGNORECASE)
_ADD_MONEY_RE = re.compile(
    r"\b(?:add|added|adding|deposit|deposited|top\s*up|topup|cash\s*in|load|loaded|received|got|plus)\b|\+",
    re.IGNORECASE,
)
_SET_BALANCE_EXPLICIT_RE = re.compile(r"\b(?:set|reset)\b", re.IGNORECASE)


def _extract_numeric_amounts(text: str) -> set[Decimal]:
    amounts: set[Decimal] = set()
    for num_str, k_suffix in _NUMBER_TOKEN_RE.findall(text):
        try:
            val = Decimal(num_str.replace(",", ""))
        except InvalidOperation:
            continue
        if k_suffix:
            val *= Decimal("1000")
        amounts.add(val.normalize())
    return amounts


def _find_mentioned_wallets(text: str, known_wallets: list[str]) -> list[str]:
    """Return canonical wallet slugs explicitly named in text (deduplicated, in order)."""
    alias_to_slug: dict[str, str] = dict(WALLET_ALIASES)
    for w in known_wallets:
        slug = w.strip().lower()
        if slug:
            alias_to_slug[slug] = slug
            alias_to_slug[slug.replace("_", " ")] = slug

    # Match longer phrases first (e.g. 'bank account', 'b-kash')
    found: list[str] = []
    lowered = text.lower()
    for alias in sorted(alias_to_slug.keys(), key=len, reverse=True):
        if alias in {"hand", "pocket", "card", "debit"}:
            # Skip overly generic words unless paired with preposition? Keep strict core wallet terms.
            continue
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", re.IGNORECASE)
        if pattern.search(lowered):
            slug = alias_to_slug[alias]
            if slug not in found:
                found.append(slug)
    return found


def _infer_query_from_text(text: str) -> Optional[ParsedQuery]:
    """Conservative fallback when the LLM mistakenly logged fake entries on a numberless query."""
    low = text.lower()
    period = "this_month"
    if "today" in low:
        period = "today"
    elif "yesterday" in low:
        period = "yesterday"
    elif "this week" in low:
        period = "this_week"
    elif "last 7" in low or "past week" in low:
        period = "last_7_days"
    elif "last month" in low:
        period = "last_month"
    elif "this year" in low:
        period = "this_year"
    elif "all time" in low or "all " in low:
        period = "all"

    if any(k in low for k in ("who owes me", "owes me", "owed to me")):
        return ParsedQuery(query_type="debts_owed_to_me", period="all")
    if any(k in low for k in ("do i owe", "i owe", "owe money", "who do i owe")):
        return ParsedQuery(query_type="debts_owed_by_me", period="all")
    if "debt" in low:
        return ParsedQuery(query_type="debts_all", period="all")
    if any(k in low for k in ("balance", "how much money", "wallets")):
        return ParsedQuery(query_type="balances", period="all")
    if any(k in low for k in ("summary", "how much did i spend", "total spent")):
        return ParsedQuery(query_type="summary", period=period)  # type: ignore[arg-type]
    if any(k in low for k in ("log", "record", "table", "recent", "transactions", "expenses", "history", "show", "give me")):
        return ParsedQuery(query_type="transactions", period=period)  # type: ignore[arg-type]
    return None


def _is_valid_person(candidate: Optional[str]) -> bool:
    if not candidate:
        return False
    tokens = [t.strip(".,!?;:").lower() for t in candidate.strip().split() if t.strip(".,!?;:")]
    if not tokens:
        return False
    if all(t in _PERSON_STOPWORDS or t in _NON_PERSON_NOUNS for t in tokens):
        return False
    if tokens[0] in _PERSON_STOPWORDS or tokens[0] in _NON_PERSON_NOUNS:
        return False
    return True


def _extract_person_phrase(tail: str, known_wallets: list[str]) -> Optional[str]:
    """Extract a 1-3 word person name from the start of a text slice (stops at numbers/wallets/prepositions)."""
    wallet_words = set(WALLET_ALIASES.keys()) | {w.lower() for w in known_wallets}
    stop_words = _PERSON_STOPWORDS | _NON_PERSON_NOUNS | wallet_words
    picked: list[str] = []
    for raw_tok in tail.strip().split():
        tok = raw_tok.strip(".,!?;:()[]")
        if not tok:
            break
        if any(ch.isdigit() for ch in tok):
            break
        low = tok.lower()
        if low in stop_words:
            break
        picked.append(tok)
        if len(picked) >= 3:
            break
    if not picked:
        return None
    return " ".join(picked)


def _extract_subject_person(prefix: str, known_wallets: list[str]) -> Optional[str]:
    """Extract a 1-3 word person name immediately preceding a verb (walks right-to-left)."""
    wallet_words = set(WALLET_ALIASES.keys()) | {w.lower() for w in known_wallets}
    stop_words = _PERSON_STOPWORDS | _NON_PERSON_NOUNS | wallet_words
    picked: list[str] = []
    for raw_tok in reversed(prefix.strip().split()):
        tok = raw_tok.strip(".,!?;:()[]")
        if not tok or any(ch.isdigit() for ch in tok):
            break
        if tok.lower() in stop_words:
            break
        picked.append(tok)
        if len(picked) >= 3:
            break
    if not picked:
        return None
    picked.reverse()
    return " ".join(picked)


def _resolve_known_person(
    candidate: str,
    known_people: dict[str, int],
) -> tuple[str, Optional[int]]:
    """Resolve a person name (exact or unambiguous word match) against existing DB counterparties."""
    cleaned = format_person_name(candidate)
    low = cleaned.lower()

    # 1. Exact case-insensitive match
    for name, net in known_people.items():
        if name.strip().lower() == low:
            return format_person_name(name), net

    # 2. Unique word/substring match (e.g. "tanvir" -> "Tanvir Siam")
    cand_words = set(low.split())
    matches: list[tuple[str, int]] = []
    for name, net in known_people.items():
        name_words = set(name.strip().lower().split())
        if cand_words and cand_words.issubset(name_words):
            matches.append((format_person_name(name), net))
    if len(matches) == 1:
        return matches[0]

    return cleaned, None


def _extract_for_reason(raw_text: str) -> Optional[str]:
    m = _FOR_REASON_RE.search(raw_text)
    if not m:
        return None
    reason = " ".join(m.group(1).strip().split())
    if not reason or reason.lower() in _PERSON_STOPWORDS:
        return None
    return reason[0].upper() + reason[1:]


def _default_debt_description(kind: str, counterparty: Optional[str]) -> str:
    if not counterparty:
        return ""
    if kind == "lend":
        return f"Lent to {counterparty}"
    if kind == "borrow":
        return f"Borrowed from {counterparty}"
    if kind == "repay":
        return f"Repaid {counterparty}"
    if kind == "collect":
        return f"Collected from {counterparty}"
    return ""


def apply_deterministic_guardrails(
    raw_text: str,
    parsed: ParsedMessage,
    *,
    wallets: list[str],
    known_people: Optional[dict[str, int]] = None,
    manual_desc: Optional[str] = None,
) -> ParsedMessage:
    """Enforce deterministic English rules on top of small-model JSON output."""
    people_map = known_people or {}

    # Resolve partial person name in queries too (e.g. "tanvir history" -> "tanvir siam")
    if parsed.intent == "query" and parsed.query is not None and parsed.query.person and people_map:
        resolved_q_person, _ = _resolve_known_person(parsed.query.person, people_map)
        parsed.query.person = resolved_q_person

    # 0. Guard against "add balance 1400tk bkash" / "cash in" being misclassified as set_balance
    if (
        parsed.intent == "set_balance"
        and parsed.balance_update is not None
        and parsed.balance_update.amount > 0
        and _ADD_MONEY_RE.search(raw_text)
        and not _SET_BALANCE_EXPLICIT_RE.search(raw_text)
    ):
        logger.info("Converted misclassified set_balance -> income for text: %r", raw_text)
        parsed = ParsedMessage(
            intent="log",
            entries=[
                ParsedEntry(
                    kind="income",
                    amount=parsed.balance_update.amount,
                    category="Other",
                    description=manual_desc or "Added balance",
                    wallet=parsed.balance_update.wallet,
                    affects_wallet=True,
                )
            ],
        )

    if parsed.intent != "log" or not parsed.entries:
        return parsed

    # 1. Anti-hallucination amount verification
    text_amounts = _extract_numeric_amounts(raw_text)
    has_number_words = bool(_NUMBER_WORD_RE.search(raw_text))
    if not text_amounts and not has_number_words:
        logger.warning("Blocked hallucinated log entry on numberless text: %r", raw_text)
        inferred = _infer_query_from_text(raw_text)
        if inferred is not None:
            return ParsedMessage(intent="query", query=inferred)
        return ParsedMessage(
            intent="unknown",
            clarification="I didn't see an amount in that message. Include a number to log an entry, or ask a question like 'show today's transactions'.",
        )

    if text_amounts and not has_number_words:
        verified = [e for e in parsed.entries if e.amount.normalize() in text_amounts]
        if verified:
            parsed.entries = verified
        else:
            logger.warning(
                "Dropped hallucinated amounts %s not present in text amounts %s",
                [str(e.amount) for e in parsed.entries],
                [str(a) for a in text_amounts],
            )
            return ParsedMessage(
                intent="unknown",
                clarification="I couldn't match the amount in your message. Please rephrase with the exact amount (e.g. 'rickshaw 20tk').",
            )

    # Single-entry syntactic, counterparty & wallet guardrails
    if len(parsed.entries) == 1:
        entry = parsed.entries[0]
        original_kind = entry.kind
        debt_forced = False

        # 2. Unambiguous English debt direction & multi-word person extraction
        m_collect = _COLLECT_SUBJECT_RE.search(raw_text)
        m_repay_ret = _REPAY_I_RETURNED_RE.search(raw_text)
        m_repay_back = _REPAY_PAID_BACK_RE.search(raw_text)
        m_lend_owes = _LEND_OWES_ME_RE.search(raw_text)
        m_lend_verb = _LEND_VERB_RE.search(raw_text)
        m_borrow_from = _BORROW_FROM_RE.search(raw_text)
        m_borrow_owe = _BORROW_I_OWE_RE.search(raw_text)
        m_gave_sent = _GAVE_SENT_TO_PERSON_RE.search(raw_text)

        collect_person = _extract_subject_person(m_collect.group(1), wallets) if m_collect else None
        if collect_person and _is_valid_person(collect_person):
            resolved_name, net_minor = _resolve_known_person(collect_person, people_map)
            # "<Person> gave me" when they don't owe me could be borrow; "returned"/"paid back" or net > 0 is collect
            is_gave_only = bool(re.search(r"\b(?:gave|sent)\s+me\b", raw_text, re.IGNORECASE))
            if is_gave_only and (net_minor is None or net_minor <= 0):
                entry.kind = "borrow"
            else:
                entry.kind = "collect"
            entry.counterparty = resolved_name
            entry.category = "Debt"
            entry.affects_wallet = True
            debt_forced = True
        elif m_repay_ret:
            person = _extract_person_phrase(m_repay_ret.group(1), wallets)
            if person and _is_valid_person(person):
                resolved_name, _ = _resolve_known_person(person, people_map)
                entry.kind = "repay"
                entry.counterparty = resolved_name
                entry.category = "Debt"
                entry.affects_wallet = True
                debt_forced = True
        elif m_repay_back:
            person = _extract_person_phrase(m_repay_back.group(1), wallets)
            if person and _is_valid_person(person):
                resolved_name, _ = _resolve_known_person(person, people_map)
                entry.kind = "repay"
                entry.counterparty = resolved_name
                entry.category = "Debt"
                entry.affects_wallet = True
                debt_forced = True
        elif m_lend_owes:
            person = _extract_subject_person(m_lend_owes.group(1), wallets)
            if person and _is_valid_person(person):
                resolved_name, _ = _resolve_known_person(person, people_map)
                entry.kind = "lend"
                entry.counterparty = resolved_name
                entry.category = "Debt"
                debt_forced = True
        elif m_lend_verb:
            person = _extract_person_phrase(m_lend_verb.group(1), wallets)
            if person and _is_valid_person(person):
                resolved_name, _ = _resolve_known_person(person, people_map)
                entry.kind = "lend"
                entry.counterparty = resolved_name
                entry.category = "Debt"
                entry.affects_wallet = True
                debt_forced = True
        elif m_borrow_from:
            person = _extract_person_phrase(m_borrow_from.group(1), wallets)
            if person and _is_valid_person(person):
                resolved_name, _ = _resolve_known_person(person, people_map)
                entry.kind = "borrow"
                entry.counterparty = resolved_name
                entry.category = "Debt"
                entry.affects_wallet = True
                debt_forced = True
        elif m_borrow_owe:
            person = _extract_person_phrase(m_borrow_owe.group(1), wallets)
            if person and _is_valid_person(person):
                resolved_name, _ = _resolve_known_person(person, people_map)
                entry.kind = "borrow"
                entry.counterparty = resolved_name
                entry.category = "Debt"
                debt_forced = True
        elif m_gave_sent:
            person = _extract_person_phrase(m_gave_sent.group(1), wallets)
            if person and _is_valid_person(person):
                resolved_name, net_minor = _resolve_known_person(person, people_map)
                # If I currently owe this person (net_minor < 0), giving them money is a repayment; otherwise a loan!
                entry.kind = "repay" if (net_minor is not None and net_minor < 0) else "lend"
                entry.counterparty = resolved_name
                entry.category = "Debt"
                entry.affects_wallet = True
                debt_forced = True

        # Always normalize an LLM-extracted counterparty to Title Case and known_people
        if entry.counterparty:
            if people_map:
                resolved_name, _ = _resolve_known_person(entry.counterparty, people_map)
                entry.counterparty = resolved_name
            else:
                entry.counterparty = format_person_name(entry.counterparty)

        # 3. Explicit wallet extraction & description cleanup
        if entry.kind != "transfer":
            mentioned_wallets = _find_mentioned_wallets(raw_text, wallets)
            if len(mentioned_wallets) == 1:
                explicit_wallet = mentioned_wallets[0]
                if entry.wallet is None or not entry.affects_wallet:
                    entry.wallet = explicit_wallet
                    entry.affects_wallet = True

            if not manual_desc:
                reason = _extract_for_reason(raw_text) if entry.kind in {"borrow", "lend", "repay", "collect"} else None
                stripped_desc = _BARE_WALLET_PREFIX_RE.sub("", (entry.description or "").strip()).strip().lower()
                known_wallet_words = set(WALLET_ALIASES.keys()) | {w.lower() for w in wallets}
                if reason and reason.lower() not in (entry.description or "").lower():
                    entry.description = reason
                elif stripped_desc in known_wallet_words or (debt_forced and original_kind not in {"borrow", "lend", "repay", "collect"}):
                    entry.description = reason or _default_debt_description(entry.kind, entry.counterparty)
                elif not entry.description and entry.kind in {"borrow", "lend", "repay", "collect"}:
                    entry.description = _default_debt_description(entry.kind, entry.counterparty)

        if manual_desc:
            entry.description = manual_desc

    return parsed
