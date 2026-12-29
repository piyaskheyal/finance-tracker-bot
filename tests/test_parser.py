"""Unit tests for the Ollama qwen3:1.7b parser."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal

import httpx
import pytest
import respx

from finance_bot.parser import OllamaConnectionError, OllamaParser, extract_json_object


def test_extract_json_strips_think_tags_and_fences() -> None:
    raw = '<think>User spent 10 on rickshaw</think>\n```json\n{"intent": "log", "entries": []}\n```'
    obj = extract_json_object(raw)
    assert obj["intent"] == "log"


@respx.mock
async def test_parse_single_expense_and_category_normalization() -> None:
    mock_reply = {
        "message": {
            "role": "assistant",
            "content": json.dumps(
                {
                    "intent": "log",
                    "entries": [
                        {
                            "kind": "expense",
                            "amount": 10,
                            "category": "transportation",
                            "description": "rickshaw",
                            "wallet": None,
                        }
                    ],
                }
            ),
        }
    }
    route = respx.post("http://ollama.local:11434/api/chat").mock(
        return_value=httpx.Response(200, json=mock_reply)
    )

    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b", num_thread=4)
    try:
        parsed = await parser.parse("rickshaw 10tk", today=date(2026, 12, 22), wallets=["cash", "bkash"])
    finally:
        await parser.aclose()

    assert route.called
    sent_payload = json.loads(route.calls[0].request.content)
    assert sent_payload["model"] == "qwen3:1.7b"
    assert sent_payload["think"] is False
    assert sent_payload["format"] == "json"
    assert sent_payload["keep_alive"] == "15m"
    assert sent_payload["options"]["num_predict"] == 256
    assert sent_payload["options"]["num_ctx"] == 2048
    assert sent_payload["options"]["num_thread"] == 4
    assert parsed.intent == "log"
    assert len(parsed.entries) == 1
    assert parsed.entries[0].amount == Decimal("10")
    assert parsed.entries[0].category == "Transport"
    assert parsed.entries[0].wallet is None


@respx.mock
async def test_parse_retries_without_think_on_http_400() -> None:
    respx.post("http://ollama.local:11434/api/chat").mock(
        side_effect=[
            httpx.Response(400, json={"error": "unknown field think"}),
            httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "intent": "query",
                                "entries": [],
                                "query": {"query_type": "debts_owed_by_me", "period": "all"},
                            }
                        )
                    }
                },
            ),
        ]
    )

    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b")
    try:
        parsed = await parser.parse("how much I owe money", today=date(2026, 12, 22), wallets=["cash"])
    finally:
        await parser.aclose()

    assert parsed.intent == "query"
    assert parsed.query is not None
    assert parsed.query.query_type == "debts_owed_by_me"


@respx.mock
async def test_health_check_detects_model_presence() -> None:
    respx.get("http://ollama.local:11434/api/tags").mock(
        return_value=httpx.Response(200, json={"models": [{"name": "qwen3:1.7b"}, {"name": "llama3.2:3b"}]})
    )
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b")
    try:
        ok, msg = await parser.check_health()
    finally:
        await parser.aclose()
    assert ok is True
    assert "qwen3:1.7b" in msg


@respx.mock
async def test_connection_error_raises_custom_exception() -> None:
    respx.post("http://ollama.local:11434/api/chat").mock(side_effect=httpx.ConnectError("refused"))
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b")
    try:
        with pytest.raises(OllamaConnectionError):
            await parser.parse("cha 20", today=date(2026, 12, 22), wallets=["cash"])
    finally:
        await parser.aclose()


@respx.mock
async def test_parse_treats_default_wallet_placeholder_as_none() -> None:
    respx.post("http://ollama.local:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "intent": "log",
                            "entries": [
                                {
                                    "kind": "expense",
                                    "amount": 200,
                                    "category": "Food",
                                    "description": "ordered pasta",
                                    "wallet": "default",
                                    "date": "2026-12-21",
                                }
                            ],
                        }
                    )
                }
            },
        )
    )
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b", num_thread=4)
    try:
        parsed = await parser.parse(
            "ordered pasta yesterday cost 200 tk",
            today=date(2026, 12, 22),
            wallets=["cash", "bkash", "nagad", "bank"],
        )
    finally:
        await parser.aclose()

    assert parsed.intent == "log"
    assert len(parsed.entries) == 1
    assert parsed.entries[0].wallet is None
    assert parsed.entries[0].date == "2026-12-21"


@respx.mock
async def test_manual_description_override_from_inline_desc_tag() -> None:
    route = respx.post("http://ollama.local:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "intent": "log",
                            "entries": [
                                {
                                    "kind": "expense",
                                    "amount": 60,
                                    "category": "Transport",
                                    "description": "rickshaw",
                                    "wallet": "cash",
                                }
                            ],
                        }
                    )
                }
            },
        )
    )
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b", num_thread=4)
    try:
        parsed = await parser.parse(
            "rickshaw 60tk cash desc: RUET to aunt's home",
            today=date(2026, 12, 22),
            wallets=["cash", "bkash"],
        )
    finally:
        await parser.aclose()

    assert route.called
    sent_payload = json.loads(route.calls[0].request.content)
    # Stripped 'desc: ...' before sending to Ollama
    assert sent_payload["messages"][1]["content"] == "rickshaw 60tk cash"
    assert parsed.intent == "log"
    assert parsed.entries[0].description == "RUET to aunt's home"


@respx.mock
async def test_guardrail_fixes_shohan_owes_me_from_bkash_even_when_llm_fails() -> None:
    """Reproduces the exact #28 bug: LLM returns borrow + IOU + desc='bkash'; guardrail fixes all 3."""
    respx.post("http://ollama.local:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "intent": "record",
                            "entries": [
                                {
                                    "kind": "borrow",
                                    "amount": 55,
                                    "category": "Debt",
                                    "description": "bkash",
                                    "counterparty": "Shohan",
                                    "affects_wallet": False,
                                    "wallet": None,
                                }
                            ],
                        }
                    )
                }
            },
        )
    )
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b", num_thread=4)
    try:
        parsed = await parser.parse(
            "Shohan owes me 55tk from bkash",
            today=date(2026, 12, 23),
            wallets=["cash", "bkash", "nagad", "bank"],
        )
    finally:
        await parser.aclose()

    assert parsed.intent == "log"
    assert len(parsed.entries) == 1
    entry = parsed.entries[0]
    assert entry.kind == "lend"
    assert entry.counterparty == "Shohan"
    assert entry.amount == Decimal("55")
    assert entry.wallet == "bkash"
    assert entry.affects_wallet is True
    assert entry.description == "Lent to Shohan"


@respx.mock
async def test_guardrail_blocks_hallucinated_log_on_give_me_the_log_of_today() -> None:
    """Reproduces the #16-#19 bug: LLM hallucinates 2 entries on a numberless query."""
    respx.post("http://ollama.local:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "intent": "log",
                            "entries": [
                                {"kind": "expense", "amount": 100, "category": "Food", "description": "Food order", "wallet": "bkash"},
                                {"kind": "expense", "amount": 80, "category": "Transport", "description": "Bus ticket", "wallet": "bkash"},
                            ],
                        }
                    )
                }
            },
        )
    )
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b", num_thread=4)
    try:
        parsed = await parser.parse(
            "give me the log of today",
            today=date(2026, 12, 23),
            wallets=["cash", "bkash", "nagad", "bank"],
        )
    finally:
        await parser.aclose()

    assert parsed.intent == "query"
    assert parsed.entries == []
    assert parsed.query is not None
    assert parsed.query.query_type == "transactions"
    assert parsed.query.period == "today"


@respx.mock
async def test_guardrail_enforces_repay_and_collect_and_preserves_iou_borrow() -> None:
    respx.post("http://ollama.local:11434/api/chat").mock(
        side_effect=[
            # 1. "Shohan paid me back 55 bkash" misclassified as repay -> fixed to collect
            httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "intent": "record",
                                "entries": [
                                    {"kind": "repay", "amount": 55, "category": "Debt", "description": "bkash", "counterparty": "Shohan"}
                                ],
                            }
                        )
                    }
                },
            ),
            # 2. "I owe Rahim 500 for dinner" stays borrow + IOU (no wallet mentioned)
            httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "intent": "record",
                                "entries": [
                                    {
                                        "kind": "lend",
                                        "amount": 500,
                                        "category": "Debt",
                                        "description": "Dinner",
                                        "counterparty": "Rahim",
                                        "affects_wallet": False,
                                    }
                                ],
                            }
                        )
                    }
                },
            ),
        ]
    )
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b", num_thread=4)
    try:
        p1 = await parser.parse("Shohan paid me back 55 bkash", today=date(2026, 12, 23), wallets=["cash", "bkash"])
        p2 = await parser.parse("I owe Rahim 500 for dinner", today=date(2026, 12, 23), wallets=["cash", "bkash"])
    finally:
        await parser.aclose()

    assert p1.entries[0].kind == "collect"
    assert p1.entries[0].wallet == "bkash"
    assert p1.entries[0].description == "Collected from Shohan"

    assert p2.entries[0].kind == "borrow"
    assert p2.entries[0].counterparty == "Rahim"
    assert p2.entries[0].affects_wallet is False
    assert p2.entries[0].description == "Dinner"


@respx.mock
async def test_guardrail_converts_add_balance_from_set_balance_to_income() -> None:
    """Reproduces 'add balance 1400tk bkash' misclassified as set_balance -> converted to income."""
    respx.post("http://ollama.local:11434/api/chat").mock(
        side_effect=[
            # 1. "add balance 1400tk bkash" -> LLM mistakenly returns set_balance
            httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "intent": "set_balance",
                                "balance_update": {"wallet": "bkash", "amount": 1400},
                            }
                        )
                    }
                },
            ),
            # 2. "set bkash balance 1400" -> explicitly 'set', stays set_balance
            httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "intent": "set_balance",
                                "balance_update": {"wallet": "bkash", "amount": 1400},
                            }
                        )
                    }
                },
            ),
        ]
    )
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b", num_thread=4)
    try:
        p1 = await parser.parse("add balance 1400tk bkash", today=date(2026, 12, 27), wallets=["cash", "bkash"])
        p2 = await parser.parse("set bkash balance 1400", today=date(2026, 12, 27), wallets=["cash", "bkash"])
    finally:
        await parser.aclose()

    assert p1.intent == "log"
    assert len(p1.entries) == 1
    assert p1.entries[0].kind == "income"
    assert p1.entries[0].amount == Decimal("1400")
    assert p1.entries[0].wallet == "bkash"
    assert p1.entries[0].description == "Added balance"

    assert p2.intent == "set_balance"
    assert p2.balance_update is not None
    assert p2.balance_update.amount == Decimal("1400")


@respx.mock
async def test_guardrail_handles_returned_gave_multiword_and_partial_known_names() -> None:
    """Tests 'I returned tanvir siam 100tk cash', 'I gave tanvir 100tk bkash', 'I gave Karim 500tk', 'I gave tip 50tk'."""
    respx.post("http://ollama.local:11434/api/chat").mock(
        side_effect=[
            # 1. "I returned tanvir siam 100tk cash" misclassified as expense
            httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "intent": "record",
                                "entries": [{"kind": "expense", "amount": 100, "category": "Other", "description": "returned tanvir siam"}],
                            }
                        )
                    }
                },
            ),
            # 2. "I gave tanvir 100tk bkash" misclassified as expense -> resolves tanvir -> tanvir siam & repay (net < 0)
            httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "intent": "record",
                                "entries": [{"kind": "expense", "amount": 100, "category": "Other", "description": "gave tanvir"}],
                            }
                        )
                    }
                },
            ),
            # 3. "I gave Karim 500tk bkash" (not owed) -> lend
            httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "intent": "record",
                                "entries": [{"kind": "expense", "amount": 500, "category": "Other", "description": "gave Karim"}],
                            }
                        )
                    }
                },
            ),
            # 4. "I gave tip 50tk cash" -> stays expense (tip is not a person)
            httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "intent": "record",
                                "entries": [{"kind": "expense", "amount": 50, "category": "Personal", "description": "Tip", "wallet": "cash"}],
                            }
                        )
                    }
                },
            ),
            # 5. "I lend shohan 55tk bkash for washing" -> lend, Shohan, description="Washing"
            httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "intent": "record",
                                "entries": [
                                    {"kind": "lend", "amount": 55, "category": "Debt", "description": "Lent to Shohan", "counterparty": "Shohan", "wallet": "bkash"}
                                ],
                            }
                        )
                    }
                },
            ),
        ]
    )

    known_people = {"tanvir siam": -480000, "Shohan": 5500}
    parser = OllamaParser(base_url="http://ollama.local:11434", model="qwen3:1.7b", num_thread=4)
    try:
        p1 = await parser.parse("I returned tanvir siam 100tk cash", today=date(2026, 12, 29), wallets=["cash", "bkash"], known_people=known_people)
        p2 = await parser.parse("I gave tanvir 100tk bkash", today=date(2026, 12, 29), wallets=["cash", "bkash"], known_people=known_people)
        p3 = await parser.parse("I gave Karim 500tk bkash", today=date(2026, 12, 29), wallets=["cash", "bkash"], known_people=known_people)
        p4 = await parser.parse("I gave tip 50tk cash", today=date(2026, 12, 29), wallets=["cash", "bkash"], known_people=known_people)
        p5 = await parser.parse("I lend shohan 55tk bkash for washing", today=date(2026, 12, 29), wallets=["cash", "bkash"], known_people=known_people)
    finally:
        await parser.aclose()

    assert p1.entries[0].kind == "repay"
    assert p1.entries[0].counterparty == "Tanvir Siam"
    assert p1.entries[0].wallet == "cash"
    assert p1.entries[0].category == "Debt"

    assert p2.entries[0].kind == "repay"
    assert p2.entries[0].counterparty == "Tanvir Siam"
    assert p2.entries[0].wallet == "bkash"
    assert p2.entries[0].category == "Debt"

    assert p3.entries[0].kind == "lend"
    assert p3.entries[0].counterparty == "Karim"
    assert p3.entries[0].wallet == "bkash"

    assert p4.entries[0].kind == "expense"
    assert p4.entries[0].counterparty is None

    assert p5.entries[0].kind == "lend"
    assert p5.entries[0].counterparty == "Shohan"
    assert p5.entries[0].description == "Washing"
