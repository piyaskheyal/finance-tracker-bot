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
