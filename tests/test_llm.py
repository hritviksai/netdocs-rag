"""Unit tests for prompt building and conversational history handling (app/llm.py)."""

import asyncio
from types import SimpleNamespace

from app.config import Settings
from app.llm import (
    MAX_HISTORY_MESSAGES,
    GeminiClient,
    OllamaClient,
    build_messages,
    create_llm_client,
)
from app.schemas import ChatMessage


def _fake_hit(source: str = "doc.md", section: str = "Intro", text: str = "Sample snippet."):
    return SimpleNamespace(
        score=0.85,
        payload={"source": source, "section": section, "text": text},
    )


def test_build_messages_caps_history_and_includes_context() -> None:
    history = [
        ChatMessage(role="user" if i % 2 == 0 else "assistant", content=f"msg-{i}")
        for i in range(10)
    ]
    msgs = build_messages("Latest follow-up?", [_fake_hit()], history=history)

    # 1 system + MAX_HISTORY_MESSAGES + 1 final user prompt with context
    assert len(msgs) == 1 + MAX_HISTORY_MESSAGES + 1
    assert msgs[0]["role"] == "system"
    assert msgs[1]["content"] == f"msg-{10 - MAX_HISTORY_MESSAGES}"
    assert msgs[-1]["role"] == "user"
    assert "Sample snippet." in msgs[-1]["content"]
    assert "Latest follow-up?" in msgs[-1]["content"]


def test_rewrite_question_skips_llm_when_history_empty() -> None:
    async def _run() -> None:
        client = OllamaClient(base_url="http://localhost:11434", model="llama3.2")
        try:
            result = await client.rewrite_question("What is ss -tulpn used for?", history=[])
            assert result == "What is ss -tulpn used for?"
        finally:
            await client.close()

    asyncio.run(_run())


def test_gemini_payload_and_extract_text() -> None:
    msgs = build_messages("What is 502?", [_fake_hit()], history=[ChatMessage(role="user", content="Hi"), ChatMessage(role="assistant", content="Hello")])
    payload = GeminiClient._to_gemini_payload(msgs, temperature=0.1)

    assert "systemInstruction" in payload
    assert [c["role"] for c in payload["contents"]] == ["user", "model", "user"]
    assert payload["generationConfig"]["temperature"] == 0.1

    fake_resp = {"candidates": [{"content": {"parts": [{"text": "502 means bad gateway."}]}}]}
    assert GeminiClient._extract_text(fake_resp) == "502 means bad gateway."


def test_create_llm_client_selects_provider() -> None:
    ollama_client = create_llm_client(Settings(llm_provider="ollama"))
    assert isinstance(ollama_client, OllamaClient)

    gemini_client = create_llm_client(Settings(llm_provider="gemini", gemini_api_key="test-key"))
    assert isinstance(gemini_client, GeminiClient)

    asyncio.run(ollama_client.close())
    asyncio.run(gemini_client.close())
