"""Async HTTP clients for local Ollama and cloud Gemini REST APIs."""

from collections.abc import AsyncIterator
import json
from typing import Any, Protocol

import httpx
from qdrant_client import models

from app.config import Settings
from app.schemas import ChatMessage


SYSTEM_PROMPT = (
    "You are a helpful, accurate document assistant. "
    "Answer using ONLY the provided documentation snippets, copying exact values, commands, and details verbatim. "
    "Cite the source filename(s) and section(s) you used. "
    "If the snippets do not contain the answer, say 'I do not have enough information in the docs.'"
)

REWRITE_PROMPT = (
    "Rewrite the user's latest follow-up question into a single standalone search query "
    "using the conversation history so it makes sense without the history. "
    "Resolve pronouns or references like 'it', 'that', 'he', 'she', 'the first one', or 'the second one'. "
    "Return ONLY the rewritten search query, with no quotes or explanation."
)

MAX_HISTORY_MESSAGES = 6
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class LLMClientProtocol(Protocol):
    """Common interface implemented by both OllamaClient and GeminiClient."""

    async def rewrite_question(
        self, question: str, history: list[ChatMessage] | None
    ) -> str: ...

    async def generate(
        self,
        question: str,
        hits: list[models.ScoredPoint],
        history: list[ChatMessage] | None = None,
    ) -> str: ...

    def stream_generate(
        self,
        question: str,
        hits: list[models.ScoredPoint],
        history: list[ChatMessage] | None = None,
    ) -> AsyncIterator[str]: ...

    async def is_healthy(self) -> bool: ...

    async def close(self) -> None: ...


def build_messages(
    question: str,
    hits: list[models.ScoredPoint],
    history: list[ChatMessage] | None = None,
) -> list[dict[str, str]]:
    """Build grounded system, recent chat history, and user context messages."""
    context_blocks = [
        (
            f"[Source: {hit.payload['source']} | "
            f"Section: {hit.payload['section']} | "
            f"Score: {hit.score:.4f}]\n{hit.payload['text']}"
        )
        for hit in hits
    ]
    context_text = "\n\n---\n\n".join(context_blocks)
    user_prompt = f"Documentation Snippets:\n{context_text}\n\nQuestion: {question}"

    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        for turn in history[-MAX_HISTORY_MESSAGES:]:
            messages.append({"role": turn.role, "content": turn.content})
    messages.append({"role": "user", "content": user_prompt})
    return messages


def _format_transcript(question: str, history: list[ChatMessage]) -> str:
    transcript = "\n".join(
        f"{m.role.capitalize()}: {m.content}" for m in history[-MAX_HISTORY_MESSAGES:]
    )
    return f"Conversation History:\n{transcript}\n\nFollow-up Question: {question}"


class OllamaClient:
    """Thin async wrapper around Ollama's /api/chat and /api/tags endpoints."""

    def __init__(self, base_url: str, model: str, temperature: float = 0.1) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        # trust_env=False avoids system HTTP_PROXY hijacking localhost calls
        self.http = httpx.AsyncClient(trust_env=False, timeout=120.0)

    def _chat_payload(
        self,
        question: str,
        hits: list[models.ScoredPoint],
        stream: bool,
        history: list[ChatMessage] | None = None,
    ) -> dict[str, Any]:
        return {
            "model": self.model,
            "stream": stream,
            "options": {"temperature": self.temperature},
            "messages": build_messages(question, hits, history=history),
        }

    async def rewrite_question(
        self, question: str, history: list[ChatMessage] | None
    ) -> str:
        """Turn a follow-up question into a standalone search query using recent history."""
        if not history:
            return question

        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0.0},
            "messages": [
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user", "content": _format_transcript(question, history)},
            ],
        }
        try:
            resp = await self.http.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            rewritten = resp.json()["message"]["content"].strip().strip('"').strip("'")
            return rewritten or question
        except (httpx.HTTPError, KeyError):
            return question

    async def generate(
        self,
        question: str,
        hits: list[models.ScoredPoint],
        history: list[ChatMessage] | None = None,
    ) -> str:
        """Generate a complete grounded response in one HTTP call."""
        if not hits:
            return "No matching documentation chunks were found."

        resp = await self.http.post(
            f"{self.base_url}/api/chat",
            json=self._chat_payload(question, hits, stream=False, history=history),
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    async def stream_generate(
        self,
        question: str,
        hits: list[models.ScoredPoint],
        history: list[ChatMessage] | None = None,
    ) -> AsyncIterator[str]:
        """Yield incremental text tokens from Ollama's NDJSON stream."""
        if not hits:
            yield "No matching documentation chunks were found."
            return

        async with self.http.stream(
            "POST",
            f"{self.base_url}/api/chat",
            json=self._chat_payload(question, hits, stream=True, history=history),
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                token = chunk.get("message", {}).get("content", "")
                if token:
                    yield token
                if chunk.get("done"):
                    break

    async def is_healthy(self) -> bool:
        """Return True if Ollama responds on /api/tags."""
        try:
            resp = await self.http.get(f"{self.base_url}/api/tags", timeout=3.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def close(self) -> None:
        await self.http.aclose()


class GeminiClient:
    """Thin async REST client for Google Gemini (no heavy SDK required)."""

    def __init__(self, api_key: str, model: str, temperature: float = 0.1) -> None:
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.http = httpx.AsyncClient(timeout=120.0)

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

    @staticmethod
    def _to_gemini_payload(
        messages: list[dict[str, str]], temperature: float
    ) -> dict[str, Any]:
        system_parts = [
            {"text": m["content"]} for m in messages if m["role"] == "system"
        ]
        contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
            if m["role"] != "system"
        ]
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature},
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        return payload

    @staticmethod
    def _extract_text(data: dict[str, Any]) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts") or []
        return "".join(part.get("text", "") for part in parts)

    async def rewrite_question(
        self, question: str, history: list[ChatMessage] | None
    ) -> str:
        """Condense follow-up questions into standalone search queries via Gemini."""
        if not history or not self.api_key:
            return question

        messages = [
            {"role": "system", "content": REWRITE_PROMPT},
            {"role": "user", "content": _format_transcript(question, history)},
        ]
        try:
            resp = await self.http.post(
                f"{GEMINI_API_BASE}/{self.model}:generateContent",
                headers=self._headers(),
                json=self._to_gemini_payload(messages, temperature=0.0),
            )
            resp.raise_for_status()
            rewritten = self._extract_text(resp.json()).strip().strip('"').strip("'")
            return rewritten or question
        except (httpx.HTTPError, KeyError, ValueError):
            return question

    async def generate(
        self,
        question: str,
        hits: list[models.ScoredPoint],
        history: list[ChatMessage] | None = None,
    ) -> str:
        """Generate a complete grounded response via Gemini REST API."""
        if not hits:
            return "No matching documentation chunks were found."

        messages = build_messages(question, hits, history=history)
        resp = await self.http.post(
            f"{GEMINI_API_BASE}/{self.model}:generateContent",
            headers=self._headers(),
            json=self._to_gemini_payload(messages, temperature=self.temperature),
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text[:300]}")
        return self._extract_text(resp.json()) or "No response returned by Gemini."

    async def stream_generate(
        self,
        question: str,
        hits: list[models.ScoredPoint],
        history: list[ChatMessage] | None = None,
    ) -> AsyncIterator[str]:
        """Yield incremental text tokens from Gemini's SSE stream."""
        if not hits:
            yield "No matching documentation chunks were found."
            return

        messages = build_messages(question, hits, history=history)
        async with self.http.stream(
            "POST",
            f"{GEMINI_API_BASE}/{self.model}:streamGenerateContent?alt=sse",
            headers=self._headers(),
            json=self._to_gemini_payload(messages, temperature=self.temperature),
        ) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                raise RuntimeError(f"Gemini API error ({resp.status_code}): {body[:300]}")
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                raw_json = line[6:].strip()
                if not raw_json:
                    continue
                chunk = json.loads(raw_json)
                token = self._extract_text(chunk)
                if token:
                    yield token

    async def is_healthy(self) -> bool:
        """Verify Gemini API key is configured without consuming rate-limit quota."""
        return bool(self.api_key)

    async def close(self) -> None:
        await self.http.aclose()


def create_llm_client(cfg: Settings) -> LLMClientProtocol:
    """Select local Ollama or cloud Gemini based on LLM_PROVIDER."""
    if cfg.llm_provider == "gemini":
        if not cfg.gemini_api_key:
            raise ValueError("GEMINI_API_KEY must be set when LLM_PROVIDER=gemini")
        return GeminiClient(
            api_key=cfg.gemini_api_key,
            model=cfg.llm_model,
            temperature=cfg.temperature,
        )
    return OllamaClient(
        base_url=cfg.ollama_url,
        model=cfg.llm_model,
        temperature=cfg.temperature,
    )
