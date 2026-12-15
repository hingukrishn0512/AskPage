"""Configurable async LLM client abstraction supporting Groq, Gemini, and Claude with retries & SSE."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMConfigurationError(RuntimeError):
    """Raised when the selected LLM provider has no valid API key configured."""


class TransientLLMError(RuntimeError):
    """Raised on transient HTTP 429 / 5xx errors eligible for exponential retry."""


@dataclass(slots=True)
class LLMResult:
    """Normalized non-streaming LLM completion output."""

    text: str
    tokens_in: int
    tokens_out: int
    ttft_ms: float
    total_ms: float
    provider: str
    model: str


@dataclass(slots=True)
class StreamTokenEvent:
    """Streaming delta or final usage summary emitted by an LLM provider."""

    delta: str = ""
    done: bool = False
    tokens_in: int = 0
    tokens_out: int = 0
    ttft_ms: float = 0.0
    total_ms: float = 0.0


class BaseLLMClient(Protocol):
    """Protocol for LLM providers allowing seamless mocking in pytest."""

    provider: str
    model: str

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResult:
        """Generate a complete response."""
        ...

    def stream(
        self, system_prompt: str, user_prompt: str
    ) -> AsyncIterator[StreamTokenEvent]:
        """Stream response deltas followed by a final usage event."""
        ...


def _approx_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.3)) if text else 0


class ConfigurableLLMClient:
    """Async httpx client implementing Groq, Gemini, and Anthropic Claude APIs."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.provider = self.settings.llm_provider
        self.model = self.settings.llm_model

    def _get_api_key(self) -> str:
        if self.provider == "groq":
            key = (self.settings.groq_api_key or "").strip()
        elif self.provider == "gemini":
            key = (self.settings.gemini_api_key or "").strip()
        elif self.provider == "claude":
            key = (self.settings.anthropic_api_key or "").strip()
        else:
            raise LLMConfigurationError(f"Unsupported LLM_PROVIDER: {self.provider}")

        if not key or key.startswith("your_"):
            raise LLMConfigurationError(
                f"API key for LLM_PROVIDER='{self.provider}' is not configured in environment/.env."
            )
        return key

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError, TransientLLMError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
        reraise=True,
    )
    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResult:
        """Call the configured LLM provider and return normalized text + token telemetry."""
        api_key = self._get_api_key()
        t0 = time.perf_counter()

        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
            if self.provider == "groq":
                text, tin, tout = await self._call_groq(client, api_key, system_prompt, user_prompt)
            elif self.provider == "gemini":
                text, tin, tout = await self._call_gemini(client, api_key, system_prompt, user_prompt)
            else:
                text, tin, tout = await self._call_claude(client, api_key, system_prompt, user_prompt)

        total_ms = round((time.perf_counter() - t0) * 1000, 2)
        return LLMResult(
            text=text.strip(),
            tokens_in=tin or _approx_tokens(system_prompt + user_prompt),
            tokens_out=tout or _approx_tokens(text),
            ttft_ms=total_ms,
            total_ms=total_ms,
            provider=self.provider,
            model=self.model,
        )

    async def _call_groq(
        self, client: httpx.AsyncClient, api_key: str, system_prompt: str, user_prompt: str
    ) -> tuple[str, int, int]:
        resp = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": self.settings.llm_temperature,
                "max_tokens": self.settings.llm_max_tokens,
            },
        )
        if resp.status_code in (429, 500, 502, 503, 504):
            raise TransientLLMError(f"Groq HTTP {resp.status_code}: {resp.text[:200]}")
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

    async def _call_gemini(
        self, client: httpx.AsyncClient, api_key: str, system_prompt: str, user_prompt: str
    ) -> tuple[str, int, int]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={api_key}"
        )
        resp = await client.post(
            url,
            json={
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": self.settings.llm_temperature,
                    "maxOutputTokens": self.settings.llm_max_tokens,
                },
            },
        )
        if resp.status_code in (429, 500, 502, 503, 504):
            raise TransientLLMError(f"Gemini HTTP {resp.status_code}: {resp.text[:200]}")
        resp.raise_for_status()
        data = resp.json()
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts)
        usage = data.get("usageMetadata", {})
        return (
            text,
            int(usage.get("promptTokenCount", 0)),
            int(usage.get("candidatesTokenCount", 0)),
        )

    async def _call_claude(
        self, client: httpx.AsyncClient, api_key: str, system_prompt: str, user_prompt: str
    ) -> tuple[str, int, int]:
        resp = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
                "temperature": self.settings.llm_temperature,
                "max_tokens": self.settings.llm_max_tokens,
            },
        )
        if resp.status_code in (429, 500, 502, 503, 504):
            raise TransientLLMError(f"Claude HTTP {resp.status_code}: {resp.text[:200]}")
        resp.raise_for_status()
        data = resp.json()
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        usage = data.get("usage", {})
        return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))

    async def stream(
        self, system_prompt: str, user_prompt: str
    ) -> AsyncIterator[StreamTokenEvent]:
        """Stream token deltas from the active provider with TTFT tracking."""
        api_key = self._get_api_key()
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        acc_text: list[str] = []
        tin = 0
        tout = 0

        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
            if self.provider == "groq":
                async with client.stream(
                    "POST",
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": self.settings.llm_temperature,
                        "max_tokens": self.settings.llm_max_tokens,
                        "stream": True,
                    },
                ) as resp:
                    if resp.status_code in (429, 500, 502, 503, 504):
                        raise TransientLLMError(f"Groq Stream HTTP {resp.status_code}")
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        payload = line[6:].strip()
                        if payload == "[DONE]":
                            break
                        chunk = json.loads(payload)
                        delta = (
                            chunk.get("choices", [{}])[0].get("delta", {}).get("content") or ""
                        )
                        if delta:
                            if ttft_ms is None:
                                ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
                            acc_text.append(delta)
                            yield StreamTokenEvent(delta=delta)
                        if chunk.get("x_groq", {}).get("usage"):
                            u = chunk["x_groq"]["usage"]
                            tin = int(u.get("prompt_tokens", 0))
                            tout = int(u.get("completion_tokens", 0))

            elif self.provider == "claude":
                async with client.stream(
                    "POST",
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "system": system_prompt,
                        "messages": [{"role": "user", "content": user_prompt}],
                        "temperature": self.settings.llm_temperature,
                        "max_tokens": self.settings.llm_max_tokens,
                        "stream": True,
                    },
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        chunk = json.loads(line[6:].strip())
                        ev_type = chunk.get("type")
                        if ev_type == "message_start":
                            tin = int(chunk.get("message", {}).get("usage", {}).get("input_tokens", 0))
                        elif ev_type == "content_block_delta":
                            delta = chunk.get("delta", {}).get("text", "")
                            if delta:
                                if ttft_ms is None:
                                    ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
                                acc_text.append(delta)
                                yield StreamTokenEvent(delta=delta)
                        elif ev_type == "message_delta":
                            tout = int(chunk.get("usage", {}).get("output_tokens", tout))

            else:
                # Gemini SSE streaming
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.model}:streamGenerateContent?alt=sse&key={api_key}"
                )
                async with client.stream(
                    "POST",
                    url,
                    json={
                        "system_instruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                        "generationConfig": {
                            "temperature": self.settings.llm_temperature,
                            "maxOutputTokens": self.settings.llm_max_tokens,
                        },
                    },
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        chunk = json.loads(line[6:].strip())
                        cands = chunk.get("candidates", [])
                        if cands:
                            parts = cands[0].get("content", {}).get("parts", [])
                            delta = "".join(p.get("text", "") for p in parts)
                            if delta:
                                if ttft_ms is None:
                                    ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
                                acc_text.append(delta)
                                yield StreamTokenEvent(delta=delta)
                        if chunk.get("usageMetadata"):
                            u = chunk["usageMetadata"]
                            tin = int(u.get("promptTokenCount", tin))
                            tout = int(u.get("candidatesTokenCount", tout))

        total_ms = round((time.perf_counter() - t0) * 1000, 2)
        full_out = "".join(acc_text)
        yield StreamTokenEvent(
            done=True,
            tokens_in=tin or _approx_tokens(system_prompt + user_prompt),
            tokens_out=tout or _approx_tokens(full_out),
            ttft_ms=ttft_ms if ttft_ms is not None else total_ms,
            total_ms=total_ms,
        )


def get_llm_client() -> ConfigurableLLMClient:
    """Return configured LLM client."""
    return ConfigurableLLMClient()
