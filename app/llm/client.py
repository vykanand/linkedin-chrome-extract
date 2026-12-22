"""Async client for vLLM's OpenAI-compatible chat endpoint."""

from __future__ import annotations

import json
from typing import Any, Optional

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import get_settings


class VLLMClient:
    """Thin async wrapper around vLLM /v1/chat/completions."""

    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None):
        settings = get_settings()
        self.base_url = (base_url or settings.VLLM_BASE_URL).rstrip("/")
        self.api_key = api_key or settings.VLLM_API_KEY
        self.timeout = settings.VLLM_TIMEOUT
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers=headers,
                timeout=self.timeout,
            )
        return self._client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.ConnectError)),
        reraise=True,
    )
    async def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        guided_json: Optional[dict[str, Any]] = None,
        seed: Optional[int] = None,
    ) -> str:
        """Send a chat completion and return the assistant message content."""
        client = await self._get_client()
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if guided_json is not None:
            # vLLM guided decoding (powered by Outlines) constrains tokens to the schema.
            payload["guided_json"] = guided_json
        if seed is not None:
            payload["seed"] = seed

        resp = await client.post("/v1/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
