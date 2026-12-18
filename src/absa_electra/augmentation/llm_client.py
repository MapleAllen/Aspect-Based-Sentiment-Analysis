"""OpenAI-compatible async chat client configured via environment variables."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Protocol


class AsyncChatClient(Protocol):
    """Minimal chat completion interface used by augmentation pipelines."""

    async def complete(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.5,
        max_tokens: int = 150,
        top_p: float | None = None,
    ) -> str | None: ...


@dataclass(frozen=True, slots=True)
class LLMSettings:
    """Connection settings loaded from environment variables or CLI overrides."""

    api_key: str
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-chat"

    @classmethod
    def from_env(
        cls,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> LLMSettings:
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass

        resolved_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        if not resolved_key:
            raise ValueError(
                "Missing API key. Set OPENAI_API_KEY (or DEEPSEEK_API_KEY) in your environment or .env file."
            )
        resolved_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
        resolved_model = model or os.getenv("OPENAI_MODEL", "deepseek-chat")
        return cls(api_key=resolved_key, base_url=resolved_url, model=resolved_model)


class LLMClient:
    """Async OpenAI-compatible client with bounded retries."""

    def __init__(self, settings: LLMSettings, *, max_retries: int = 3, retry_delay: float = 2.0) -> None:
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=settings.api_key, base_url=settings.base_url)
        self._model = settings.model
        self._max_retries = max_retries
        self._retry_delay = retry_delay

    async def complete(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.5,
        max_tokens: int = 150,
        top_p: float | None = None,
    ) -> str | None:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, object] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if top_p is not None:
            kwargs["top_p"] = top_p

        for attempt in range(self._max_retries):
            try:
                response = await self._client.chat.completions.create(**kwargs)  # type: ignore[arg-type]
                content = (response.choices[0].message.content or "").strip()
                if content.startswith('"') and content.endswith('"') and len(content) >= 2:
                    content = content[1:-1]
                return content
            except Exception as exc:
                if attempt + 1 < self._max_retries:
                    await asyncio.sleep(self._retry_delay)
                else:
                    print(f"API call failed after {self._max_retries} attempts: {exc}")
        return None
