"""LLM-based data augmentation (OpenAI-compatible client, CDA/ADA/CADA, and elaboration)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from absa_electra.config import ABSASample, TaskMode

Strategy = Literal["CDA", "ADA", "CADA"]

PERSONA_PROMPTS: dict[str, str] = {
    "default": "You are a helpful assistant. Please follow the user's instructions carefully.",
    "expert": (
        "You are a meticulous data scientist creating a gold-standard dataset for training AI models. "
        "Your perspective is analytical, objective, and precise. Your language is formal and clear."
    ),
    "tech_reviewer": (
        "You are a discerning tech reviewer writing for a popular blog. You have a keen eye for detail "
        "about laptop features and use authentic technical terminology."
    ),
    "student": (
        "You are a university student reviewing a recently purchased laptop for studying, media, and light gaming. "
        "Your language is informal, conversational, and focuses on value for money."
    ),
}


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
        return cls(
            api_key=resolved_key,
            base_url=base_url or os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1"),
            model=model or os.getenv("OPENAI_MODEL", "deepseek-chat"),
        )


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


def build_cda_prompt(sample: ABSASample) -> str:
    """Build a context-focused data augmentation (CDA) prompt."""
    if sample.mode == "category":
        return (
            "You are a data augmentation assistant for aspect-level sentiment analysis.\n"
            "Generate one new sentence by paraphrasing the original sentence.\n"
            f'1. Keep the discussion about the aspect category "{sample.target}".\n'
            f'2. Preserve the sentiment polarity "{sample.polarity}".\n'
            "3. Output a single complete sentence with no extra explanation.\n"
            "4. Do not change clauses describing other categories.\n\n"
            f'Original Sentence: "{sample.text}"\n'
            f'Aspect Category: "{sample.target}"\n'
            f'Sentiment Polarity: "{sample.polarity}"\n'
            "Generated Output:"
        )
    return (
        f'Given the sentence: "{sample.text}", and the aspect term "{sample.target}".\n'
        "Generate one new sentence by paraphrasing. "
        f'Keep the exact aspect term "{sample.target}", the sentence meaning, '
        f'and the sentiment polarity "{sample.polarity}" towards "{sample.target}" unchanged.\n'
        'Example: "The food is incredible and I am more than satisfied." -> '
        '"The food is extraordinary and I am more than content."\n'
        "Output only the new sentence."
    )


def build_ada_prompt(sample: ABSASample) -> str:
    """Build an aspect-focused data augmentation (ADA) prompt for ATSA samples."""
    return (
        f'Given the sentence: "{sample.text}", and the aspect term "{sample.target}".\n'
        "Replace the aspect term with a semantically suitable new aspect term while keeping "
        f'the sentiment polarity "{sample.polarity}" unchanged.\n'
        'Example: Source term "beef" -> New term "mutton".\n'
        "Output only the new aspect term."
    )


def build_elaboration_prompt(sample: ABSASample) -> str:
    """Build a semicolon-elaboration prompt for ATSA or ACSA."""
    target_label = "Aspect Category" if sample.mode == "category" else "Aspect Term"
    return (
        "You are a data augmentation assistant for aspect-level sentiment analysis.\n"
        "Your generated sentence must strictly follow this format:\n"
        '1. Start with the "Original Sentence".\n'
        "2. Append a semicolon ';'.\n"
        f'3. Append a short phrase that explicitly mentions "{sample.target}" '
        f'and reflects the "{sample.polarity}" sentiment.\n'
        "4. Output one complete sentence (10 to 50 words) with no extra explanation.\n\n"
        f'Original Sentence: "{sample.text}"\n'
        f'{target_label}: "{sample.target}"\n'
        f'Sentiment Polarity: "{sample.polarity}"\n'
        "Generated Output:"
    )


def _locate_term(text: str, term: str) -> tuple[int, int] | None:
    start = text.find(term)
    return None if start == -1 else (start, start + len(term))


async def augment_cda_ada(
    samples: Sequence[ABSASample],
    client: AsyncChatClient,
    *,
    mode: TaskMode,
    strategies: Sequence[Strategy] = ("CDA",),
    max_concurrency: int = 50,
    temperature_cda: float = 0.3,
    temperature_ada: float = 1.0,
    max_ada_retries: int = 3,
) -> list[ABSASample]:
    """Run CDA, ADA, and/or CADA augmentation over a sequence of ABSA samples."""
    active: list[Strategy] = list(strategies)
    if mode == "category":
        active = [s for s in active if s == "CDA"]
        if not active:
            raise ValueError("ACSA mode only supports the 'CDA' strategy.")

    semaphore = asyncio.Semaphore(max_concurrency)

    async def _run_cda(sample: ABSASample) -> ABSASample | None:
        async with semaphore:
            generated = await client.complete(build_cda_prompt(sample), temperature=temperature_cda)
            if not generated or generated.lower() == sample.text.lower() or len(generated) <= 5:
                return None
            if sample.mode == "category":
                return ABSASample(generated, sample.target, sample.polarity, "category", augmentation_type="CDA")
            span = _locate_term(generated, sample.target)
            if span is None:
                return None
            return ABSASample(generated, sample.target, sample.polarity, "term", span[0], span[1], "CDA")

    async def _run_ada(sample: ABSASample) -> ABSASample | None:
        async with semaphore:
            for _ in range(max_ada_retries):
                new_term = await client.complete(build_ada_prompt(sample), temperature=temperature_ada)
                if not new_term or new_term.lower() == sample.target.lower():
                    continue
                final_text = sample.text.replace(sample.target, new_term, 1)
                span = _locate_term(final_text, new_term)
                if span is not None:
                    return ABSASample(final_text, new_term, sample.polarity, "term", span[0], span[1], "ADA")
            return None

    async def _run_cada(sample: ABSASample) -> ABSASample | None:
        async with semaphore:
            generated_ctx, new_term = await asyncio.gather(
                client.complete(build_cda_prompt(sample), temperature=temperature_cda),
                client.complete(build_ada_prompt(sample), temperature=temperature_ada),
            )
            if not generated_ctx or not new_term or new_term.lower() == sample.target.lower():
                return None
            if sample.target not in generated_ctx:
                return None
            final_text = generated_ctx.replace(sample.target, new_term, 1)
            span = _locate_term(final_text, new_term)
            if span is None:
                return None
            return ABSASample(final_text, new_term, sample.polarity, "term", span[0], span[1], "CADA")

    tasks = []
    for sample in samples:
        for strategy in active:
            if strategy == "CDA":
                tasks.append(_run_cda(sample))
            elif strategy == "ADA":
                tasks.append(_run_ada(sample))
            elif strategy == "CADA":
                tasks.append(_run_cada(sample))

    results = await asyncio.gather(*tasks)
    return [item for item in results if item is not None]


def sample_fingerprint(sample: ABSASample) -> str:
    """Stable MD5 key for checkpointing augmented samples."""
    payload = f"{sample.mode}|{sample.text}|{sample.target}|{sample.polarity}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def _load_cache(cache_path: Path | None) -> dict[str, dict[str, Any]]:
    if cache_path is None or not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _save_cache(cache_path: Path | None, mapping: dict[str, dict[str, Any]]) -> None:
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")


async def augment_elaboration(
    samples: Sequence[ABSASample],
    client: AsyncChatClient,
    *,
    persona: str = "expert",
    cache_path: Path | None = None,
    max_samples: int | None = None,
    max_concurrency: int = 50,
    temperature: float = 0.2,
    top_p: float = 0.5,
) -> list[ABSASample]:
    """Generate semicolon-elaborated samples with optional MD5 resume cache."""
    if persona not in PERSONA_PROMPTS:
        raise ValueError(f"Unknown persona {persona!r}. Choose from {sorted(PERSONA_PROMPTS)}")

    system_prompt = PERSONA_PROMPTS[persona]
    cache = _load_cache(cache_path)
    selected = list(samples[:max_samples] if max_samples is not None else samples)
    pending = [s for s in selected if sample_fingerprint(s) not in cache]
    semaphore = asyncio.Semaphore(max_concurrency)

    async def _process(sample: ABSASample) -> ABSASample | None:
        async with semaphore:
            generated = await client.complete(
                build_elaboration_prompt(sample),
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=100,
                top_p=top_p,
            )
            if not generated:
                return None

            if sample.mode == "category":
                tail = generated.split(";", 1)[1].strip() if ";" in generated else generated.strip()
                final_text = f"{sample.text}; {tail}"
                new_from, new_to = None, None
            else:
                final_text = generated.strip()
                start = final_text.find(sample.target)
                new_from = start if start != -1 else sample.char_from
                new_to = (start + len(sample.target)) if start != -1 else sample.char_to

            cache[sample_fingerprint(sample)] = {
                "original_text": sample.text,
                "target": sample.target,
                "polarity": sample.polarity,
                "generated_text": final_text,
            }
            return ABSASample(final_text, sample.target, sample.polarity, sample.mode, new_from, new_to, "elaboration")

    results = await asyncio.gather(*(_process(s) for s in pending))
    _save_cache(cache_path, cache)
    return [item for item in results if item is not None]
