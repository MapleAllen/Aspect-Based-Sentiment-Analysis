"""LLM elaboration augmentation with MD5 checkpointing for ATSA and ACSA."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from absa_electra.augmentation.llm_client import AsyncChatClient
from absa_electra.types import ABSASample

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


def sample_fingerprint(sample: ABSASample) -> str:
    """Stable MD5 key for checkpointing augmented samples."""
    payload = f"{sample.mode}|{sample.text}|{sample.target}|{sample.polarity}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def load_cache(cache_path: Path | None) -> dict[str, dict[str, Any]]:
    if cache_path is None or not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_cache(cache_path: Path | None, mapping: dict[str, dict[str, Any]]) -> None:
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")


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
    cache = load_cache(cache_path)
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
                if ";" in generated:
                    tail = generated.split(";", 1)[1].strip()
                    final_text = f"{sample.text}; {tail}"
                else:
                    final_text = f"{sample.text}; {generated.strip()}"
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
            return ABSASample(
                text=final_text,
                target=sample.target,
                polarity=sample.polarity,
                mode=sample.mode,
                char_from=new_from,
                char_to=new_to,
                augmentation_type="elaboration",
            )

    results = await asyncio.gather(*(_process(s) for s in pending))
    save_cache(cache_path, cache)
    return [item for item in results if item is not None]
