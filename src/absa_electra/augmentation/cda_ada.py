"""Unified CDA, ADA, and CADA data augmentation for ATSA and ACSA."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Literal

from absa_electra.augmentation.llm_client import AsyncChatClient
from absa_electra.types import ABSASample, TaskMode

Strategy = Literal["CDA", "ADA", "CADA"]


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


def _locate_term(text: str, term: str) -> tuple[int, int] | None:
    start = text.find(term)
    if start == -1:
        return None
    return start, start + len(term)


async def _run_cda(
    sample: ABSASample,
    client: AsyncChatClient,
    semaphore: asyncio.Semaphore,
    temperature: float,
) -> ABSASample | None:
    async with semaphore:
        generated = await client.complete(build_cda_prompt(sample), temperature=temperature)
        if not generated or generated.lower() == sample.text.lower() or len(generated) <= 5:
            return None
        if sample.mode == "category":
            return ABSASample(
                text=generated,
                target=sample.target,
                polarity=sample.polarity,
                mode="category",
                augmentation_type="CDA",
            )
        span = _locate_term(generated, sample.target)
        if span is None:
            return None
        return ABSASample(
            text=generated,
            target=sample.target,
            polarity=sample.polarity,
            mode="term",
            char_from=span[0],
            char_to=span[1],
            augmentation_type="CDA",
        )


async def _run_ada(
    sample: ABSASample,
    client: AsyncChatClient,
    semaphore: asyncio.Semaphore,
    temperature: float,
    max_retries: int,
) -> ABSASample | None:
    async with semaphore:
        for _ in range(max_retries):
            new_term = await client.complete(build_ada_prompt(sample), temperature=temperature)
            if not new_term or new_term.lower() == sample.target.lower():
                continue
            final_text = sample.text.replace(sample.target, new_term, 1)
            span = _locate_term(final_text, new_term)
            if span is not None:
                return ABSASample(
                    text=final_text,
                    target=new_term,
                    polarity=sample.polarity,
                    mode="term",
                    char_from=span[0],
                    char_to=span[1],
                    augmentation_type="ADA",
                )
        return None


async def _run_cada(
    sample: ABSASample,
    client: AsyncChatClient,
    semaphore: asyncio.Semaphore,
    temperature_cda: float,
    temperature_ada: float,
) -> ABSASample | None:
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
        return ABSASample(
            text=final_text,
            target=new_term,
            polarity=sample.polarity,
            mode="term",
            char_from=span[0],
            char_to=span[1],
            augmentation_type="CADA",
        )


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
    tasks = []
    for sample in samples:
        for strategy in active:
            if strategy == "CDA":
                tasks.append(_run_cda(sample, client, semaphore, temperature_cda))
            elif strategy == "ADA":
                tasks.append(_run_ada(sample, client, semaphore, temperature_ada, max_ada_retries))
            elif strategy == "CADA":
                tasks.append(_run_cada(sample, client, semaphore, temperature_cda, temperature_ada))

    results = await asyncio.gather(*tasks)
    return [item for item in results if item is not None]
