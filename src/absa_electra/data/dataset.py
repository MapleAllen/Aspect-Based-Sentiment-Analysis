"""Dataset loading, stratified splitting, and tokenization for Hugging Face Trainer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from absa_electra.data.parsers import parse_xml_samples, sanitize_xml_file
from absa_electra.types import LABEL2ID, ABSASample, DatasetConfig


@dataclass(frozen=True, slots=True)
class LoadedSplits:
    """Train, validation, and test splits for one experiment."""

    train: list[ABSASample]
    val: list[ABSASample]
    test: list[ABSASample]


def _load_file(path: Path, mode: str, *, sanitize_deepseek: bool = True) -> list[ABSASample]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    file_to_parse = path
    if sanitize_deepseek and "deepseek" in path.name.lower():
        file_to_parse = sanitize_xml_file(path)
    return parse_xml_samples(file_to_parse, mode)  # type: ignore[arg-type]


def _stratified_split(
    samples: list[ABSASample],
    *,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[ABSASample], list[ABSASample]]:
    from sklearn.model_selection import train_test_split

    labels = [s.polarity for s in samples]
    try:
        train_part, val_part = train_test_split(
            samples,
            test_size=val_ratio,
            random_state=seed,
            stratify=labels,
        )
    except ValueError:
        train_part, val_part = train_test_split(
            samples,
            test_size=val_ratio,
            random_state=seed,
        )
    return list(train_part), list(val_part)


def load_dataset_splits(
    config: DatasetConfig,
    *,
    include_augmented: bool = False,
    val_ratio: float = 0.2,
    split_seed: int = 42,
) -> LoadedSplits:
    """Load train, validation, and test splits according to DatasetConfig."""
    train_files = list(config.train_files)
    if include_augmented:
        train_files.extend(config.augmented_train_files)

    train_samples: list[ABSASample] = []
    val_samples: list[ABSASample] = []

    primary = config.primary_train_file_for_val_split
    if primary is not None and not config.val_files:
        primary_data = _load_file(primary, config.mode)
        primary_train, primary_val = _stratified_split(
            primary_data, val_ratio=val_ratio, seed=split_seed
        )
        train_samples.extend(primary_train)
        val_samples.extend(primary_val)
        remaining_train_files = [p for p in train_files if p != primary]
    else:
        remaining_train_files = train_files

    for path in remaining_train_files:
        train_samples.extend(_load_file(path, config.mode))

    for path in config.val_files:
        val_samples.extend(_load_file(path, config.mode))

    if not val_samples and train_samples:
        train_samples, val_samples = _stratified_split(
            train_samples, val_ratio=val_ratio, seed=split_seed
        )

    test_samples: list[ABSASample] = []
    for path in config.test_files:
        test_samples.extend(_load_file(path, config.mode))

    if not train_samples or not test_samples:
        raise ValueError(f"Dataset '{config.name}' has empty train or test split.")

    return LoadedSplits(train=train_samples, val=val_samples, test=test_samples)


def to_hf_dataset(samples: list[ABSASample], tokenizer: Any, *, max_length: int = 128) -> Any:
    """Convert ABSASamples into a tokenized Hugging Face Dataset with token_type_ids."""
    from datasets import Dataset

    dataset = Dataset.from_dict(
        {
            "text": [s.text for s in samples],
            "target": [s.target for s in samples],
            "labels": [LABEL2ID[s.polarity] for s in samples],
        }
    )

    def _tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
        encoded = tokenizer(
            batch["text"],
            batch["target"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        if "token_type_ids" not in encoded:
            raise ValueError("Tokenizer did not return token_type_ids required for aspect masking.")
        return encoded

    return dataset.map(_tokenize, batched=True)
