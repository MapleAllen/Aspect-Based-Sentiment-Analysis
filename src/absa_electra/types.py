"""Domain types and constants for ABSA tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

TaskMode = Literal["term", "category"]
Polarity = Literal["positive", "negative", "neutral"]
ModelArch = Literal["baseline", "birnn", "interactive_attention"]
RNNType = Literal["lstm", "gru"]

LABEL2ID: dict[Polarity, int] = {
    "positive": 0,
    "negative": 1,
    "neutral": 2,
}
ID2LABEL: dict[int, Polarity] = {idx: label for label, idx in LABEL2ID.items()}
VALID_POLARITIES: frozenset[str] = frozenset(LABEL2ID.keys())


@dataclass(frozen=True, slots=True)
class ABSASample:
    """Single aspect-level sentiment sample for ATSA (term) or ACSA (category)."""

    text: str
    target: str
    polarity: Polarity
    mode: TaskMode
    char_from: int | None = None
    char_to: int | None = None
    augmentation_type: str | None = None


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    """Resolved paths and task mode for one named ABSA dataset preset."""

    name: str
    mode: TaskMode
    train_files: tuple[Path, ...]
    val_files: tuple[Path, ...]
    test_files: tuple[Path, ...]
    augmented_train_files: tuple[Path, ...] = ()
    primary_train_file_for_val_split: Path | None = None


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Architecture and hyperparameter configuration for a classifier."""

    architecture: ModelArch = "interactive_attention"
    backbone: str = "google/electra-base-discriminator"
    num_labels: int = 3
    rnn_type: RNNType = "lstm"
    hidden_size: int = 256
    num_layers: int = 2
    dropout: float = 0.2

    def to_dict(self) -> dict[str, object]:
        return {
            "architecture": self.architecture,
            "backbone": self.backbone,
            "num_labels": self.num_labels,
            "rnn_type": self.rnn_type,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> ModelConfig:
        return cls(
            architecture=str(raw.get("architecture", "interactive_attention")),  # type: ignore[arg-type]
            backbone=str(raw.get("backbone", raw.get("model_name", "google/electra-base-discriminator"))),
            num_labels=int(raw.get("num_labels", 3)),
            rnn_type=str(raw.get("rnn_type", "lstm")),  # type: ignore[arg-type]
            hidden_size=int(raw.get("hidden_size", 256)),
            num_layers=int(raw.get("num_layers", 2)),
            dropout=float(raw.get("dropout", 0.2)),
        )


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Training loop settings."""

    seed: int = 42
    num_train_epochs: int = 50
    learning_rate: float = 2e-5
    train_batch_size: int = 16
    eval_batch_size: int = 16
    max_length: int = 128
    early_stopping_patience: int = 5
    fp16: bool = False
    output_root: Path = field(default_factory=lambda: Path("outputs"))
