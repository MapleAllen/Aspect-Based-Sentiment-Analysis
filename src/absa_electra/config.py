"""Domain types, constants, and YAML configuration loaders."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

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
        arch = str(raw.get("architecture", "interactive_attention"))
        if arch not in ("baseline", "birnn", "interactive_attention"):
            raise ValueError(f"Unsupported architecture: {arch!r}")
        rnn_type = str(raw.get("rnn_type", "lstm"))
        if rnn_type not in ("lstm", "gru"):
            raise ValueError(f"Unsupported rnn_type: {rnn_type!r}")
        return cls(
            architecture=arch,  # type: ignore[arg-type]
            backbone=str(raw.get("backbone", raw.get("model_name", "google/electra-base-discriminator"))),
            num_labels=int(raw.get("num_labels", 3)),
            rnn_type=rnn_type,  # type: ignore[arg-type]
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


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root by walking upward for pyproject.toml."""
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


def _resolve_paths(items: list[str] | None, root: Path) -> tuple[Path, ...]:
    if not items:
        return ()
    return tuple((root / item).resolve() if not Path(item).is_absolute() else Path(item) for item in items)


def load_dataset_configs(
    config_path: Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, DatasetConfig]:
    """Load all named dataset presets from configs/datasets.yaml."""
    root = repo_root or find_repo_root()
    path = config_path or (root / "configs" / "datasets.yaml")
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = raw.get("datasets", {})
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"No dataset presets found in {path}")

    configs: dict[str, DatasetConfig] = {}
    for name, entry in entries.items():
        mode: TaskMode = entry["mode"]
        if mode not in ("term", "category"):
            raise ValueError(f"Dataset '{name}' has invalid mode '{mode}'. Expected 'term' or 'category'.")
        primary_raw = entry.get("primary_train_file_for_val_split")
        primary_path = (
            (root / primary_raw).resolve()
            if primary_raw and not Path(primary_raw).is_absolute()
            else (Path(primary_raw) if primary_raw else None)
        )
        configs[name] = DatasetConfig(
            name=name,
            mode=mode,
            train_files=_resolve_paths(entry.get("train_files"), root),
            val_files=_resolve_paths(entry.get("val_files"), root),
            test_files=_resolve_paths(entry.get("test_files"), root),
            augmented_train_files=_resolve_paths(entry.get("augmented_train_files"), root),
            primary_train_file_for_val_split=primary_path,
        )
    return configs


def load_training_bundle(
    config_path: Path | None = None,
    repo_root: Path | None = None,
) -> tuple[ModelConfig, TrainingConfig]:
    """Load ModelConfig and TrainingConfig from a YAML experiment or training config."""
    root = repo_root or find_repo_root()
    path = config_path or (root / "configs" / "training.yaml")
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    model_cfg = ModelConfig.from_dict(raw.get("model", {}))
    train_raw = raw.get("training", {})
    output_root_raw = train_raw.get("output_root", "outputs")
    output_root = (
        Path(output_root_raw)
        if Path(output_root_raw).is_absolute()
        else (root / output_root_raw).resolve()
    )
    train_cfg = TrainingConfig(
        seed=int(train_raw.get("seed", 42)),
        num_train_epochs=int(train_raw.get("num_train_epochs", 50)),
        learning_rate=float(train_raw.get("learning_rate", 2e-5)),
        train_batch_size=int(train_raw.get("train_batch_size", 16)),
        eval_batch_size=int(train_raw.get("eval_batch_size", 16)),
        max_length=int(train_raw.get("max_length", 128)),
        early_stopping_patience=int(train_raw.get("early_stopping_patience", 5)),
        fp16=bool(train_raw.get("fp16", False)),
        output_root=output_root,
    )
    return model_cfg, train_cfg
