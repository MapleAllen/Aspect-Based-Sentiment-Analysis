"""Baseline ELECTRA sequence classification model."""

from __future__ import annotations

from typing import Any

from absa_electra.types import ID2LABEL, LABEL2ID, ModelConfig


def build_baseline_model(config: ModelConfig) -> Any:
    """Create a standard Hugging Face sequence classifier on top of the backbone."""
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(
        config.backbone,
        num_labels=config.num_labels,
        id2label=dict(ID2LABEL),
        label2id=dict(LABEL2ID),
    )
