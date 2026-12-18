"""Model factory and checkpoint loader for ABSA classifiers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from absa_electra.types import ID2LABEL, LABEL2ID, ModelConfig


def build_model(config: ModelConfig) -> Any:
    """Instantiate an ABSA model according to config.architecture."""
    if config.architecture == "baseline":
        from absa_electra.models.baseline import build_baseline_model

        return build_baseline_model(config)
    if config.architecture == "birnn":
        from absa_electra.models.birnn import ElectraBiRNNModel

        model = ElectraBiRNNModel(config)
    elif config.architecture == "interactive_attention":
        from absa_electra.models.interactive import ElectraInteractiveAttentionModel

        model = ElectraInteractiveAttentionModel(config)
    else:
        raise ValueError(f"Unsupported architecture: {config.architecture!r}")

    model.config = model.electra.config
    model.config.num_labels = config.num_labels
    model.config.id2label = dict(ID2LABEL)
    model.config.label2id = dict(LABEL2ID)
    return model


def save_model_config(config: ModelConfig, checkpoint_dir: Path) -> Path:
    """Persist ModelConfig as JSON inside a checkpoint directory."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / "absa_model_config.json"
    path.write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    return path


def load_model_config(checkpoint_dir: Path) -> ModelConfig:
    """Load ModelConfig from absa_model_config.json (or legacy model_config.bin)."""
    json_path = checkpoint_dir / "absa_model_config.json"
    if json_path.is_file():
        return ModelConfig.from_dict(json.loads(json_path.read_text(encoding="utf-8")))

    legacy_path = checkpoint_dir / "model_config.bin"
    if legacy_path.is_file():
        import torch

        raw = torch.load(legacy_path, map_location="cpu", weights_only=False)
        return ModelConfig.from_dict(raw)

    return ModelConfig()


def load_saved_model(checkpoint_dir: Path | str) -> tuple[Any, ModelConfig]:
    """Reconstruct a model and load its weights from a saved checkpoint directory."""
    import torch

    ckpt = Path(checkpoint_dir)
    config = load_model_config(ckpt)

    if config.architecture == "baseline":
        from transformers import AutoModelForSequenceClassification

        model = AutoModelForSequenceClassification.from_pretrained(str(ckpt))
        model.eval()
        return model, config

    model = build_model(config)
    safetensors_file = ckpt / "model.safetensors"
    bin_file = ckpt / "pytorch_model.bin"
    if safetensors_file.is_file():
        from safetensors.torch import load_file

        state_dict = load_file(str(safetensors_file), device="cpu")
    elif bin_file.is_file():
        state_dict = torch.load(bin_file, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(
            f"No model.safetensors or pytorch_model.bin found in {ckpt}"
        )

    model.load_state_dict(state_dict)
    model.eval()
    return model, config


__all__ = [
    "build_model",
    "load_model_config",
    "load_saved_model",
    "save_model_config",
]
