"""ABSA model architectures (baseline, BiRNN, interactive attention) and checkpoint I/O."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from absa.config import ID2LABEL, LABEL2ID, ModelConfig


def _build_bidirectional_rnn(
    input_size: int,
    *,
    rnn_type: str,
    hidden_size: int,
    num_layers: int,
    dropout: float,
) -> Any:
    import torch.nn as nn

    if rnn_type == "lstm":
        rnn_cls: type[nn.RNNBase] = nn.LSTM
    elif rnn_type == "gru":
        rnn_cls = nn.GRU
    else:
        raise ValueError(f"rnn_type must be 'lstm' or 'gru', got {rnn_type!r}")

    return rnn_cls(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        batch_first=True,
        bidirectional=True,
        dropout=dropout if num_layers > 1 else 0.0,
    )


def _define_custom_models() -> tuple[type[Any], type[Any], type[Any]]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel

    class InteractiveAttention(nn.Module):
        """Attend over sequence hidden states using a projected query vector."""

        def __init__(self, hidden_size: int, dropout: float = 0.1) -> None:
            super().__init__()
            self.transform = nn.Linear(hidden_size, hidden_size)
            self.dropout = nn.Dropout(dropout)

        def forward(
            self,
            context_hidden_states: torch.Tensor,
            query_vector: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            *,
            return_weights: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            transformed = self.dropout(torch.tanh(self.transform(context_hidden_states)))
            scores = torch.bmm(transformed, query_vector.unsqueeze(2)).squeeze(2)
            if attention_mask is not None:
                scores = scores.masked_fill(attention_mask == 0, torch.finfo(scores.dtype).min)
            raw_weights = F.softmax(scores, dim=1)
            pooled = torch.sum(self.dropout(raw_weights).unsqueeze(-1) * context_hidden_states, dim=1)
            return (pooled, raw_weights) if return_weights else pooled

    class ABSABiRNNModel(nn.Module):
        """ABSA classifier combining encoder [CLS] output with mean-pooled BiRNN features."""

        def __init__(self, config: ModelConfig) -> None:
            super().__init__()
            self.model_config = config
            self.encoder = AutoModel.from_pretrained(config.backbone)
            encoder_dim = self.encoder.config.hidden_size
            self.rnn = _build_bidirectional_rnn(
                encoder_dim,
                rnn_type=config.rnn_type,
                hidden_size=config.hidden_size,
                num_layers=config.num_layers,
                dropout=config.dropout,
            )
            self.dropout = nn.Dropout(config.dropout)
            self.classifier = nn.Linear(encoder_dim + config.hidden_size * 2, config.num_labels)

        def forward(
            self,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            token_type_ids: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, ...]:
            encoder_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if token_type_ids is not None and getattr(self.encoder.config, "type_vocab_size", 0) > 1:
                encoder_kwargs["token_type_ids"] = token_type_ids
            sequence_output = self.encoder(**encoder_kwargs).last_hidden_state
            cls_output = sequence_output[:, 0, :]
            rnn_output, _ = self.rnn(sequence_output)
            combined = torch.cat((cls_output, torch.mean(rnn_output, dim=1)), dim=1)
            logits = self.classifier(self.dropout(combined))
            if labels is not None:
                return (F.cross_entropy(logits, labels), logits)
            return (logits,)

    class ABSAInteractiveAttentionModel(nn.Module):
        """ABSA classifier with Transformer encoder, BiRNN, and interactive attention."""

        def __init__(self, config: ModelConfig) -> None:
            super().__init__()
            self.model_config = config
            self.encoder = AutoModel.from_pretrained(config.backbone)
            encoder_dim = self.encoder.config.hidden_size
            rnn_output_dim = config.hidden_size * 2

            self.rnn = _build_bidirectional_rnn(
                encoder_dim,
                rnn_type=config.rnn_type,
                hidden_size=config.hidden_size,
                num_layers=config.num_layers,
                dropout=config.dropout,
            )
            self.W_aspect = nn.Linear(rnn_output_dim, rnn_output_dim)
            self.W_context = nn.Linear(rnn_output_dim, rnn_output_dim)
            self.aspect_to_context_attn = InteractiveAttention(rnn_output_dim, config.dropout)
            self.context_to_aspect_attn = InteractiveAttention(rnn_output_dim, config.dropout)
            self.fusion = nn.Sequential(
                nn.Linear(rnn_output_dim * 2, rnn_output_dim),
                nn.LayerNorm(rnn_output_dim),
                nn.Tanh(),
                nn.Dropout(config.dropout),
            )
            self.dropout = nn.Dropout(config.dropout)
            self.classifier = nn.Linear(encoder_dim + rnn_output_dim, config.num_labels)

        def forward(
            self,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            token_type_ids: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            *,
            return_attention: bool = False,
        ) -> tuple[torch.Tensor, ...]:
            if token_type_ids is None:
                raise ValueError("token_type_ids is required to separate context (0) and aspect (1).")

            encoder_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if getattr(self.encoder.config, "type_vocab_size", 0) > 1:
                encoder_kwargs["token_type_ids"] = token_type_ids
            sequence_output = self.encoder(**encoder_kwargs).last_hidden_state
            cls_output = sequence_output[:, 0, :]
            rnn_output, _ = self.rnn(sequence_output)

            aspect_mask = token_type_ids == 1
            context_mask = (token_type_ids == 0) & (attention_mask == 1)

            aspect_repr = (rnn_output * aspect_mask.float().unsqueeze(-1)).sum(dim=1) / aspect_mask.sum(
                dim=1, keepdim=True
            ).clamp(min=1)
            context_repr = (rnn_output * context_mask.float().unsqueeze(-1)).sum(dim=1) / context_mask.sum(
                dim=1, keepdim=True
            ).clamp(min=1)

            aspect_query = torch.tanh(self.W_aspect(aspect_repr))
            context_query = torch.tanh(self.W_context(context_repr))

            aspect_aware_context, a2c_weights = self.aspect_to_context_attn(
                rnn_output, aspect_query, attention_mask, return_weights=True
            )
            context_aware_aspect = self.context_to_aspect_attn(rnn_output, context_query, aspect_mask)

            fused = self.fusion(torch.cat([aspect_aware_context, context_aware_aspect], dim=-1))
            logits = self.classifier(self.dropout(torch.cat((cls_output, fused), dim=1)))

            if return_attention:
                return (logits, a2c_weights)
            if labels is not None:
                return (F.cross_entropy(logits, labels), logits)
            return (logits,)

    return InteractiveAttention, ABSABiRNNModel, ABSAInteractiveAttentionModel


def build_model(config: ModelConfig) -> Any:
    """Instantiate an ABSA model according to config.architecture."""
    if config.architecture == "baseline":
        from transformers import AutoModelForSequenceClassification

        return AutoModelForSequenceClassification.from_pretrained(
            config.backbone,
            num_labels=config.num_labels,
            id2label=dict(ID2LABEL),
            label2id=dict(LABEL2ID),
        )

    _, birnn_cls, interactive_cls = _define_custom_models()
    if config.architecture == "birnn":
        model = birnn_cls(config)
    elif config.architecture == "interactive_attention":
        model = interactive_cls(config)
    else:
        raise ValueError(f"Unsupported architecture: {config.architecture!r}")

    model.config = model.encoder.config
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
        raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin found in {ckpt}")

    model.load_state_dict(state_dict)
    model.eval()
    return model, config
