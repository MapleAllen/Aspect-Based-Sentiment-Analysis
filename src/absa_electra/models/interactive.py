"""ELECTRA + BiRNN + Bidirectional Interactive Attention model for ABSA."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from absa_electra.models.birnn import build_bidirectional_rnn
from absa_electra.types import ModelConfig


class InteractiveAttention(nn.Module):
    """Additive/bilinear interactive attention attending over sequence states with a query vector."""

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
        weights = self.dropout(raw_weights)
        pooled = torch.sum(weights.unsqueeze(-1) * context_hidden_states, dim=1)
        if return_weights:
            return pooled, raw_weights
        return pooled


class ElectraInteractiveAttentionModel(nn.Module):
    """ABSA classifier with ELECTRA, BiRNN, and aspect-context interactive attention."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.model_config = config
        self.electra = AutoModel.from_pretrained(config.backbone)
        encoder_dim = self.electra.config.hidden_size
        rnn_output_dim = config.hidden_size * 2

        self.rnn = build_bidirectional_rnn(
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
        outputs = self.electra(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        sequence_output = outputs.last_hidden_state
        cls_output = sequence_output[:, 0, :]

        rnn_output, _ = self.rnn(sequence_output)

        if token_type_ids is None:
            raise ValueError("token_type_ids is required to separate context (0) and aspect (1).")

        aspect_mask = token_type_ids == 1
        context_mask = (token_type_ids == 0) & (attention_mask == 1)

        aspect_repr = (rnn_output * aspect_mask.float().unsqueeze(-1)).sum(dim=1) / aspect_mask.sum(
            dim=1, keepdim=True
        ).clamp(min=1)
        context_repr = (rnn_output * context_mask.float().unsqueeze(-1)).sum(
            dim=1
        ) / context_mask.sum(dim=1, keepdim=True).clamp(min=1)

        aspect_query = torch.tanh(self.W_aspect(aspect_repr))
        context_query = torch.tanh(self.W_context(context_repr))

        aspect_aware_context, a2c_weights = self.aspect_to_context_attn(
            rnn_output, aspect_query, attention_mask, return_weights=True
        )
        context_aware_aspect = self.context_to_aspect_attn(
            rnn_output, context_query, aspect_mask
        )

        fused = self.fusion(torch.cat([aspect_aware_context, context_aware_aspect], dim=-1))
        combined = torch.cat((cls_output, fused), dim=1)
        logits = self.classifier(self.dropout(combined))

        if return_attention:
            return (logits, a2c_weights)
        if labels is not None:
            loss = F.cross_entropy(logits, labels)
            return (loss, logits)
        return (logits,)
