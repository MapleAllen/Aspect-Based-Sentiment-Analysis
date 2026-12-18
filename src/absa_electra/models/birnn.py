"""ELECTRA + Bi-directional LSTM/GRU classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from absa_electra.types import ModelConfig


def build_bidirectional_rnn(
    input_size: int,
    *,
    rnn_type: str,
    hidden_size: int,
    num_layers: int,
    dropout: float,
) -> nn.RNNBase:
    """Instantiate a bidirectional LSTM or GRU encoder."""
    rnn_cls: type[nn.RNNBase]
    if rnn_type == "lstm":
        rnn_cls = nn.LSTM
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


class ElectraBiRNNModel(nn.Module):
    """ABSA classifier combining ELECTRA [CLS] output with mean-pooled BiRNN features."""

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
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(encoder_dim + rnn_output_dim, config.num_labels)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        outputs = self.electra(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        sequence_output = outputs.last_hidden_state
        cls_output = sequence_output[:, 0, :]

        rnn_output, _ = self.rnn(sequence_output)
        rnn_pooled = torch.mean(rnn_output, dim=1)

        combined = torch.cat((cls_output, rnn_pooled), dim=1)
        logits = self.classifier(self.dropout(combined))

        if labels is not None:
            loss = F.cross_entropy(logits, labels)
            return (loss, logits)
        return (logits,)
