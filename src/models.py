"""The LSTM ladder: one class, three variants.

    variant       reads             sentence vector from
    lstm          left -> right     final hidden state
    bilstm        both directions   final forward state + final backward state
    bilstm_attn   both directions   attention-weighted average of every word's state

Shared layers:
    Embedding   word id -> 300 numbers, learned from scratch (pad id 0 stays zero)
    Dropout     randomly zeroes values during training to reduce overfitting
    LSTM        a recurrent layer that carries a memory along the sentence
    Linear      sentence vector -> 3 class scores (logits)

Packing: pack_padded_sequence tells the LSTM each tweet's real length, so it
never reads the padding. Without it, the "final" state of a short tweet would
be the state after reading many <pad> tokens.

Attention (additive): every word state h_t gets a score  v · tanh(W h_t).
Padding positions are masked to -inf, a softmax turns scores into weights that
sum to 1, and the sentence vector is the weighted sum. The weights show which
words the model relied on.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

VARIANTS = {
    "lstm": {"bidirectional": False, "attention": False},
    "bilstm": {"bidirectional": True, "attention": False},
    "bilstm_attn": {"bidirectional": True, "attention": True},
}


class AdditiveAttention(nn.Module):
    def __init__(self, dim: int, attn_dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, states: torch.Tensor, mask: torch.Tensor):
        """states [B, T, D], mask [B, T] (True = real token) -> context [B, D], weights [B, T]."""
        scores = self.score(torch.tanh(self.proj(states))).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), states).squeeze(1)
        return context, weights


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int = 3, variant: str = "bilstm_attn",
                 embed_dim: int = 300, hidden_dim: int = 128, num_layers: int = 1,
                 dropout: float = 0.4, pad_id: int = 0):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {list(VARIANTS)}")
        self.variant = variant
        self.bidirectional = VARIANTS[variant]["bidirectional"]
        self.use_attention = VARIANTS[variant]["attention"]

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers, batch_first=True,
            bidirectional=self.bidirectional, dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden_dim * (2 if self.bidirectional else 1)
        self.attention = AdditiveAttention(out_dim) if self.use_attention else None
        self.classifier = nn.Linear(out_dim, num_classes)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor, return_attention: bool = False):
        emb = self.dropout(self.embedding(ids))                               # [B, T, E]
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, (h_n, _) = self.lstm(packed)

        weights = None
        if self.use_attention:
            states, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=ids.size(1))
            mask = torch.arange(ids.size(1), device=ids.device)[None, :] < lengths.to(ids.device)[:, None]
            sentence, weights = self.attention(states, mask)
        elif self.bidirectional:
            sentence = torch.cat([h_n[-2], h_n[-1]], dim=-1)                 # last layer, both directions
        else:
            sentence = h_n[-1]

        logits = self.classifier(self.dropout(sentence))
        return (logits, weights) if return_attention else logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
