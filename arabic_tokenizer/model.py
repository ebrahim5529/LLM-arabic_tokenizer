import math

import torch
from torch import nn

from .bpe import ArabicBPETokenizer


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding from "Attention Is All You Need"."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class ArabicTransformerEncoder(nn.Module):
    """Token IDs -> embeddings + positional encoding -> Transformer encoder -> contextual vectors."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        max_len: int = 512,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)
        padding_mask = None if attention_mask is None else attention_mask == 0
        return self.encoder(x, src_key_padding_mask=padding_mask)

    @torch.no_grad()
    def trace(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> dict:
        """Same computation as `forward`, but returns the tensor produced at every stage."""
        padding_mask = None if attention_mask is None else attention_mask == 0
        embeddings = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        x = self.positional_encoding(embeddings)
        stages = {
            "embeddings": embeddings,
            "positional": self.positional_encoding.pe[:, : input_ids.size(1)].expand_as(embeddings),
            "with_position": x,
            "attention": [],
        }
        for layer in self.encoder.layers:
            _, weights = layer.self_attn(x, x, x, key_padding_mask=padding_mask, need_weights=True)
            stages["attention"].append(weights)
            x = layer(x, src_key_padding_mask=padding_mask)
        stages["output"] = x
        return stages


def batch_encode(
    tokenizer: ArabicBPETokenizer, texts: list[str], max_len: int = 512
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode texts into padded `input_ids` and `attention_mask` tensors of shape (batch, seq_len)."""
    encoded = [tokenizer.encode(t)[:max_len] for t in texts]
    seq_len = max(len(ids) for ids in encoded)
    input_ids = torch.full((len(texts), seq_len), tokenizer.pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(texts), seq_len), dtype=torch.long)
    for i, ids in enumerate(encoded):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        attention_mask[i, : len(ids)] = 1
    return input_ids, attention_mask
