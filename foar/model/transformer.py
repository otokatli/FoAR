"""DETR-style transformer (post-norm) using fused scaled-dot-product attention.

Batch-first rewrite of the original ``policy/transformer.py``: positional encodings are
added to queries/keys inside every attention layer, the decoder applies a final LayerNorm,
and only the last decoder layer is returned. Attention goes through
``F.scaled_dot_product_attention`` so PyTorch can pick Flash / cuDNN / memory-efficient
kernels on Blackwell.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float):
        super().__init__()
        self.nhead, self.dropout = nhead, dropout
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, key_padding_mask: torch.Tensor | None) -> torch.Tensor:
        b, lq, d = q.shape
        h = self.nhead

        def split(x):
            return x.view(b, -1, h, d // h).transpose(1, 2)

        mask = None
        if key_padding_mask is not None:  # True = padded -> bool mask with True = attend
            mask = (~key_padding_mask)[:, None, None, :]
        y = F.scaled_dot_product_attention(
            split(self.q(q)), split(self.k(k)), split(self.v(v)), attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out(y.transpose(1, 2).reshape(b, lq, d))


class FeedForward(nn.Sequential):
    def __init__(self, d_model: int, dim_ff: int, dropout: float):
        super().__init__(nn.Linear(d_model, dim_ff), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(dim_ff, d_model))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_ff, dropout):
        super().__init__()
        self.attn = Attention(d_model, nhead, dropout)
        self.ff = FeedForward(d_model, dim_ff, dropout)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop1, self.drop2 = nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, src, mask, pos):
        qk = src + pos
        src = self.norm1(src + self.drop1(self.attn(qk, qk, src, mask)))
        return self.norm2(src + self.drop2(self.ff(src)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_ff, dropout):
        super().__init__()
        self.self_attn = Attention(d_model, nhead, dropout)
        self.cross_attn = Attention(d_model, nhead, dropout)
        self.ff = FeedForward(d_model, dim_ff, dropout)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop1, self.drop2, self.drop3 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, tgt, memory, mask, pos, query_pos):
        q = tgt + query_pos
        tgt = self.norm1(tgt + self.drop1(self.self_attn(q, q, tgt, None)))
        tgt = self.norm2(tgt + self.drop2(self.cross_attn(tgt + query_pos, memory + pos, memory, mask)))
        return self.norm3(tgt + self.drop3(self.ff(tgt)))


class Transformer(nn.Module):
    def __init__(self, d_model=512, nhead=8, num_encoder_layers=4, num_decoder_layers=1, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.encoder = nn.ModuleList(EncoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_encoder_layers))
        self.decoder = nn.ModuleList(DecoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_decoder_layers))
        self.decoder_norm = nn.LayerNorm(d_model)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, padding_mask, query_embed, pos):
        """src/pos: (B, S, D); padding_mask: (B, S) True = pad; query_embed: (Q, D). Returns (B, Q, D)."""
        memory = src
        for layer in self.encoder:
            memory = layer(memory, padding_mask, pos)
        query_pos = query_embed.unsqueeze(0).expand(src.shape[0], -1, -1)
        tgt = torch.zeros_like(query_pos)
        for layer in self.decoder:
            tgt = layer(tgt, memory, padding_mask, pos, query_pos)
        return self.decoder_norm(tgt)
