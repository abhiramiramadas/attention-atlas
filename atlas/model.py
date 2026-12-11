"""
The Transformer from "Attention Is All You Need" (Vaswani et al., 2017), written from scratch.

Only primitive layers are used (nn.Linear, nn.Embedding, nn.LayerNorm, nn.Dropout).
Every attention operation is implemented by hand so it can be read, tested and inspected.

Paper section map
-----------------
3.2.1  scaled_dot_product_attention
3.2.2  MultiHeadAttention
3.3    FeedForward
3.4    shared embeddings, scaled by sqrt(d_model)
3.5    PositionalEncoding (sinusoidal)
3.1    EncoderLayer / DecoderLayer: LayerNorm(x + Dropout(Sublayer(x)))
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- 3.2.1
def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """softmax(Q K^T / sqrt(d_k)) V

    q: (B, h, Lq, d_k)   k: (B, h, Lk, d_k)   v: (B, h, Lk, d_v)
    mask: bool, broadcastable to (B, h, Lq, Lk). True = may attend.
    Returns (output, attention_weights).
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights


# --------------------------------------------------------------------------- 3.2.2
class MultiHeadAttention(nn.Module):
    """h parallel attention heads over learned projections, concatenated and projected by W^O."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.d_k = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.last_attn: torch.Tensor | None = None  # (B, h, Lq, Lk), for inspection
        self.head_mask: torch.Tensor | None = None  # (h,) of 0/1: switch heads off for ablation experiments

    def _split(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q, k, v = self._split(self.w_q(query)), self._split(self.w_k(key)), self._split(self.w_v(value))
        out, attn = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        self.last_attn = attn.detach()
        if self.head_mask is not None:
            out = out * self.head_mask.view(1, -1, 1, 1)
        B, _, L, _ = out.shape
        return self.w_o(out.transpose(1, 2).contiguous().view(B, L, self.h * self.d_k))


# --------------------------------------------------------------------------- 3.3
class FeedForward(nn.Module):
    """FFN(x) = max(0, x W1 + b1) W2 + b2, applied to every position independently."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------------------------------- 3.5
def sinusoidal_table(max_len: int, d_model: int) -> torch.Tensor:
    """PE(pos, 2i) = sin(pos / 10000^(2i/d)),  PE(pos, 2i+1) = cos(pos / 10000^(2i/d))"""
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(max_len).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.register_buffer("pe", sinusoidal_table(max_len, d_model).unsqueeze(0))  # fixed, not trained
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


# --------------------------------------------------------------------------- 3.1
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        x = self.norm1(x + self.drop(self.self_attn(x, x, x, src_mask)))
        return self.norm2(x + self.drop(self.ff(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)   # masked: no peeking ahead
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)  # reads the encoder output
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(d_model) for _ in range(3))
        self.drop = nn.Dropout(dropout)

    def forward(self, y, memory, src_mask, tgt_mask):
        y = self.norm1(y + self.drop(self.self_attn(y, y, y, tgt_mask)))
        y = self.norm2(y + self.drop(self.cross_attn(y, memory, memory, src_mask)))
        return self.norm3(y + self.drop(self.ff(y)))


@dataclass
class Config:
    vocab: int
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.1
    pad_id: int = 0
    max_len: int = 128


class Transformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.d_model)
        self.pos = PositionalEncoding(cfg.d_model, cfg.max_len, cfg.dropout)
        self.encoder = nn.ModuleList(EncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers))
        self.decoder = nn.ModuleList(DecoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers))
        self.out = nn.Linear(cfg.d_model, cfg.vocab, bias=False)
        self.out.weight = self.embed.weight  # 3.4: weight tying
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    # -- masks ---------------------------------------------------------------
    def src_mask(self, src):
        return (src != self.cfg.pad_id)[:, None, None, :]                       # (B,1,1,Ls)

    def tgt_mask(self, tgt):
        L = tgt.size(1)
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=tgt.device))
        return (tgt != self.cfg.pad_id)[:, None, None, :] & causal              # (B,1,Lt,Lt)

    # -- passes --------------------------------------------------------------
    def _emb(self, tokens):
        return self.pos(self.embed(tokens) * math.sqrt(self.cfg.d_model))

    def encode(self, src):
        mask, x = self.src_mask(src), self._emb(src)
        for layer in self.encoder:
            x = layer(x, mask)
        return x, mask

    def decode(self, tgt, memory, src_mask):
        y, mask = self._emb(tgt), self.tgt_mask(tgt)
        for layer in self.decoder:
            y = layer(y, memory, src_mask, mask)
        return self.out(y)

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    @torch.no_grad()
    def greedy_decode(self, src, bos_id: int, max_len: int):
        memory, src_mask = self.encode(src)
        ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
        for _ in range(max_len):
            nxt = self.decode(ys, memory, src_mask)[:, -1].argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], dim=1)
        return ys[:, 1:]

    @torch.no_grad()
    def attention_maps(self):
        """All attention weights from the last forward pass, as lists indexed [layer][batch, head, q, k]."""
        return {
            "encoder_self": [l.self_attn.last_attn for l in self.encoder],
            "decoder_self": [l.self_attn.last_attn for l in self.decoder],
            "cross": [l.cross_attn.last_attn for l in self.decoder],
        }

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self):
        return asdict(self.cfg)


def noam_lr(step: int, d_model: int, warmup: int) -> float:
    """5.3: lr = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)"""
    step = max(step, 1)
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)
