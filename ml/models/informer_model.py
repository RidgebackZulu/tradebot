"""Simplified Informer architecture (AAAI'21).

Implements ProbSparse self-attention for efficient long-sequence
time-series forecasting. Simplified for single-feature (price) input.

Reference: "Informer: Beyond Efficient Transformer for Long Sequence
Time-Series Forecasting" (Zhou et al., AAAI 2021)
"""

import math
import torch
import torch.nn as nn
import numpy as np


class ProbSparseAttention(nn.Module):
    """ProbSparse self-attention: selects dominant queries via
    KL-divergence approximation for O(L log L) complexity."""

    def __init__(self, d_model, n_heads, factor=5):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.factor = factor

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, queries, keys, values):
        B, L_Q, _ = queries.shape
        _, L_K, _ = keys.shape
        H = self.n_heads

        Q = self.W_Q(queries).view(B, L_Q, H, self.d_k).transpose(1, 2)
        K = self.W_K(keys).view(B, L_K, H, self.d_k).transpose(1, 2)
        V = self.W_V(values).view(B, L_K, H, self.d_k).transpose(1, 2)

        # ProbSparse: sample top-u queries
        u = max(1, int(self.factor * math.log(L_K + 1)))
        u = min(u, L_Q)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Sparsity measurement: M(q, K)
        M = scores.max(-1).values - scores.mean(-1)
        _, top_indices = M.topk(u, dim=-1, sorted=False)

        # Gather top queries
        top_indices_expanded = top_indices.unsqueeze(-1).expand(-1, -1, -1, L_K)
        sparse_scores = scores.gather(2, top_indices_expanded)

        attn = torch.softmax(sparse_scores, dim=-1)
        sparse_out = torch.matmul(attn, V)

        # Fill output: default to mean of V for non-selected queries
        context = V.mean(dim=2, keepdim=True).expand(-1, -1, L_Q, -1).clone()
        scatter_indices = top_indices.unsqueeze(-1).expand(-1, -1, -1, self.d_k)
        context.scatter_(2, scatter_indices, sparse_out)

        context = context.transpose(1, 2).contiguous().view(B, L_Q, self.d_model)
        return self.out_proj(context)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = ProbSparseAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        attn_out = self.attention(x, x, x)
        x = self.norm1(x + attn_out)
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attention = ProbSparseAttention(d_model, n_heads)
        self.cross_attention = ProbSparseAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, enc_out):
        x = self.norm1(x + self.self_attention(x, x, x))
        x = self.norm2(x + self.cross_attention(x, enc_out, enc_out))
        x = self.norm3(x + self.ff(x))
        return x


class Informer(nn.Module):
    """Informer model for single-step time-series prediction.

    Args:
        enc_in: encoder input features (1 for price-only)
        dec_in: decoder input features
        c_out: output features
        seq_len: encoder sequence length
        label_len: decoder label length (overlap with encoder)
        pred_len: prediction length
        d_model: model dimension
        n_heads: attention heads
        e_layers: encoder layers
        d_layers: decoder layers
        d_ff: feedforward dimension
        dropout: dropout rate
    """

    def __init__(self, enc_in=1, dec_in=1, c_out=1, seq_len=96,
                 label_len=48, pred_len=1, d_model=64, n_heads=4,
                 e_layers=2, d_layers=1, d_ff=128, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len

        # Input projection
        self.enc_embedding = nn.Linear(enc_in, d_model)
        self.dec_embedding = nn.Linear(dec_in, d_model)

        # Positional encoding
        self.pos_enc = self._generate_pe(seq_len + pred_len, d_model)

        # Encoder
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(e_layers)
        ])

        # Decoder
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(d_layers)
        ])

        self.output_proj = nn.Linear(d_model, c_out)
        self.dropout = nn.Dropout(dropout)

    def _generate_pe(self, max_len, d_model):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term[:d_model // 2])
        return nn.Parameter(pe.unsqueeze(0), requires_grad=False)

    def forward(self, x_enc, x_dec):
        """
        x_enc: (batch, seq_len, enc_in)
        x_dec: (batch, label_len, dec_in)
        Returns: (batch, 1) prediction
        """
        B = x_enc.size(0)
        enc_len = x_enc.size(1)
        dec_len = x_dec.size(1)

        # Encoder
        enc_out = self.enc_embedding(x_enc) + self.pos_enc[:, :enc_len, :].to(x_enc.device)
        enc_out = self.dropout(enc_out)
        for layer in self.encoder_layers:
            enc_out = layer(enc_out)

        # Decoder
        dec_out = self.dec_embedding(x_dec) + self.pos_enc[:, :dec_len, :].to(x_dec.device)
        dec_out = self.dropout(dec_out)
        for layer in self.decoder_layers:
            dec_out = layer(dec_out, enc_out)

        # Take last timestep for prediction
        out = self.output_proj(dec_out[:, -1, :])
        return out
