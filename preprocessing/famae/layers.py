"""Transformer blocks adapted from ReSID (MIT)."""

import math
from typing import Optional
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LayerNorm(nn.Module):
    r"""Construct a layernorm module in the TF style (epsilon inside the square root)."""

    def __init__(self, hidden_size: int, eps: float = 1e-12) -> None:
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: Tensor) -> Tensor:
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class PositionwiseFeedForward(nn.Module):
    r"Implementation of Feedforward model."

    def __init__(
        self,
        hidden_size: int,
        dim_feedforward: int,
        dropout: float,
        ffn_activation: str,
    ) -> None:
        super(PositionwiseFeedForward, self).__init__()
        self.linear1 = nn.Linear(hidden_size, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, hidden_size)

        act = ffn_activation.lower()
        if hasattr(F, act):
            self.activation = getattr(F, act)
        else:
            raise ValueError(f"Unknown activation function: {ffn_activation}")

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_normal_(self.linear1.weight)
        nn.init.zeros_(self.linear1.bias)
        nn.init.xavier_normal_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = self.linear1(hidden)
        hidden = self.activation(hidden)
        return self.linear2(self.dropout(hidden))


class MultiheadAttention(nn.Module):
    r"""
    Implementation of Multi-Head Attention,
    closely aligned with torch.nn.MultiheadAttention (batch_first=True version).
    """

    def __init__(self, hidden_size: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        assert (
            hidden_size % num_heads == 0
        ), "hidden_size must be divisible by num_heads"

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        # --- Linear projections for Q, K, V ---
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        is_causal: bool = False,
        need_weights: bool = False,
    ) -> Tensor:
        B, L, _ = query.size()
        S = key.size(1)
        H, D = self.num_heads, self.head_dim  # hidden_size = H * D

        # --- Linear projections ---
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        # --- Split heads ---
        # [B, L or S, H*D] -> [B, H, L or S, D]
        q = q.view(B, L, H, D).transpose(1, 2)
        k = k.view(B, S, H, D).transpose(1, 2)
        v = v.view(B, S, H, D).transpose(1, 2)

        # --- Attention scores ---
        attn_score = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)  # [B, H, L, S]

        # --- Apply key_padding_mask ---
        if key_padding_mask is not None:
            # True indicates padding positions
            key_padding_mask = key_padding_mask[:, None, None, :].to(torch.bool)
            attn_score = attn_score.masked_fill(key_padding_mask, -1e9)

        # --- Apply attn_mask ---
        if attn_mask is not None:
            # True indicates mask positions
            if attn_mask.dim() == 2:
                # [L, L] -> [1, 1, L, L]
                attn_mask = attn_mask[None, None, :, :]
            elif attn_mask.dim() == 3:
                # [B, L, L] -> [B, 1, L, L]
                attn_mask = attn_mask[:, None, :, :]
            else:
                raise ValueError(f"Unexpected attn_mask dim: {attn_mask.dim()}")

            attn_score = attn_score.masked_fill(attn_mask, -1e9)

        # --- Apply causal_mask (ONLY applied in self-attention) ---
        if is_causal:
            # True indicates mask positions
            assert L == S, "Causal mask only works for self-attention"

            causal_mask = torch.triu(
                torch.ones(L, L, dtype=torch.bool, device=attn_score.device), diagonal=1
            )
            causal_mask = causal_mask[None, None, :, :]

            attn_score = attn_score.masked_fill(causal_mask, float("-inf"))

        # --- Softmax + dropout ---
        attn_prob = F.softmax(attn_score, dim=-1)
        self.catch_attn_score = attn_prob
        attn_prob = self.dropout(attn_prob)

        # --- Attention output ---
        context = torch.matmul(attn_prob, v)  # [B, H, L, D]

        # --- Merge heads ---
        context = context.transpose(1, 2).contiguous().view(B, L, H * D)

        # --- Final linear ---
        output = self.out_proj(context)

        if need_weights:
            # return the average attention weights over heads
            attn_weights = attn_prob.mean(dim=1)  # [B, L, S]
            return output, attn_weights
        else:
            return output


class TransformerEncoderBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        attn_heads: int,
        dim_feedforward: int,
        dropout: float,
        ffn_activation: str,
        norm_first: bool = False,
    ) -> None:
        super(TransformerEncoderBlock, self).__init__()

        self.attention = MultiheadAttention(
            hidden_size=hidden_size,
            num_heads=attn_heads,
            dropout=dropout,
        )

        self.feed_forward = PositionwiseFeedForward(
            hidden_size=hidden_size,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            ffn_activation=ffn_activation,
        )

        self.norm_first = norm_first
        self.norm1 = LayerNorm(hidden_size)
        self.norm2 = LayerNorm(hidden_size)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        is_causal: bool = False,
    ) -> Tensor:
        x = src
        if self.norm_first:
            x = x + self._sa_block(
                self.norm1(x), src_mask, src_key_padding_mask, is_causal=is_causal
            )
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(
                x
                + self._sa_block(x, src_mask, src_key_padding_mask, is_causal=is_causal)
            )
            x = self.norm2(x + self._ff_block(x))

        return x

    def _sa_block(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor],
        key_padding_mask: Optional[Tensor],
        is_causal: bool = False,
    ) -> Tensor:
        x = self.attention(
            x,
            x,
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            is_causal=is_causal,
        )
        return self.dropout1(x)

    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.feed_forward(x)
        return self.dropout2(x)
