"""FAMAE field masking and embedding extraction, adapted from ReSID (MIT)."""

import math
import random
import torch
from torch import nn
from torch.nn import functional as F

from .layers import TransformerEncoderBlock


class FAMAE(nn.Module):
    def __init__(self, fields, max_history=32, d_model=128, num_layers=2,
                 num_heads=4, d_ff=512, dropout=.1):
        super().__init__()
        self.register_buffer('fields', fields.long())
        self.sizes = (fields.max(0).values + 1).tolist()
        self.tables = nn.ModuleList([nn.Embedding(n + 1, d_model, padding_idx=0) for n in self.sizes])
        self.position = nn.Embedding(max_history + 1, d_model)
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads, d_ff, dropout, 'relu', norm_first=True)
            for _ in range(num_layers)
        ])
        self.scale = math.sqrt(d_model)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=.01)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, history, target, masked):
        ids = torch.cat([history, target[:, None]], 1)
        values = self.fields[ids].clone()
        for index in masked:
            values[:, -1, index] = self.sizes[index]
        hidden = sum(table(values[:, :, i]) for i, table in enumerate(self.tables))
        hidden = hidden + self.position(torch.arange(ids.size(1), device=ids.device))
        padding = ids.eq(0)
        # The target position always exists, including all-field masking.
        padding[:, -1] = False
        for layer in self.layers:
            hidden = layer(hidden, src_key_padding_mask=padding)
        return hidden[:, -1]

    def scores(self, query, candidates):
        return self.scale * (F.normalize(query, dim=-1) @ F.normalize(candidates, dim=-1).T)

    def loss(self, history, target):
        masked = random.sample(range(len(self.tables)), random.randint(1, len(self.tables)))
        query = self(history, target, masked)
        return sum(F.cross_entropy(self.scores(query, self.tables[i].weight[1:-1]),
                                   self.fields[target, i] - 1) for i in masked)

    def item_embeddings(self):
        values = [table(self.fields[:, i]) for i, table in enumerate(self.tables)]
        embeddings = torch.cat(values, -1)
        embeddings = embeddings.clone()
        embeddings[0] = 0
        return embeddings
