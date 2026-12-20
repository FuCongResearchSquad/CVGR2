"""Candidate-conditioned item ranker and frozen-backbone evidence adapter."""

import contextlib

import torch
from torch import nn

def _math_attention_context(tensor):
    if tensor.is_cuda:
        return torch.backends.cuda.sdp_kernel(
            enable_flash=False,
            enable_mem_efficient=False,
            enable_math=True,
        )
    return contextlib.nullcontext()


def _build_projection(input_dim, hidden_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.GELU(),
        nn.LayerNorm(hidden_dim),
        nn.Linear(hidden_dim, output_dim),
    )


class FrozenItemSource(nn.Module):
    def __init__(self, embeddings, hidden_dim, output_dim):
        super().__init__()
        self.register_buffer("item_map", embeddings.detach().float(), persistent=False)
        self.projector = _build_projection(embeddings.size(1), hidden_dim, output_dim)

    def forward(self, item_ids):
        item_ids = item_ids.long()
        valid = item_ids.ne(0)
        raw = self.item_map[item_ids] * valid.unsqueeze(-1).float()
        item_emb = self.projector(raw)
        item_emb = item_emb * valid.unsqueeze(-1).float()
        return item_emb, valid


class ItemEncoder(nn.Module):
    def __init__(self, embeddings, hidden_dim, output_dim):
        super().__init__()
        self.sources = nn.ModuleList([FrozenItemSource(embeddings, hidden_dim, output_dim)])

    def forward(self, item_ids):
        embeddings, valid = self.sources[0](item_ids)
        return embeddings * valid.unsqueeze(-1).float(), valid


class _BaseBSTRanker(nn.Module):
    def __init__(self, item_embeddings, max_history=32, max_candidates=160,
                 d_model=128, hidden_dim=256, num_heads=4, num_layers=2,
                 d_ff=256, dropout=0.1, chunk_size=512):
        super().__init__()
        self.model_dim = d_model
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout
        self.transformer_num_heads = num_heads
        self.transformer_num_layers = num_layers
        self.transformer_ffn_dim = d_ff
        self.transformer_chunk_size = chunk_size
        self.max_history_len = max_history
        self.item_encoder = ItemEncoder(item_embeddings, hidden_dim, d_model)
        self.position_embedding = nn.Embedding(max(max_history, max_candidates) + 1, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.input_dropout = nn.Dropout(dropout)

    def _build_history_position_ids(self, history_valid):
        valid_long = history_valid.long()
        reverse_cumsum = torch.flip(
            torch.cumsum(torch.flip(valid_long, dims=[1]), dim=1),
            dims=[1],
        )
        pos_ids = reverse_cumsum * valid_long
        return pos_ids.clamp(min=0, max=self.max_history_len)

    def _apply_input_layers(self, item_emb, valid_mask, pos_ids):
        if self.position_embedding is not None:
            item_emb = item_emb + self.position_embedding(pos_ids)
        item_emb = self.input_dropout(self.input_norm(item_emb))
        return item_emb * valid_mask.unsqueeze(-1).float()

    def _encode_transformer(self, encoder, tokens, key_padding_mask):
        use_chunk = (
            self.transformer_chunk_size > 0
            and tokens.size(0) > self.transformer_chunk_size
        )
        encoded_chunks = []
        with _math_attention_context(tokens):
            if use_chunk:
                for start in range(0, tokens.size(0), self.transformer_chunk_size):
                    end = min(start + self.transformer_chunk_size, tokens.size(0))
                    encoded_chunks.append(
                        encoder(
                            tokens[start:end],
                            src_key_padding_mask=key_padding_mask[start:end],
                        )
                    )
                return torch.cat(encoded_chunks, dim=0)
            return encoder(tokens, src_key_padding_mask=key_padding_mask)


class HistoryRanker(_BaseBSTRanker):
    def __init__(self, item_embeddings, **settings):
        super().__init__(item_embeddings, **settings)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.model_dim,
            nhead=self.transformer_num_heads,
            dim_feedforward=self.transformer_ffn_dim,
            dropout=self.dropout_rate,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.transformer_num_layers,
        )
        self.scorer = nn.Sequential(
            nn.Linear(self.model_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim, max(self.hidden_dim // 2, 32)),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(max(self.hidden_dim // 2, 32), 1),
        )

    def _encode_valid_candidate_sequences(
        self,
        history_item_ids,
        candidate_item_ids,
        candidate_mask,
    ):
        candidate_mask = candidate_mask.bool()
        valid_pairs = candidate_mask.nonzero(as_tuple=False)
        if valid_pairs.numel() == 0:
            empty = torch.empty(
                0,
                self.model_dim,
                device=candidate_mask.device,
                dtype=torch.float32,
            )
            return None, None, empty

        batch_indices = valid_pairs[:, 0]
        candidate_indices = valid_pairs[:, 1]
        history_ids = history_item_ids.long()[batch_indices]
        target_ids = candidate_item_ids.long()[batch_indices, candidate_indices]

        history_emb, history_valid = self.item_encoder(history_ids)
        target_emb, target_valid = self.item_encoder(target_ids.unsqueeze(1))
        seq_tokens = torch.cat([history_emb, target_emb], dim=1)
        seq_valid = torch.cat([history_valid, target_valid], dim=1)
        history_pos = self._build_history_position_ids(history_valid)
        target_pos = torch.zeros_like(target_valid, dtype=torch.long)
        pos_ids = torch.cat([history_pos, target_pos], dim=1)
        seq_tokens = self._apply_input_layers(seq_tokens, seq_valid, pos_ids)
        encoded = self._encode_transformer(self.encoder, seq_tokens, ~seq_valid.bool())
        target_repr = encoded[:, history_emb.size(1), :]
        return batch_indices, candidate_indices, target_repr

    def forward(self, history_item_ids, candidate_item_ids, candidate_mask):
        candidate_mask = candidate_mask.bool()
        batch_size, num_candidates = candidate_mask.shape
        scores = torch.full(
            (batch_size, num_candidates),
            -1e9,
            device=candidate_mask.device,
            dtype=torch.float32,
        )
        batch_indices, candidate_indices, target_repr = (
            self._encode_valid_candidate_sequences(
                history_item_ids,
                candidate_item_ids,
                candidate_mask,
            )
        )
        if batch_indices is None:
            return scores
        valid_scores = self.scorer(target_repr).squeeze(-1)
        scores[batch_indices, candidate_indices] = valid_scores
        return scores


class EvidenceAdapter(HistoryRanker):
    def __init__(self, item_embeddings, backbone_state, **settings):
        super().__init__(item_embeddings, **settings)
        self.score_feature_encoder = nn.Sequential(
            nn.LayerNorm(16), nn.Linear(16, 64), nn.GELU(),
            nn.LayerNorm(64), nn.Dropout(self.dropout_rate),
        )
        self.score_to_hidden = nn.Linear(64, self.hidden_dim, bias=False)
        nn.init.zeros_(self.score_to_hidden.weight)
        state = {key.removeprefix("impl."): value for key, value in backbone_state.items()}
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected or any(not key.startswith(("score_feature_encoder.", "score_to_hidden."))
                             for key in missing):
            raise ValueError(f"Incompatible R1 checkpoint: {missing}, {unexpected}")
        for module in self._base_modules():
            module.requires_grad_(False)

    def _base_modules(self):
        return [self.item_encoder, self.position_embedding, self.input_norm, self.encoder, self.scorer]

    def train(self, mode=True):
        super().train(mode)
        if mode:
            # Input dropout stays active, matching the original frozen-backbone stage.
            for module in self._base_modules():
                module.eval()
        return self

    def forward(self, history_item_ids, candidate_item_ids, candidate_mask, dense_features=None):
        if dense_features is None:
            raise ValueError("The evidence adapter requires the 16 SID-evidence features")
        rows, cols, representation = self._encode_valid_candidate_sequences(
            history_item_ids, candidate_item_ids, candidate_mask
        )
        scores = torch.full(candidate_mask.shape, -1e9, device=candidate_mask.device, dtype=torch.float32)
        if rows is not None:
            evidence = self.score_feature_encoder(dense_features[rows, cols].float())
            hidden = self.scorer[0](representation) + self.score_to_hidden(evidence)
            scores[rows, cols] = self.scorer[1:](hidden).squeeze(-1)
        return scores


class Ranker(nn.Module):
    """Keep the original checkpoint namespace while exposing a single ranker."""

    def __init__(self, impl):
        super().__init__()
        self.impl = impl

    def forward(self, history_item_ids, candidate_item_ids, candidate_mask, dense_features=None):
        if dense_features is None:
            return self.impl(history_item_ids, candidate_item_ids, candidate_mask)
        return self.impl(history_item_ids, candidate_item_ids, candidate_mask, dense_features)
