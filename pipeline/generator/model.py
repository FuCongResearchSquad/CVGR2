"""ITV generator with per-view decoders and slot-specific dense refinement."""

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ._t5 import (
    T5Config, T5LayerFF, T5LayerNorm, T5LayerSelfAttention,
    T5PreTrainedModel, T5Stack,
)
from .beam_search import cached_t5_beam_search


@dataclass
class GeneratorConfig:
    vocab_sizes: tuple
    sid_length: int = 3
    max_history: int = 32
    d_model: int = 128
    d_ff: int = 512
    num_heads: int = 4
    d_kv: int = 32
    encoder_layers: int = 4
    decoder_layers: int = 4
    dropout: float = 0.1
    initializer_factor: float = 0.02


def _clamp_fp16(x):
    if x.dtype == torch.float16:
        limit = torch.finfo(x.dtype).max - (1000 if torch.isinf(x).any() else 0)
        x = x.clamp(-limit, limit)
    return x


class ITVBlock(nn.Module):
    def __init__(self, config, axis, relative_bias, index):
        super().__init__()
        self.axis = axis
        self.self_attn = T5LayerSelfAttention(
            config, has_relative_attention_bias=relative_bias, layer_idx=index
        )
        self.ff = T5LayerFF(config)

    def forward(self, hidden, valid, bias):
        mask = (1.0 - valid[:, None, None, :].to(hidden.dtype))
        mask = mask * torch.finfo(hidden.dtype).min
        result = self.self_attn(
            hidden, attention_mask=mask, position_bias=bias,
            use_cache=False, output_attentions=False,
            cache_position=torch.arange(hidden.size(1), device=hidden.device),
        )
        return _clamp_fp16(self.ff(_clamp_fp16(result[0]))), result[1]


class CVGR2Generator(T5PreTrainedModel):
    """Three independent SID vocabularies, temporal/view attention, and decoders.

    With ``dense_embeddings=None`` this is G1. Supplying frozen item embeddings
    adds the slot-wise residual pathway for G2.
    """

    def __init__(self, settings: GeneratorConfig, dense_embeddings=None):
        if len(settings.vocab_sizes) != 3 or min(settings.vocab_sizes) < 3:
            raise ValueError("Exactly three SID vocabularies (including PAD/EOS) are required")
        if settings.encoder_layers < 2 or settings.encoder_layers % 2:
            raise ValueError("ITV requires a positive even number of encoder blocks")
        config = T5Config(
            num_layers=settings.encoder_layers,
            num_decoder_layers=settings.decoder_layers,
            d_model=settings.d_model, d_ff=settings.d_ff,
            num_heads=settings.num_heads, d_kv=settings.d_kv,
            dropout_rate=settings.dropout, vocab_size=max(settings.vocab_sizes),
            pad_token_id=0, decoder_start_token_id=0,
            eos_token_id=max(settings.vocab_sizes) - 1,
            feed_forward_proj="relu", n_positions=settings.max_history * settings.sid_length,
            layer_norm_epsilon=1e-8, initializer_factor=settings.initializer_factor,
            causal_mask=True,
        )
        super().__init__(config)
        self.settings = settings
        self.encoder_sid_embeds = nn.ModuleList([
            nn.Embedding(v, settings.d_model, padding_idx=0) for v in settings.vocab_sizes
        ])
        self.slot_embedding = nn.Embedding(settings.sid_length, settings.d_model)
        self.register_buffer("dense_embeddings", None, persistent=False)
        self.item_residual_ln = None
        if dense_embeddings is not None:
            self.dense_embeddings = dense_embeddings.detach().float()
            self.item_residual_ln = T5LayerNorm(settings.d_model, eps=1e-8)
        self.input_dropout = nn.Dropout(settings.dropout)
        self.axial_layers = nn.ModuleList([
            ITVBlock(config, "temporal" if i % 2 == 0 else "view", i < 2, i)
            for i in range(settings.encoder_layers)
        ])
        self.axial_final_layer_norm = T5LayerNorm(settings.d_model, eps=1e-8)
        self.axial_final_dropout = nn.Dropout(settings.dropout)
        decoder_config = copy.deepcopy(config)
        decoder_config.is_decoder = True
        decoder_config.tie_encoder_decoder = False
        decoder_config.num_layers = settings.decoder_layers
        self.decoder_embeds = nn.ModuleList([
            nn.Embedding(v, settings.d_model) for v in settings.vocab_sizes
        ])
        self.decoders = nn.ModuleList([T5Stack(decoder_config, e) for e in self.decoder_embeds])
        self.lm_heads = nn.ModuleList([
            nn.Linear(settings.d_model, v, bias=False) for v in settings.vocab_sizes
        ])
        self.post_init()
        self.item_residual_slot_projs = None
        if dense_embeddings is not None:
            self.item_residual_slot_projs = nn.ModuleList([
                nn.Linear(dense_embeddings.size(1), settings.d_model)
                for _ in range(settings.sid_length)
            ])

    def initialize_from_g1(self, state_dict):
        """Allow only the new dense-pathway parameters to be absent."""
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        prefixes = ("item_residual_ln.", "item_residual_slot_projs.")
        if unexpected or any(not k.startswith(prefixes) for k in missing):
            raise ValueError(f"Incompatible G1 checkpoint: missing={missing}, unexpected={unexpected}")

    def encode(self, sid_inputs, history_item_ids):
        if len(sid_inputs) != 3 or any(x.shape != sid_inputs[0].shape for x in sid_inputs):
            raise ValueError("Expected three aligned [batch, history, slot] SID tensors")
        x = torch.stack([e(s) for e, s in zip(self.encoder_sid_embeds, sid_inputs)], dim=3)
        valid = torch.stack([s.ne(0) for s in sid_inputs], dim=3)
        if self.dense_embeddings is not None:
            raw = self.dense_embeddings[history_item_ids]
            residual = torch.stack([
                self.item_residual_ln(proj(raw)) for proj in self.item_residual_slot_projs
            ], dim=2)
            x = x + residual.unsqueeze(3)
        x = x + self.slot_embedding.weight[None, None, :, None, :]
        b, length, slots, views, d = x.shape
        x = self.input_dropout(x.reshape(b, length * slots, views, d))
        valid = valid.reshape(b, length * slots, views)
        x = x * valid.unsqueeze(-1)
        biases = {"temporal": None, "view": None}
        for block in self.axial_layers:
            temporal = block.axis == "temporal"
            if temporal:
                flat = x.permute(0, 2, 1, 3).reshape(b * views, length * slots, d)
                mask = valid.permute(0, 2, 1).reshape(b * views, length * slots)
            else:
                flat = x.reshape(b * length * slots, views, d)
                mask = valid.reshape(b * length * slots, views)
            active = mask.any(-1)
            output = torch.zeros_like(flat)
            if active.any():
                output[active], biases[block.axis] = block(
                    flat[active], mask[active], biases[block.axis]
                )
            if temporal:
                x = output.reshape(b, views, length * slots, d).permute(0, 2, 1, 3)
            else:
                x = output.reshape(b, length * slots, views, d)
            x = x * valid.unsqueeze(-1)
        x = self.axial_final_dropout(self.axial_final_layer_norm(x))
        return x * valid.unsqueeze(-1), valid.long()

    def forward(self, sid_inputs, history_item_ids, labels):
        if len(labels) != 3:
            raise ValueError("Expected one target SID tensor per view")
        memory, mask = self.encode(sid_inputs, history_item_ids)
        losses, logits = [], []
        for v, (decoder, head, target) in enumerate(zip(self.decoders, self.lm_heads, labels)):
            output = decoder(
                input_ids=self._shift_right(target), encoder_hidden_states=memory[:, :, v],
                encoder_attention_mask=mask[:, :, v], use_cache=False, return_dict=True,
            )
            prediction = head(output.last_hidden_state * self.settings.d_model ** -0.5)
            logits.append(prediction)
            losses.append(F.cross_entropy(prediction.flatten(0, 1), target.flatten(), ignore_index=-100))
        return {"loss": sum(losses), "losses": losses, "logits": logits}

    @torch.no_grad()
    def retrieve(self, sid_inputs, history_item_ids, beam_size=50):
        """Fixed-length unconstrained SID beam search; call in eval mode."""
        if self.training:
            raise RuntimeError("Call model.eval() before generating candidates")
        memory, mask = self.encode(sid_inputs, history_item_ids)
        return [cached_t5_beam_search(
            decoder=decoder, lm_head=head, encoder_hidden_states=memory[:, :, v],
            encoder_attention_mask=mask[:, :, v], max_length=self.settings.sid_length,
            num_beams=beam_size, num_return_sequences=beam_size,
            vocab_size=self.settings.vocab_sizes[v],
            output_scale=self.settings.d_model ** -0.5, return_scores=True,
        ) for v, (decoder, head) in enumerate(zip(self.decoders, self.lm_heads))]
