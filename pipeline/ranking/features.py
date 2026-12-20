"""Sixteen SID-matching features computed from the FP16 candidate cache."""

import torch


def build_features(batch):
    probs, ranks = batch['view_prob'].float(), batch['view_rank'].float()
    present, entropy = batch['view_in'].float(), batch['view_entropy'].float()
    rr = torch.where(present > 0, 1.0 / ranks.clamp_min(1.0), torch.zeros_like(ranks))
    return torch.cat([
        probs, rr, present, probs.sum(-1, keepdim=True), probs.max(-1, keepdim=True).values,
        probs.std(-1, unbiased=False, keepdim=True), present.sum(-1, keepdim=True),
        entropy.unsqueeze(1).expand(-1, probs.size(1), -1),
    ], dim=-1)
