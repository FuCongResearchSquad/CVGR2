"""Offline-ranking metrics, including targets absent from the candidate union."""

import torch

from .features import build_features


def metric_sums(scores, batch, ks=(5, 10, 20)):
    scores = scores.masked_fill(~batch['candidate_mask'].bool(), -1e9)
    indices = torch.topk(scores, min(max(ks), scores.size(1)), dim=1).indices
    ranked = batch['candidate_item_ids'].long().gather(1, indices)
    hits = ranked.eq(batch['target_item_id'][:, None]) & ranked.ne(0)
    discount = 1 / torch.log2(torch.arange(ranked.size(1), device=ranked.device) + 2.0)
    values = {}
    for k in ks:
        values[f'R@{k}'] = hits[:, :k].any(-1).sum().item()
        values[f'N@{k}'] = (hits[:, :k].float() * discount[:k]).sum(1).sum().item()
    return values


@torch.no_grad()
def evaluate(model, loader, device, use_evidence=False):
    was_training = None if model is None else model.training
    if model is not None:
        model.eval()
    total = {f'{metric}@{k}': 0.0 for metric in ('R', 'N') for k in (5, 10, 20)}
    try:
        for batch in loader:
            b = {key: value.to(device) for key, value in batch.items()}
            if model is None:
                scores = b['view_prob'].float().sum(-1)
            else:
                scores = model(b['history_item_ids'].long(), b['candidate_item_ids'].long(),
                               b['candidate_mask'].bool(), build_features(b) if use_evidence else None)
            for key, value in metric_sums(scores, b).items():
                total[key] += value
    finally:
        if model is not None:
            model.train(was_training)
    count = loader.dataset.total_samples
    if not count:
        raise ValueError('Cannot evaluate an empty split')
    coverage = loader.dataset.recallable_coverage
    return {key: (value / max(len(loader.dataset), 1)) * coverage * 100
            for key, value in total.items()}
