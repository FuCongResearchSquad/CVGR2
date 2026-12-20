"""Full-split item retrieval metrics using the generator's SumProb ranking."""

import torch

from .candidates import CandidateRecords


def metric_sums(ranked, target, ks=(5, 10, 20)):
    hits = ranked.eq(target[:, None]) & ranked.ne(0)
    discount = 1 / torch.log2(torch.arange(ranked.size(1), device=ranked.device) + 2.0)
    values = {}
    for k in ks:
        values[f'R@{k}'] = hits[:, :k].any(-1).sum().item()
        values[f'N@{k}'] = (hits[:, :k].float() * discount[:k]).sum(1).double().sum().item()
    return values


@torch.no_grad()
def evaluate(model, loader, sid_maps, beam_size, device):
    was_training = model.training
    model.eval()
    decoder = CandidateRecords([m.cpu() for m in sid_maps], beam_size)
    total, count = {}, 0
    try:
        for history, target, _, _ in loader:
            history = history.to(device)
            views = decoder.decode(model.retrieve([m[history] for m in sid_maps], history, beam_size))
            ranked = torch.zeros(target.size(0), 20, dtype=torch.long, device=device)
            for row in range(target.size(0)):
                scores = {}
                for maps, _, _ in views:
                    for item, info in maps[row].items():
                        scores[item] = scores.get(item, 0.0) + info['prob']
                ordered = sorted(scores, key=lambda item: (-scores[item], item))[:20]
                ranked[row, :len(ordered)] = torch.tensor(ordered, dtype=torch.long, device=device)
            for key, value in metric_sums(ranked, target.to(device)).items():
                total[key] = total.get(key, 0.0) + value
            count += target.numel()
    finally:
        model.train(was_training)
    if not count:
        raise ValueError('Cannot evaluate an empty split')
    return {key: (value / count) * 100 for key, value in total.items()}
