"""Independent history-ranker and evidence-adapter optimization."""

import torch
from torch.nn import functional as F
from transformers.optimization import get_scheduler

from pipeline.common import dump_json, record
from .evaluate import evaluate
from .features import build_features


def fit(model, loaders, output, options, device, use_evidence=False):
    output.mkdir(parents=True, exist_ok=False)
    if use_evidence:
        backbone = [p for module in model.impl._base_modules() for p in module.parameters()]
        branch = list(model.impl.score_feature_encoder.parameters()) + list(model.impl.score_to_hidden.parameters())
        groups = [{'params': backbone, 'lr': options['backbone_lr']},
                  {'params': branch, 'lr': options['lr']}]
    else:
        groups = model.parameters()
    optimizer = torch.optim.AdamW(groups, lr=options['lr'], weight_decay=options['weight_decay'])
    # These baseline passes also preserve the original DataLoader RNG consumption.
    dump_json(output / 'cache_baselines.json', {
        split: evaluate(None, loaders[split], device) for split in ('val', 'test')
    })
    scheduler = get_scheduler('cosine', optimizer, num_warmup_steps=options['warmup_epochs'],
                              num_training_steps=options['epochs'])
    best, stale = None, 0
    for epoch in range(options['epochs']):
        model.train()
        losses = []
        lr = optimizer.param_groups[-1]['lr']
        for batch in loaders['train']:
            b = {key: value.to(device) for key, value in batch.items()}
            scores = model(b['history_item_ids'].long(), b['candidate_item_ids'].long(),
                           b['candidate_mask'].bool(), build_features(b) if use_evidence else None)
            optimizer.zero_grad()
            loss = F.cross_entropy(scores, b['target_pos'].long())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        if not losses:
            raise ValueError('The training cache contains no retrieved targets')
        # Warmup and cosine decay advance once per completed training epoch.
        scheduler.step()
        row = {'epoch': epoch, 'train_loss': sum(losses) / len(losses), 'lr': lr}
        if (epoch + 1) % options['eval_every'] == 0:
            row['validation'] = evaluate(model, loaders['val'], device, use_evidence)
            row['test'] = evaluate(model, loaders['test'], device, use_evidence)
            monitor = row['validation']['R@10']
            if best is None or monitor > best:
                best, stale = monitor, 0
                torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                           output / 'best_model.pth')
                dump_json(output / 'selection.json', {'epoch': epoch, 'validation': row['validation']})
            else:
                stale += 1
        record(output, row)
        if stale >= options['patience']:
            break
    if best is None:
        raise ValueError('No validation checkpoint: epochs must reach eval_every')
