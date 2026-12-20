"""Train FAMAE and export validation-selected behavioral item embeddings."""

import torch

from dataset.tensors import history_loader
from pipeline.common import arguments, load_config, seed_all, stage_log, record
from .model import FAMAE


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    totals, count = {}, 0
    fused = sum(table(model.fields[1:, i]) for i, table in enumerate(model.tables))
    for history, target in loader:
        history, target = history.to(device), target.to(device)
        for name, masked, candidates in [
            ('mask_item_id_recall_item_id', [0], model.tables[0].weight[1:-1]),
            ('item_retrieval', list(range(len(model.tables))), fused),
        ]:
            scores = model.scores(model(history, target, masked), candidates)
            top = scores.topk(min(10, scores.size(1)), dim=1).indices + 1
            hit = top.eq(target[:, None])
            discount = torch.log2(torch.arange(top.size(1), device=device) + 2.)
            for metric, value in [('HR', hit.any(1).sum()), ('NDCG', (hit / discount).sum())]:
                key = f'{name}@{metric}@10'
                totals[key] = totals.get(key, 0.) + value.item()
        count += target.numel()
    if not count:
        raise ValueError('Empty FAMAE validation set')
    return {key: 100 * value / count for key, value in totals.items()}


def train(cfg, resolve, device):
    data = resolve(cfg['dataset']['processed'])
    output = resolve(cfg['output']) / 'preprocessing' / 'famae'
    output.mkdir(parents=True, exist_ok=False)
    opts = cfg['preprocessing']['famae']
    fields = torch.load(data / 'item_fields.pt', weights_only=True)
    width = cfg['generator']['max_history']
    model = FAMAE(fields, max_history=width, **opts.get('model', {})).to(device)
    loader = history_loader(data / 'train.pt', opts['batch_size'], width, fields.size(0), True)
    validation = history_loader(data / 'val.pt', opts.get('eval_batch_size', 128), width, fields.size(0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=opts['lr'], weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opts['epochs'])
    best, stale = {}, 0
    for epoch in range(1, opts['epochs'] + 1):
        model.train()
        loss_sum, batches = 0., 0
        for history, target in loader:
            loss = model.loss(history.to(device), target.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite FAMAE loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            batches += 1
        if not batches:
            raise ValueError('Empty FAMAE training set')
        scheduler.step()
        row = {'epoch': epoch, 'loss': loss_sum / batches}
        if epoch % opts.get('eval_every', 1) == 0 or epoch == opts['epochs']:
            value = evaluate(model, validation, device)
            row['validation'] = value
            if any(score > best.get(key, -1) for key, score in value.items()):
                best = {key: max(score, best.get(key, -1)) for key, score in value.items()}
                stale = 0
                torch.save({'state_dict': model.state_dict(), 'epoch': epoch, 'validation': value}, output / 'best.pt')
            else:
                stale += 1
        record(output, row)
        if stale >= opts.get('patience', 10):
            break
    selected = torch.load(output / 'best.pt', weights_only=True, map_location=device)
    model.load_state_dict(selected['state_dict'])
    model.eval()
    with torch.no_grad():
        torch.save(model.item_embeddings().cpu(), output / 'embeddings.pt')


def main(argv=None):
    args = arguments(__doc__, argv)
    cfg, resolve = load_config(args.config)
    seed_all(cfg)
    with stage_log(resolve(cfg['output']), 'famae', cfg):
        train(cfg, resolve, args.device)


if __name__ == '__main__':
    main()
