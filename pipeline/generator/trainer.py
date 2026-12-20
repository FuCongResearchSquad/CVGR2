"""SID-generator optimization with validation-selected checkpoints."""

import torch
from transformers.optimization import get_scheduler

from pipeline.common import dump_json, record
from .evaluate import evaluate


def fit(model, loaders, sid_maps, output, options, beam_size, device):
    torch.set_float32_matmul_precision('high')
    output.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options['lr'],
                                  weight_decay=options['weight_decay'])
    scheduler = get_scheduler('cosine', optimizer, num_warmup_steps=options['warmup_epochs'],
                              num_training_steps=options['epochs'])
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    best, stale = None, 0
    for epoch in range(options['epochs']):
        model.train()
        lr = optimizer.param_groups[0]['lr']
        loss_sum, steps = None, 0
        for history, target, _, _ in loaders['train']:
            history, target = history.to(device), target.to(device)
            optimizer.zero_grad()
            loss = model([m[history] for m in sid_maps], history, [m[target] for m in sid_maps])['loss']
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum = loss.detach() if loss_sum is None else loss_sum + loss.detach()
            steps += 1
        if not steps:
            raise ValueError('Empty generator training split')
        scheduler.step()
        row = {'epoch': epoch, 'train_loss': (loss_sum / steps).item(),
               'lr': lr, 'lr_after_step': optimizer.param_groups[0]['lr']}
        if (epoch + 1) % options['eval_every'] == 0:
            row['validation'] = evaluate(model, loaders['val'], sid_maps, beam_size, device)
            row['test'] = evaluate(model, loaders['test'], sid_maps, beam_size, device)
            monitor = row['validation']['R@10']
            if best is None or monitor > best:
                best, stale = monitor, 0
                torch.save(model.state_dict(), output / 'best_model.pth')
                dump_json(output / 'selection.json', {'epoch': epoch, 'validation': row['validation']})
            else:
                stale += 1
        if epoch + 1 in options.get('save_epochs', []):
            torch.save(model.state_dict(), output / f'epoch_{epoch + 1}.pth')
        record(output, row)
        if stale >= options['patience']:
            break
    if best is None:
        raise ValueError('No validation checkpoint: epochs must reach eval_every')
    torch.save(model.state_dict(), output / 'last_model.pth')
