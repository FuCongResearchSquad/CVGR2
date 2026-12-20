"""Train directed Node2Vec with validation-selected item retrieval."""

import math
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.common import arguments, load_config, seed_all, stage_log, record
from .build import build_graph, training_sequences


def walks(neighbors, weights, length, repetitions, p, q, rng):
    if min(length - 1, repetitions, p, q) <= 0:
        raise ValueError('Node2Vec requires length >= 2 and positive repetitions, p, q')
    sets = [set(row) for row in neighbors]
    result = []
    for start, adjacent in enumerate(neighbors):
        if not adjacent:
            continue
        for _ in range(repetitions):
            walk = [start]
            while len(walk) < length and neighbors[walk[-1]]:
                node = walk[-1]
                probability = np.array(weights[node], dtype=float)
                if len(walk) > 1:
                    previous = walk[-2]
                    probability *= [1 / p if c == previous else 1 if c in sets[previous] else 1 / q
                                    for c in neighbors[node]]
                walk.append(int(rng.choice(neighbors[node], p=probability / probability.sum())))
            result.append(walk)
    if not result:
        raise ValueError('No edges remain in the training graph')
    return result


class SkipGram(nn.Module):
    def __init__(self, num_items, dimension):
        super().__init__()
        self.source = nn.Embedding(num_items, dimension)
        self.context = nn.Embedding(num_items, dimension)
        nn.init.xavier_uniform_(self.source.weight)
        nn.init.zeros_(self.context.weight)
        self.scale = math.sqrt(dimension)

    def forward(self, source, target, negative):
        a = F.normalize(self.source(source), dim=-1)
        b = F.normalize(self.context(target), dim=-1)
        c = F.normalize(self.context(negative), dim=-1)
        positive = (a * b).sum(-1) * self.scale
        negative = (a[:, None] * c).sum(-1) * self.scale
        return -(F.logsigmoid(positive) + F.logsigmoid(-negative).sum(-1)).mean()


@torch.no_grad()
def evaluate(embedding, rows, batch_size, device):
    table = F.normalize(embedding, dim=-1)
    hits, count = 0, 0
    for start in range(0, len(rows), batch_size):
        batch = rows.iloc[start:start + batch_size]
        target = torch.tensor(batch.target.to_numpy() - 1, device=device)
        query = table.new_zeros(len(batch), table.size(1))
        seen = []
        for index, row in enumerate(batch.itertuples()):
            history = [int(item) - 1 for item in row.history if int(item) > 0]
            if history:
                query[index] = table[history[-10:]].sum(0)
            seen.append([item for item in set(history) if item != int(row.target) - 1])
        score = query @ table.T
        for index, history in enumerate(seen):
            score[index, history] = -torch.inf
        values, indices = score.topk(min(10, table.size(0)), dim=1)
        hits += (indices.eq(target[:, None]) & values.isfinite()).any(1).sum().item()
        count += target.numel()
    if not count:
        raise ValueError('Empty graph validation set')
    return 100 * hits / count


def train(cfg, resolve, device):
    data = resolve(cfg['dataset']['processed'])
    output = resolve(cfg['output']) / 'preprocessing' / 'graph'
    output.mkdir(parents=True, exist_ok=False)
    opts = cfg['preprocessing']['graph']
    n = torch.load(data / 'item_fields.pt', weights_only=True).size(0) - 1
    neighbors, weights = build_graph(training_sequences(data), n, opts.get('topk', 100), opts.get('reverse_window', 5))
    torch.save({'neighbors': neighbors, 'weights': weights}, output / 'graph.pt')
    neighbors = [[item - 1 for item in row] for row in neighbors[1:]]
    weights = weights[1:]
    rng = np.random.default_rng(cfg.get('seed', 42))
    paths = walks(neighbors, weights, opts['walk_length'], opts['num_walks'], opts['p'], opts['q'], rng)
    print(f'Graph: {n} items, {sum(map(len, neighbors))} edges, {len(paths)} walks', flush=True)
    degree = np.array([sum(w) for w in weights])
    active = np.flatnonzero(degree > 0)
    probability = degree[active] ** .75
    probability /= probability.sum()
    model = SkipGram(n, opts['dimension']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=opts['lr'])
    validation = pd.read_parquet(data / 'parquet' / 'valid', columns=['history', 'target'])
    best, stale = -1, 0
    for epoch in range(1, opts['epochs'] + 1):
        model.train()
        summed = 0.
        for _ in range(opts['steps_per_epoch']):
            sources, targets = [], []
            for _ in range(opts['batch_size']):
                path = paths[rng.integers(len(paths))]
                position = rng.integers(len(path))
                positions = [i for i in range(max(0, position - opts['context_size']),
                             min(len(path), position + opts['context_size'] + 1)) if i != position]
                sources.append(path[position])
                targets.append(path[rng.choice(positions)])
            negative = rng.choice(active, size=(len(sources), opts['negative_samples']), p=probability)
            a, b, c = [torch.as_tensor(x, device=device, dtype=torch.long) for x in (sources, targets, negative)]
            loss = model(a, b, c)
            loss += opts.get('l2_reg', 1e-6) * (model.source(a).square().sum() + model.context(b).square().sum()) / len(sources)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite Node2Vec loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            summed += loss.item()
        row = {'epoch': epoch, 'loss': summed / opts['steps_per_epoch']}
        if epoch % opts.get('eval_every', 3) == 0 or epoch == opts['epochs']:
            model.eval()
            value = evaluate(model.source.weight.detach(), validation, opts.get('eval_batch_size', 128), device)
            row['validation'] = {'R@10': value}
            if value > best:
                best, stale = value, 0
                torch.save({'state_dict': model.state_dict(), 'epoch': epoch, 'validation': value}, output / 'best.pt')
            else:
                stale += 1
        record(output, row)
        if stale >= opts.get('patience', 8):
            break
    model.load_state_dict(torch.load(output / 'best.pt', weights_only=True, map_location=device)['state_dict'])
    embedding = model.source.weight.detach().cpu().clone()
    embedding = torch.cat([embedding.new_zeros(1, embedding.size(1)), embedding])
    torch.save(embedding, output / 'embeddings.pt')


def main(argv=None):
    args = arguments(__doc__, argv)
    cfg, resolve = load_config(args.config)
    seed_all(cfg)
    with stage_log(resolve(cfg['output']), 'graph', cfg):
        train(cfg, resolve, args.device)


if __name__ == '__main__':
    main()
