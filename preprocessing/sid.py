"""GAOQ: balanced hierarchical clustering with globally aligned SID indices."""

from collections import defaultdict
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from dataset.tensors import load_assets
from pipeline.common import arguments, load_config, seed_all, stage_log, record
from .balanced_kmeans import WeightedKMeansConstrained


def cluster(x, count, n_init=10, max_iter=300):
    count = min(int(count), len(x))
    if count <= 0:
        raise ValueError('Codebook sizes and item count must be positive')
    if count == len(x):
        return np.arange(count), x.copy()
    if count == 1:
        return np.zeros(len(x), dtype=int), x.mean(0, keepdims=True)
    model = WeightedKMeansConstrained(n_clusters=count, size_min=len(x) // count,
                                     size_max=(len(x) + count - 1) // count,
                                     random_state=0, n_init=n_init, max_iter=max_iter,
                                     tol=1e-4, cost_scale=1000.)
    labels = model.fit_predict(x, sample_weight=np.ones(len(x)))
    return labels, model.cluster_centers_


def quantize(embedding, k1, k2, n_init=10, max_iter=300):
    x = np.asarray(embedding, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected a finite nonempty embedding matrix')
    k1, k2 = min(k1, len(x)), min(k2, len(x))
    if k2 > x.shape[1]:
        raise ValueError('The second codebook must not exceed the embedding dimension for orthogonal alignment')
    labels, centers = cluster(x, k1, n_init, max_iter)
    directions = np.linalg.qr(np.random.RandomState(0).normal(size=(x.shape[1], k2)))[0].T
    codes = np.zeros((len(x), 3), dtype=np.int64)
    codes[:, 0] = labels
    for parent in np.unique(labels):
        mask = labels == parent
        local_labels, local_centers = cluster(x[mask], k2, n_init, max_iter)
        residual = local_centers - centers[parent]
        residual /= np.maximum(np.linalg.norm(residual, axis=1, keepdims=True), 1e-12)
        _, assignment = linear_sum_assignment(-(residual @ directions.T))
        codes[mask, 1] = assignment[local_labels]
    _, codes[:, 1] = np.unique(codes[:, 1], return_inverse=True)
    counts = defaultdict(int)
    for row in codes:
        key = tuple(row[:2])
        row[2] = counts[key]
        counts[key] += 1
    raw = torch.tensor(codes + 1)
    sizes = raw.max(0).values
    offsets = torch.cat([sizes.new_zeros(1), sizes.cumsum(0)[:-1]])
    padded = torch.zeros(len(raw) + 1, 3, dtype=torch.long)
    padded[1:] = raw + offsets
    return padded, sizes.tolist()


def prepare(cfg, resolve):
    root = resolve(cfg['output']) / 'preprocessing'
    output = root / 'sid'
    output.mkdir(parents=True, exist_ok=False)
    opts = cfg['preprocessing']['sid']
    count = torch.load(resolve(cfg['dataset']['processed']) / 'item_fields.pt', weights_only=True).size(0)
    maps, embeddings, sizes = [], {}, {}
    for view in ('famae', 'text', 'graph'):
        matrix = torch.load(root / view / 'embeddings.pt', weights_only=True, map_location='cpu')
        if matrix.ndim != 2 or matrix.size(0) != count or matrix[0].count_nonzero():
            raise ValueError(f'{view} embeddings are not aligned with the padded item catalog')
        code, size = quantize(matrix[1:].numpy(), **opts)
        torch.save(code, output / f'{view}.pt')
        maps.append(code)
        embeddings[view] = matrix
        sizes[view] = size
        record(output, {'view': view, 'items': count - 1, 'codebook_sizes': size})
    path = resolve(cfg['assets'])
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'sid_maps': maps, 'graph_embeddings': embeddings['graph'],
                'text_embeddings': embeddings['text']}, path)
    load_assets(path)
    (output / 'manifest.json').write_text(json.dumps({'views': sizes, 'items': count - 1}, indent=2) + '\n')


def main(argv=None):
    args = arguments(__doc__, argv)
    cfg, resolve = load_config(args.config)
    seed_all(cfg)
    with stage_log(resolve(cfg['output']), 'sid', cfg):
        prepare(cfg, resolve)


if __name__ == '__main__':
    main()
