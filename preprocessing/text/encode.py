"""Encode item text in item-ID order and standardize embedding dimensions."""

import json
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from pipeline.common import arguments, load_config, seed_all, stage_log


def encode(cfg, resolve, device):
    from sentence_transformers import SentenceTransformer

    output = resolve(cfg['output']) / 'preprocessing' / 'text'
    if output.exists():
        raise FileExistsError(output)
    with (resolve(cfg['dataset']['processed']) / 'item_text.jsonl').open() as handle:
        rows = [json.loads(line) for line in handle]
    rows.sort(key=lambda row: row['item_id'])
    if not rows or [r['item_id'] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError('Text rows must contain item IDs 1..N exactly once')
    opts = cfg['preprocessing']['text']
    encoder = SentenceTransformer(opts['model'], device=device)
    embeddings = encoder.encode([r['text'] for r in rows], batch_size=opts.get('batch_size', 4),
                                convert_to_numpy=True, show_progress_bar=True)
    scaler = StandardScaler()
    embeddings = torch.from_numpy(scaler.fit_transform(embeddings).astype(np.float32))
    embeddings = torch.cat([embeddings.new_zeros(1, embeddings.size(1)), embeddings])
    if not torch.isfinite(embeddings).all():
        raise ValueError('Non-finite text embeddings')
    output.mkdir(parents=True)
    torch.save(embeddings, output / 'embeddings.pt')
    torch.save({'mean': torch.tensor(scaler.mean_), 'scale': torch.tensor(scaler.scale_)}, output / 'scaler.pt')
    print(f'Text embeddings: {tuple(embeddings.shape)}')


def main(argv=None):
    args = arguments(__doc__, argv)
    cfg, resolve = load_config(args.config)
    seed_all(cfg)
    with stage_log(resolve(cfg['output']), 'text', cfg):
        encode(cfg, resolve, args.device)


if __name__ == '__main__':
    main()
