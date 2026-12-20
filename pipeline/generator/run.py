"""Train G1/G2 and export the refined generator's offline candidate cache."""

import argparse
from dataclasses import asdict

import torch

from dataset.tensors import load_assets
from pipeline.common import dump_json, load_config, seed_all, stage_log, stage_root
from .build_candidates import build_cache, VIEW_NAMES
from .dataset import history_loader
from .evaluate import evaluate
from .model import GeneratorConfig, CVGR2Generator
from .trainer import fit


def run_stage(stage, cfg, resolve, device):
    seed_all(cfg)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision('highest' if stage == 'cache' else 'high')
    root = stage_root(cfg, resolve, stage)
    source = cfg['dense_source']['generator']
    assets = load_assets(resolve(cfg['assets']))
    settings = GeneratorConfig(
        vocab_sizes=tuple(int(m.max()) + 2 for m in assets['sid_maps']), **cfg['generator']
    )
    model = CVGR2Generator(settings, None if stage == 'g1' else assets[f'{source}_embeddings'])
    if stage == 'g2':
        g1 = stage_root(cfg, resolve, 'g1') / 'g1/best_model.pth'
        model.initialize_from_g1(torch.load(g1, map_location='cpu', weights_only=True))
    elif stage == 'cache':
        model.load_state_dict(torch.load(root / 'g2/best_model.pth', map_location='cpu', weights_only=True))
    model.to(device)
    maps = [m.to(device) for m in assets['sid_maps']]
    processed = resolve(cfg['dataset']['processed'])

    def loader(split, batch_size, shuffle=False, workers=4):
        return history_loader(processed, split, settings.max_history, batch_size, shuffle, workers)

    if stage == 'cache':
        output = root / 'cache'
        output.mkdir(parents=True, exist_ok=False)
        metas = {}
        for split in ('train', 'val', 'test'):
            cache_split = 'valid' if split == 'val' else split
            metas[cache_split] = build_cache(
                model, loader(split, cfg['eval_batch_size'], workers=0), maps, output / cache_split,
                cache_split, cfg['beam_size'], cfg['max_candidates'], cfg['cache_shard_size'], device
            )
        dump_json(output / 'meta.json', {
            'format_version': 1, 'dense_source': source, 'decoder_names': VIEW_NAMES,
            'num_views': 3, 'beam_size': cfg['beam_size'], 'max_candidates': cfg['max_candidates'],
            'shard_size': cfg['cache_shard_size'], 'split_metas': metas,
            'generator': asdict(settings), 'checkpoint': str(root / 'g2/best_model.pth'),
        })
        torch.set_float32_matmul_precision('high')
        direct = evaluate(model, loader('test', cfg['eval_batch_size']), maps, cfg['beam_size'], device)
        dump_json(root / 'g2/test_metrics.json', direct)
    else:
        opts = cfg['training'][stage]
        loaders = {split: loader(split, opts['batch_size'] if split == 'train' else cfg['eval_batch_size'],
                                  shuffle=split == 'train') for split in ('train', 'val', 'test')}
        fit(model, loaders, maps, root / stage, opts, cfg['beam_size'], device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/bp.json')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--stage', choices=['all', 'g1', 'g2', 'cache'], default='all')
    args = parser.parse_args(argv)
    cfg, resolve = load_config(args.config)
    for stage in ('g1', 'g2', 'cache') if args.stage == 'all' else (args.stage,):
        with stage_log(stage_root(cfg, resolve, stage), stage, cfg):
            run_stage(stage, cfg, resolve, torch.device(args.device))


if __name__ == '__main__':
    main()
