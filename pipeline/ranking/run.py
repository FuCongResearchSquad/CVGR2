"""Train the history ranker and evidence adapter using the offline candidate cache."""

import argparse

import torch
from torch.utils.data import DataLoader

from dataset.tensors import load_assets
from pipeline.common import dump_json, load_json, load_config, seed_all, stage_log, stage_root
from .dataset import OfflineRankerDataset, ShardBatchSampler
from .evaluate import evaluate
from .model import HistoryRanker, EvidenceAdapter, Ranker
from .trainer import fit


def make_loaders(cache, batch_size, eval_batch_size):
    train = OfflineRankerDataset(str(cache), 'train')
    loaders = {'train': DataLoader(train, batch_sampler=ShardBatchSampler(train, batch_size),
                                   num_workers=0, pin_memory=True)}
    for split, folder in (('val', 'valid'), ('test', 'test')):
        dataset = OfflineRankerDataset(str(cache), folder, recallable_only=True)
        loaders[split] = DataLoader(dataset, batch_size=eval_batch_size, shuffle=False,
                                    num_workers=0, pin_memory=True)
    return loaders


def run_stage(stage, cfg, resolve, device):
    seed_all(cfg)
    torch.set_float32_matmul_precision('highest')
    root = stage_root(cfg, resolve, stage)
    generator_root = stage_root(cfg, resolve, 'cache')
    cache = generator_root / 'cache'
    meta = load_json(cache / 'meta.json')
    if meta['dense_source'] != cfg['dense_source']['generator']:
        raise ValueError('Candidate cache does not match dense_source.generator; rebuild it with --stage cache')
    if meta['num_views'] != 3 or meta['max_candidates'] != cfg['max_candidates']:
        raise ValueError('Candidate cache does not match the configured three-view ranker')
    assets = load_assets(resolve(cfg['assets']))
    source = cfg['dense_source']['ranker']
    embeddings = assets[f'{source}_embeddings']
    settings = dict(max_history=cfg['generator']['max_history'],
                    max_candidates=cfg['max_candidates'], **cfg['ranker'])
    if stage == 'r1':
        impl = HistoryRanker(embeddings, **settings)
    else:
        base = torch.load(root / 'r1/best_model.pth', map_location='cpu', weights_only=True)
        impl = EvidenceAdapter(embeddings, base, **settings)
    model = Ranker(impl).to(device)
    opts = cfg['training']['r2' if stage == 'evaluate' else stage]
    loaders = make_loaders(cache, opts['batch_size'], cfg['eval_batch_size'])
    if stage == 'evaluate':
        model.load_state_dict(torch.load(root / 'r2/best_model.pth', map_location='cpu', weights_only=True))
        report = {'CVGR2': evaluate(model, loaders['test'], device, use_evidence=True)}
        direct = generator_root / 'g2/test_metrics.json'
        if direct.exists():
            report['CVGR2-SUM'] = load_json(direct)
        dump_json(root / 'test_metrics.json', report)
        print(report, flush=True)
    else:
        fit(model, loaders, root / stage, opts, device, use_evidence=stage == 'r2')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/bp.json')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--stage', choices=['all', 'r1', 'r2', 'evaluate'], default='all')
    args = parser.parse_args(argv)
    cfg, resolve = load_config(args.config)
    for stage in ('r1', 'r2', 'evaluate') if args.stage == 'all' else (args.stage,):
        with stage_log(stage_root(cfg, resolve, stage), stage, cfg):
            run_stage(stage, cfg, resolve, torch.device(args.device))


if __name__ == '__main__':
    main()
