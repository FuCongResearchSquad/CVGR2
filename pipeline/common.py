"""Shared configuration, artifact paths, and stage logging."""

import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch


def load_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    sources = cfg.setdefault('dense_source', {'generator': 'graph', 'ranker': 'text'})
    if not isinstance(sources, dict) or set(sources) != {'generator', 'ranker'}:
        raise ValueError('dense_source must specify generator and ranker')
    for component, source in sources.items():
        if source not in ('text', 'graph'):
            raise ValueError(f"dense_source.{component} must be 'text' or 'graph', got {source!r}")
    resolve = lambda value: (path.parent / value).resolve()
    return cfg, resolve


def stage_root(cfg, resolve, stage):
    """Share G1 across sources and preserve the original text/text output paths."""
    root = resolve(cfg['output'])
    sources = cfg['dense_source']
    if stage != 'g1' and sources['generator'] == 'graph':
        root = root / 'graph_generator'
    if stage in ('r1', 'r2', 'evaluate') and sources['ranker'] == 'graph':
        root = root / 'graph_ranker'
    return root


def arguments(description, argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--config', default='configs/bp.json')
    parser.add_argument('--device', default='cuda:0')
    return parser.parse_args(argv)


def seed_all(cfg):
    seed = cfg.get('seed', 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(cfg.get('cpu_threads', 4))


def load_json(path):
    return json.loads(Path(path).read_text())


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def record(output, values):
    with (Path(output) / 'history.jsonl').open('a') as handle:
        handle.write(json.dumps(values) + '\n')
    print(json.dumps(values), flush=True)


class Tee:
    def __init__(self, stream, handle):
        self.stream, self.handle = stream, handle

    def write(self, text):
        self.stream.write(text)
        self.handle.write(text)
        self.handle.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.handle.flush()


@contextmanager
def stage_log(root, stage, cfg):
    logs = Path(root) / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    (logs / f'{stage}.config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    with (logs / f'{stage}.log').open('a') as handle:
        with redirect_stdout(Tee(sys.stdout, handle)), redirect_stderr(Tee(sys.stderr, handle)):
            print(json.dumps({'stage': stage, 'event': 'start', 'time': time.time()}))
            try:
                yield
            except BaseException as exc:
                print(json.dumps({'stage': stage, 'event': 'failed', 'error': str(exc)}))
                raise
            print(json.dumps({'stage': stage, 'event': 'complete', 'time': time.time()}))
