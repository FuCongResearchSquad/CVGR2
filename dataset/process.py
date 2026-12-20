"""Run dataset preprocessing and export aligned tensors for the training pipeline."""

import argparse
import gzip
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from .tensors import read_split
from pipeline.common import load_config, stage_log


def locate(root, name):
    path = Path(root) / name
    if path.exists():
        return path
    archive = Path(str(path) + '.gz')
    if not archive.exists():
        raise FileNotFoundError(f'{name}[.gz] not found in {root}; run dataset.download first')
    temporary = path.with_suffix(path.suffix + '.part')
    with gzip.open(archive, 'rb') as source, temporary.open('wb') as target:
        shutil.copyfileobj(source, target)
    temporary.replace(path)
    return path


def export_tensors(output, category, max_history):
    parquet = output / 'parquet'
    cache = output / 'pipeline_cache'
    splits = {}
    for split, source in [('train', 'train'), ('val', 'valid'), ('test', 'test')]:
        values = read_split(parquet / source, max_history)
        torch.save(values, output / f'{split}.pt')
        splits[split] = len(values['target'])
    frame = pd.read_parquet(parquet / 'item_feature').sort_values('item_id')
    columns = ['item_id', 'store_id', 'cate1_id', 'cate2_id', 'cate3_id']
    fields = torch.tensor(frame[columns].to_numpy(), dtype=torch.long)
    if not torch.equal(fields[:, 0], torch.arange(1, len(fields) + 1)):
        raise ValueError('Expected contiguous item IDs starting at one')
    torch.save(torch.cat([torch.zeros(1, 5, dtype=torch.long), fields]), output / 'item_fields.pt')
    mapping = pd.read_parquet(cache / 'item_id_mapping')
    (output / 'item_mapping.json').write_text(json.dumps(dict(zip(mapping.parent_asin, mapping.item_id))) + '\n')
    metadata = pd.read_json(cache / f'meta_{category}.jsonl', lines=True)
    texts = mapping.merge(metadata, on='parent_asin', how='inner').sort_values('item_id')
    with (output / 'item_text.jsonl').open('w') as handle:
        for row in texts.itertuples():
            handle.write(json.dumps({'item_id': int(row.item_id), 'text': row.meta_text}) + '\n')
    # The graph uses the longest history+target among each user's training rows.
    train = pd.read_parquet(parquet / 'train')
    train['length'] = train.history.map(len)
    longest = train.loc[train.groupby('user_id', sort=True)['length'].idxmax()]
    with (output / 'train_sequences.jsonl').open('w') as handle:
        for row in longest.itertuples():
            handle.write(json.dumps({'user_id': int(row.user_id),
                'items': [int(i) for i in row.history] + [int(row.target)]}) + '\n')
    summary = {'items': len(fields), 'splits': splits, 'max_history': max_history,
               'protocol': '5-core input, metadata filtering, 99th-percentile truncation, leave-one-out with unseen-item reassignment'}
    (output / 'manifest.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


def import_resid(source, mapping, meta_path, csv_path, output, category, spark, max_history):
    from .stages import run_preprocessing

    tables = ('train', 'valid', 'test', 'item_feature')
    for name in tables:
        if not (source / name).is_dir():
            raise FileNotFoundError(f'Missing ReSID directory: {source / name}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        cache = root / 'pipeline_cache'
        if mapping is not None:
            ids = pd.read_parquet(mapping, columns=['parent_asin', 'item_id']).sort_values('parent_asin')
            if (ids.isna().any().any() or not ids.parent_asin.is_unique
                    or ids.item_id.tolist() != list(range(1, len(ids) + 1))):
                raise ValueError('Expected ReSID item IDs 1..N in ascending parent_asin order')
            mapping_dir = cache / 'item_id_mapping'
            mapping_dir.mkdir(parents=True)
            ids.astype({'item_id': 'int32'}).to_parquet(mapping_dir / 'part-00000.parquet', index=False)
        run_preprocessing(str(meta_path), csv_path, str(cache), str(root / 'catalog'),
                          category, spark, str(root), catalog_only=True)
        # Never attach Amazon text by row order or catalog size alone.
        expected = pd.read_parquet(source / 'item_feature').set_index('item_id').sort_index()
        actual = pd.read_parquet(root / 'catalog' / 'item_feature').set_index('item_id').sort_index()
        ids = pd.read_parquet(cache / 'item_id_mapping', columns=['item_id'])
        if len(ids) != len(expected) or not expected.equals(actual):
            raise ValueError('ReSID item features do not match the Amazon catalog. Check the category and ID mapping.')
        ready = root / 'processed'
        for name in tables:
            shutil.copytree(source / name, ready / 'parquet' / name)
        cache.rename(ready / 'pipeline_cache')
        export_tensors(ready, category, max_history)
        ready.rename(output)


def process(cfg, resolve, resid=None, mapping=None):
    from pyspark.sql import SparkSession
    from .stages import run_preprocessing

    opts = cfg['dataset']
    raw, output = resolve(opts['raw']), resolve(opts['processed'])
    if output.exists():
        raise FileExistsError(f'Processed data already exists: {output}')
    category = opts['name']
    csv_path = locate(raw, f'{category}.csv') if mapping is None else None
    meta_path = locate(raw, f'meta_{category}.jsonl')
    spark = (SparkSession.builder.appName('CVGR2 dataset preprocessing')
             .master(f"local[{cfg.get('cpu_threads', 4)}]")
             .config('spark.driver.memory', opts.get('spark_memory', '32g'))
             .config('spark.driver.maxResultSize', '8g')
             .config('spark.sql.ansi.enabled', 'false')
             .config('spark.hadoop.fs.defaultFS', 'file:///').getOrCreate())
    spark.sparkContext.setLogLevel('ERROR')
    try:
        if resid is not None:
            return import_resid(resid, mapping, meta_path, csv_path, output, category,
                                spark, cfg['generator']['max_history'])
        output.mkdir(parents=True)
        run_preprocessing(str(meta_path), str(csv_path), str(output / 'pipeline_cache'),
                          str(output / 'parquet'), category, spark, str(output))
    finally:
        spark.stop()
    export_tensors(output, category, cfg['generator']['max_history'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/bp.json')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resid', type=Path, help='ReSID leave_one_out/dataset directory')
    parser.add_argument('--item-mapping', type=Path, help='Matching ReSID item_id_mapping Parquet file or directory')
    args = parser.parse_args(argv)
    if args.item_mapping is not None and args.resid is None:
        parser.error('--item-mapping requires --resid')
    cfg, resolve = load_config(args.config)
    with stage_log(resolve(cfg['output']), 'dataset', cfg):
        process(cfg, resolve, args.resid, args.item_mapping)


if __name__ == '__main__':
    main()
