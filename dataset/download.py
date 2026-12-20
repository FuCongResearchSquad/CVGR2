"""Download official 5-core interactions and category metadata."""

from pathlib import Path
import shutil
from urllib.request import urlopen

from pipeline.common import arguments, load_config, stage_log


BASE = 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023'


def download(url, destination):
    destination = Path(destination)
    if destination.exists():
        print(f'Already downloaded: {destination}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.part')
    print(f'Downloading {url}', flush=True)
    try:
        with urlopen(url, timeout=120) as response, temporary.open('wb') as handle:
            shutil.copyfileobj(response, handle)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    args = arguments(__doc__, argv)
    cfg, resolve = load_config(args.config)
    category = cfg['dataset']['name']
    root = resolve(cfg['dataset']['raw'])
    with stage_log(resolve(cfg['output']), 'download', cfg):
        download(f'{BASE}/benchmark/5core/rating_only/{category}.csv.gz', root / f'{category}.csv.gz')
        download(f'{BASE}/raw/meta_categories/meta_{category}.jsonl.gz', root / f'meta_{category}.jsonl.gz')


if __name__ == '__main__':
    main()
