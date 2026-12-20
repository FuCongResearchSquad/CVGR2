"""Execute the complete workflow in dependency order."""

import argparse
import subprocess
import sys


STAGES = {
    'download': 'dataset.download', 'dataset': 'dataset.process',
    'text': 'preprocessing.text.encode', 'famae': 'preprocessing.famae.train',
    'graph': 'preprocessing.graph.train', 'sid': 'preprocessing.sid',
    'g1': 'pipeline.generator.run', 'g2': 'pipeline.generator.run',
    'cache': 'pipeline.generator.run', 'r1': 'pipeline.ranking.run',
    'r2': 'pipeline.ranking.run', 'evaluate': 'pipeline.ranking.run',
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/bp.json')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--from-stage', choices=STAGES, default='download')
    args = parser.parse_args(argv)
    order = list(STAGES)
    for stage in order[order.index(args.from_stage):]:
        command = [sys.executable, '-m', STAGES[stage], '--config', args.config, '--device', args.device]
        if stage in ('g1', 'g2', 'cache', 'r1', 'r2', 'evaluate'):
            command.extend(['--stage', stage])
        print(' '.join(command), flush=True)
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
