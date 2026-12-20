"""Export the frozen G2 generator's candidate unions for offline ranking."""

import torch

from pipeline.common import dump_json
from .candidates import CandidateRecords, RankerDatasetShardWriter


VIEW_NAMES = ['famae', 'text', 'graph']


@torch.no_grad()
def build_cache(model, loader, sid_maps, output, split, beam_size, max_candidates, shard_size, device):
    output.mkdir(parents=True, exist_ok=False)
    model.eval()
    decoder = CandidateRecords([m.cpu() for m in sid_maps], beam_size, max_candidates)
    writer = RankerDatasetShardWriter(str(output), shard_size, split)
    count, kept, indices, missing = 0, 0, [], [0, 0, 0]
    for history, target, lengths, users in loader:
        history_gpu = history.to(device)
        views = decoder.decode(model.retrieve([m[history_gpu] for m in sid_maps], history_gpu, beam_size))
        count += target.numel()
        for v, (_, _, invalid) in enumerate(views):
            missing[v] += sum(invalid)
        for row in range(target.size(0)):
            item = decoder._build_record(split, users[row].item(), history[row], lengths[row].item(),
                                         target[row].item(), [v[0][row] for v in views],
                                         [v[1][row] for v in views])
            if item is not None:
                if item['target_in_union'].item():
                    indices.append(kept)
                writer.add(item)
                kept += 1
    manifest = writer.close()
    torch.save(torch.tensor(indices, dtype=torch.long), output / 'recallable_union_indices.pt')
    meta = {'split': split, 'total_samples': count, 'kept_samples': kept,
            'coverage': kept / max(count, 1), 'recallable_union_samples': len(indices),
            'recallable_union_coverage': len(indices) / max(count, 1),
            'decoder_names': VIEW_NAMES, 'candidate_size': max_candidates,
            'missing_ratio_by_view': {name: n / max(count * beam_size, 1)
                                      for name, n in zip(VIEW_NAMES, missing)},
            'num_shards': len(manifest['shards'])}
    dump_json(output / 'split_meta.json', meta)
    return meta
