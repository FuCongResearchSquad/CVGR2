import bisect
import math
import os
import random

import torch
from torch.utils.data import Dataset, Sampler

from pipeline.common import load_json


class OfflineRankerDataset(Dataset):
    def __init__(
        self,
        dataset_dir,
        split,
        recallable_only=False,
    ):
        self.dataset_dir = os.path.join(dataset_dir, split)
        self.split = split
        self.recallable_only = bool(recallable_only)
        self.manifest = load_json(os.path.join(self.dataset_dir, "manifest.json"))
        self.split_meta = load_json(os.path.join(self.dataset_dir, "split_meta.json"))
        self.shards = self.manifest["shards"]
        self.cumulative_sizes = []
        total = 0
        for shard in self.shards:
            total += int(shard["num_samples"])
            self.cumulative_sizes.append(total)
        self.total_samples = self.cumulative_sizes[-1] if self.cumulative_sizes else 0
        self._cache_shard_idx = None
        self._cache_payload = None
        self._index_map = None
        if self.recallable_only:
            self._index_map = self._load_or_build_recallable_union_indices()
            self.recallable_samples = int(self._index_map.numel())
        else:
            self.recallable_samples = int(
                self.split_meta.get("recallable_union_samples", self.total_samples)
            )
        self.recallable_coverage = (
            self.recallable_samples / max(self.total_samples, 1)
            if self.recallable_only
            else 1.0
        )

    def __len__(self):
        if self._index_map is not None:
            return int(self._index_map.numel())
        return self.total_samples

    def _load_or_build_recallable_union_indices(self):
        index_path = os.path.join(self.dataset_dir, "recallable_union_indices.pt")
        if os.path.isfile(index_path):
            return torch.load(index_path, map_location="cpu").long()

        indices = []
        global_start = 0
        for shard_idx in range(len(self.shards)):
            payload = self._load_shard(shard_idx)
            recallable = payload["target_in_union"].bool()
            local_indices = recallable.nonzero(as_tuple=False).squeeze(-1).long()
            if local_indices.numel() > 0:
                indices.append(local_indices + global_start)
            global_start += int(self.shards[shard_idx]["num_samples"])

        if indices:
            index_tensor = torch.cat(indices, dim=0)
        else:
            index_tensor = torch.empty(0, dtype=torch.int64)
        torch.save(index_tensor, index_path)
        return index_tensor

    def _locate(self, index):
        shard_idx = bisect.bisect_right(self.cumulative_sizes, index)
        start = 0 if shard_idx == 0 else self.cumulative_sizes[shard_idx - 1]
        local_idx = index - start
        return shard_idx, local_idx

    def _load_shard(self, shard_idx):
        if self._cache_shard_idx == shard_idx and self._cache_payload is not None:
            return self._cache_payload
        shard_path = os.path.join(self.dataset_dir, self.shards[shard_idx]["path"])
        payload = torch.load(shard_path, map_location="cpu")
        self._cache_shard_idx = shard_idx
        self._cache_payload = payload
        return payload

    def __getitem__(self, index):
        if self._index_map is not None:
            index = int(self._index_map[index].item())
        shard_idx, local_idx = self._locate(index)
        payload = self._load_shard(shard_idx)
        return {key: value[local_idx].clone() for key, value in payload.items()}


class ShardBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, shuffle=True, drop_last=False):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)

    def __iter__(self):
        shard_indices = list(range(len(self.dataset.shards)))
        if self.shuffle:
            random.shuffle(shard_indices)

        start = 0
        for shard_idx in range(len(self.dataset.shards)):
            shard_len = int(self.dataset.shards[shard_idx]["num_samples"])
            self.dataset.shards[shard_idx]["start_index"] = start
            start += shard_len

        for shard_idx in shard_indices:
            shard = self.dataset.shards[shard_idx]
            shard_len = int(shard["num_samples"])
            shard_start = int(shard["start_index"])
            local_indices = list(range(shard_len))
            if self.shuffle:
                random.shuffle(local_indices)
            for batch_start in range(0, shard_len, self.batch_size):
                batch_local = local_indices[batch_start : batch_start + self.batch_size]
                if self.drop_last and len(batch_local) < self.batch_size:
                    continue
                yield [shard_start + idx for idx in batch_local]

    def __len__(self):
        total = 0
        for shard in self.dataset.shards:
            shard_len = int(shard["num_samples"])
            if self.drop_last:
                total += shard_len // self.batch_size
            else:
                total += math.ceil(shard_len / self.batch_size)
        return total
