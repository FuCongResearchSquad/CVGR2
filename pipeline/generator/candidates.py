"""Beam-score normalization and the original offline candidate record format."""

import os

import torch

from pipeline.common import dump_json


def build_item_info_maps(beam_sequences, beam_scores, sid_to_items):
    beam_scores = beam_scores.float()
    beam_probs = torch.softmax(beam_scores, dim=-1)
    entropy_tensor = -(
        beam_probs * beam_probs.clamp_min(1e-12).log()
    ).sum(dim=-1)

    seq_cpu = beam_sequences.detach().cpu()
    prob_cpu = beam_probs.detach().cpu()
    entropies = entropy_tensor.detach().cpu().tolist()

    info_maps = []
    missing_counts = []
    for batch_idx in range(seq_cpu.size(0)):
        info_map = {}
        missing = 0
        for rank_idx in range(seq_cpu.size(1)):
            sid_key = tuple(seq_cpu[batch_idx, rank_idx].tolist())
            item_ids = sid_to_items.get(sid_key)
            if not item_ids:
                missing += 1
                continue
            prob = float(prob_cpu[batch_idx, rank_idx].item())
            rank = int(rank_idx + 1)
            for item_id in item_ids:
                prev = info_map.get(item_id)
                if prev is None:
                    info_map[item_id] = {"prob": prob, "rank": rank}
                else:
                    prev["prob"] = max(prev["prob"], prob)
                    prev["rank"] = min(prev["rank"], rank)
        info_maps.append(info_map)
        missing_counts.append(missing)
    return info_maps, entropies, missing_counts


class RankerDatasetShardWriter:
    def __init__(self, split_dir, shard_size, split_name):
        self.split_dir = split_dir
        self.shard_size = int(shard_size)
        self.split_name = split_name
        self.shard_idx = 0
        self.records = []
        self.manifest = {"split": split_name, "shards": [], "num_samples": 0}

    def add(self, record):
        self.records.append(record)
        if len(self.records) >= self.shard_size:
            self.flush()

    def flush(self):
        if not self.records:
            return
        shard_name = f"shard_{self.shard_idx:05d}.pt"
        shard_path = os.path.join(self.split_dir, shard_name)
        keys = list(self.records[0].keys())
        payload = {}
        for key in keys:
            values = [record[key] for record in self.records]
            if torch.is_tensor(values[0]):
                payload[key] = torch.stack(values, dim=0)
            else:
                payload[key] = torch.tensor(values)
        torch.save(payload, shard_path)
        self.manifest["shards"].append(
            {
                "path": shard_name,
                "num_samples": len(self.records),
            }
        )
        self.manifest["num_samples"] += len(self.records)
        self.records = []
        self.shard_idx += 1

    def close(self):
        self.flush()
        dump_json(os.path.join(self.split_dir, "manifest.json"), self.manifest)
        return self.manifest
class CandidateRecords:
    def __init__(self, sid_maps, beam_size=50, max_candidates=160):
        self.beam_size = beam_size
        self.max_candidates = max_candidates
        self.lookups = [
            {tuple(code): [item] for item, code in enumerate(table.tolist()) if item > 0}
            for table in sid_maps
        ]

    def decode(self, beams):
        return [build_item_info_maps(codes, scores, lookup)
                for (codes, scores), lookup in zip(beams, self.lookups)]

    def _candidate_sort_key(self, item_id, info_maps):
        infos = [info_map.get(item_id) for info_map in info_maps]
        prob_sum = sum(info["prob"] if info is not None else 0.0 for info in infos)
        rank_sum = sum(
            info["rank"] if info is not None else self.beam_size + 1
            for info in infos
        )
        return (-prob_sum, rank_sum, item_id)

    def _build_record(
        self,
        split,
        user_id,
        history,
        history_len,
        target_item,
        info_maps,
        entropies,
    ):
        target_item = int(target_item)
        target_in_views = [target_item in info_map for info_map in info_maps]
        target_in_union = any(target_in_views)
        if split == "train" and not target_in_union:
            return None

        union_set = set()
        for info_map in info_maps:
            union_set.update(info_map)
        union_items = list(union_set)
        union_items.sort(
            key=lambda item_id: self._candidate_sort_key(item_id, info_maps)
        )
        union_size = len(union_items)
        if union_size > self.max_candidates:
            raise ValueError(
                f"Union size {union_size} exceeds ranker_max_candidates={self.max_candidates}"
            )

        candidate_items = union_items + [0] * (self.max_candidates - union_size)
        candidate_mask = [1] * union_size + [0] * (self.max_candidates - union_size)

        view_in = []
        view_rank = []
        view_prob = []
        target_pos = -1

        for idx, item_id in enumerate(candidate_items):
            if item_id == target_item:
                target_pos = idx
            candidate_in = []
            candidate_rank = []
            candidate_prob = []
            for info_map in info_maps:
                info = None if item_id == 0 else info_map.get(item_id)
                present = info is not None
                candidate_in.append(present)
                candidate_rank.append(
                    info["rank"] if present else self.beam_size + 1
                )
                candidate_prob.append(info["prob"] if present else 0.0)
            view_in.append(candidate_in)
            view_rank.append(candidate_rank)
            view_prob.append(candidate_prob)

        if split == "train" and target_pos < 0:
            raise ValueError("Train sample target should be in candidate union.")

        return {
            "user_id": torch.tensor(int(user_id), dtype=torch.int32),
            "history_item_ids": history.to(dtype=torch.int32).cpu(),
            "history_len": torch.tensor(int(history_len), dtype=torch.int16),
            "target_item_id": torch.tensor(target_item, dtype=torch.int32),
            "target_pos": torch.tensor(target_pos, dtype=torch.int16),
            "target_in_views": torch.tensor(target_in_views, dtype=torch.bool),
            "target_in_union": torch.tensor(target_in_union, dtype=torch.bool),
            "union_size": torch.tensor(union_size, dtype=torch.int16),
            "view_entropy": torch.tensor(entropies, dtype=torch.float16),
            "candidate_item_ids": torch.tensor(candidate_items, dtype=torch.int32),
            "candidate_mask": torch.tensor(candidate_mask, dtype=torch.bool),
            "view_in": torch.tensor(view_in, dtype=torch.bool),
            "view_rank": torch.tensor(view_rank, dtype=torch.int16),
            "view_prob": torch.tensor(view_prob, dtype=torch.float16),
        }
