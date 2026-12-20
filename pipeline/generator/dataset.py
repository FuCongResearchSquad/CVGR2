"""Chronological parquet inputs for generator training and candidate export."""

import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, DataLoader


class HistoryDataset(Dataset):
    def __init__(self, path, max_history):
        self.data = pq.read_table(path).to_pydict()
        self.max_history = max_history

    def __len__(self):
        return len(self.data['user_id'])

    def __getitem__(self, index):
        items = self.data['history'][index][-self.max_history:]
        history = torch.zeros(self.max_history, dtype=torch.long)
        if items:
            history[-len(items):] = torch.tensor(items)
        return (history, torch.tensor(self.data['target'][index]),
                torch.tensor(len(items)), torch.tensor(self.data['user_id'][index]))


def history_loader(processed, split, max_history, batch_size, shuffle=False, workers=4):
    path = processed / 'parquet' / ('valid' if split == 'val' else split)
    return DataLoader(HistoryDataset(path, max_history), batch_size=batch_size,
                      shuffle=shuffle, num_workers=workers, pin_memory=True)
