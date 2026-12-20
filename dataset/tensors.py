"""Convert chronological parquet histories into padded model inputs."""

import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, TensorDataset


def read_split(path, max_history):
    table = pq.read_table(path, columns=['history', 'target']).to_pydict()
    history = torch.zeros(len(table['target']), max_history, dtype=torch.long)
    for row, items in enumerate(table['history']):
        values = torch.tensor(items[-max_history:], dtype=torch.long)
        if values.numel():
            history[row, -values.numel():] = values
    return {'history': history, 'target': torch.tensor(table['target'], dtype=torch.long)}


def load_assets(path):
    assets = torch.load(path, map_location="cpu", weights_only=True)
    maps = assets["sid_maps"]
    if len(maps) != 3:
        raise ValueError("sid_maps must be ordered [behavioral, textual, graph]")
    n, slots = maps[0].shape
    if slots != 3 or n < 2:
        raise ValueError("Expected three-token SIDs and at least one real item")
    for table in maps:
        if table.dtype != torch.long or table.shape != (n, slots):
            raise ValueError("SID maps must be aligned int64 [items + 1, 3] tensors")
        if table[0].any() or (table[1:] <= 0).any():
            raise ValueError("Item 0 is padding; every real item needs three positive SID tokens")
        if torch.unique(table[1:], dim=0).size(0) != n - 1:
            raise ValueError("SID tuples must be unique within each view")
    for name in ("graph_embeddings", "text_embeddings"):
        table = assets[name]
        if table.ndim != 2 or table.size(0) != n or table.size(1) == 0:
            raise ValueError(f"{name} must align with the SID item rows")
        if not torch.isfinite(table).all() or table[0].any():
            raise ValueError(f"{name} must be finite with a zero padding row")
        assets[name] = table.float()
    return assets


def history_loader(path, batch_size, max_history, num_items, shuffle=False):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    history, targets = payload["history"], payload["target"]
    if history.dtype != torch.long or targets.dtype != torch.long:
        raise ValueError("history and target must be int64 tensors")
    if history.ndim != 2 or targets.shape != (history.size(0),) or not targets.numel():
        raise ValueError("Expected non-empty history [N,L] and target [N]")
    if history.size(1) != max_history:
        raise ValueError("History width must match max_history (left-pad with zero)")
    if history.min() < 0 or history.max() >= num_items or targets.min() <= 0 or targets.max() >= num_items:
        raise ValueError("Item ID outside the prepared catalog")
    return DataLoader(TensorDataset(history, targets), batch_size=batch_size,
                      shuffle=shuffle, num_workers=0)
