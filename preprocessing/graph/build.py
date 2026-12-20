"""Build an IUF-weighted, mutually top-k pruned directed training graph."""

from collections import defaultdict
import json
import math


def build_graph(sequences, num_items, topk=100, reverse_window=5):
    edges = defaultdict(float)
    for sequence in sequences:
        sequence = list(dict.fromkeys(int(item) for item in sequence if int(item) > 0))
        if len(sequence) < 2:
            continue
        weight = 1 / math.log1p(len(sequence))
        for i, source in enumerate(sequence):
            for j in range(i + 1, len(sequence)):
                target = sequence[j]
                if source == target:
                    continue
                edges[source, target] += weight
                if j - i <= reverse_window:
                    edges[target, source] += weight
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for (source, target), weight in edges.items():
        outgoing[source].append((target, weight))
        incoming[target].append((source, weight))
    keep_out = {(s, t) for s, neighbors in outgoing.items()
                for t, _ in sorted(neighbors, key=lambda x: (-x[1], x[0]))[:topk]}
    keep_in = {(s, t) for t, neighbors in incoming.items()
               for s, _ in sorted(neighbors, key=lambda x: (-x[1], x[0]))[:topk]}
    neighbors, weights = [[] for _ in range(num_items + 1)], [[] for _ in range(num_items + 1)]
    for source, target in sorted(keep_out & keep_in):
        neighbors[source].append(target)
        weights[source].append(edges[source, target])
    return neighbors, weights


def training_sequences(data):
    with (data / 'train_sequences.jsonl').open() as handle:
        for line in handle:
            yield json.loads(line)['items']
