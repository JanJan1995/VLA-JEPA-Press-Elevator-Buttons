"""CPU-only sampler forecasts, never evidence of actually consumed training data."""
from copy import deepcopy
from itertools import combinations
import operator
import random

import numpy as np
import torch


def _sampler_nodes(root):
    seen = set()

    def visit(node, path):
        if node is None or id(node) in seen:
            return
        seen.add(id(node))
        yield path, node
        for name in ("batch_sampler", "sampler"):
            yield from visit(getattr(node, name, None), f"{path}.{name}")

    return list(visit(root, "batch_sampler"))


def _describe_sampler(nodes):
    chain = []
    for path, node in nodes:
        row = {"path": path, "type": f"{type(node).__module__}.{type(node).__qualname__}"}
        for name in ("batch_size", "drop_last", "num_processes", "process_index",
                     "split_batches", "even_batches", "num_replicas", "rank",
                     "shuffle", "seed", "epoch"):
            value = getattr(node, name, None)
            if isinstance(value, (str, int, float, bool)):
                row[name] = value
        chain.append(row)
    return chain


def _numpy_state_equal(left, right):
    return (left[0] == right[0] and np.array_equal(left[1], right[1])
            and left[2:] == right[2:])


def forecast_sampler(loader):
    """Forecast the next complete sampler epoch without consuming the loader.

    Call before creating the training iterator. Indices identify dataset/Mixture
    entries, not episode/frame IDs. This is not the remainder of a live iterator.
    Deepcopy retains dataset references to avoid copying video data/caches, but
    copies sampler-owned generators/counters. CPU Torch, NumPy and Python RNGs
    are restored even on failure. No CUDA operations or collectives are used.
    """
    torch_state = torch.get_rng_state().clone()
    numpy_state = deepcopy(np.random.get_state())
    python_state = random.getstate()
    try:
        dataset_size = len(loader.dataset)
        source_nodes = _sampler_nodes(loader.batch_sampler)
        memo = {id(loader.dataset): loader.dataset}
        for _, node in source_nodes:
            for name in ("dataset", "data_source"):
                source = getattr(node, name, None)
                if source is not None:
                    memo[id(source)] = source
        sampler = deepcopy(loader.batch_sampler, memo)
        nodes = _sampler_nodes(sampler)
        # DataLoaderShard calls set_epoch(iteration) before opening its iterator.
        epoch = getattr(loader, "iteration", None)
        if epoch is not None:
            for _, node in nodes:
                setter = getattr(node, "set_epoch", None)
                if callable(setter):
                    setter(int(epoch))
        chain = _describe_sampler(nodes)
        indices = []
        prepared_batches = 0
        for batch in sampler:
            prepared_batches += 1
            for value in batch:
                index = operator.index(value)
                if not 0 <= index < dataset_size:
                    raise ValueError(f"Sampler index {index} is outside dataset size {dataset_size}")
                indices.append(index)
        result = {
            "kind": "sampler_forecast_not_observed_training",
            "dataset_size": dataset_size, "prepared_batches": prepared_batches,
            "epoch": int(epoch) if epoch is not None else None,
            "sampler_chain": chain, "indices": indices,
        }
    finally:
        torch.set_rng_state(torch_state)
        np.random.set_state(numpy_state)
        random.setstate(python_state)
    result["rng_unchanged"] = (
        torch.equal(torch_state, torch.get_rng_state())
        and _numpy_state_equal(numpy_state, np.random.get_state())
        and python_state == random.getstate()
    )
    return result


def summarize_rank_indices(rank_forecasts):
    """Summarize forecasts in rank order without retaining large index lists.

    Duplicates include within/between-rank repeats. Intersection is the all-rank
    intersection size (zero for one rank); pairwise counts expose partial overlap.
    Coverage is a fraction in [0,1], with 1 for an empty dataset.
    """
    if not rank_forecasts:
        raise ValueError("At least one rank forecast is required")
    dataset_size = operator.index(rank_forecasts[0]["dataset_size"])
    if dataset_size < 0:
        raise ValueError("Dataset size cannot be negative")
    ranks, index_sets = [], []
    for rank, forecast in enumerate(rank_forecasts):
        if forecast["dataset_size"] != dataset_size:
            raise ValueError("Rank forecasts must describe the same dataset size")
        indices = [operator.index(index) for index in forecast["indices"]]
        if any(index < 0 or index >= dataset_size for index in indices):
            raise ValueError("Rank forecast contains an out-of-range dataset index")
        unique = set(indices)
        index_sets.append(unique)
        ranks.append({
            "rank": rank, "processed": len(indices), "unique": len(unique),
            "duplicates": len(indices) - len(unique),
            "prepared_batches": forecast["prepared_batches"],
            "epoch": forecast.get("epoch"),
            "sampler_chain": forecast.get("sampler_chain", []),
            "rng_unchanged": bool(forecast["rng_unchanged"]),
        })
    union = set().union(*index_sets)
    total = sum(row["processed"] for row in ranks)
    return {
        "kind": "sampler_forecast_not_observed_training",
        "dataset_size": dataset_size, "world_size": len(ranks),
        "total_processed": total, "unique": len(union),
        "missing": dataset_size - len(union), "duplicates": total - len(union),
        "intersection": len(set.intersection(*index_sets)) if len(ranks) > 1 else 0,
        "cross_rank_duplicates": sum(map(len, index_sets)) - len(union),
        "pairwise_intersections": [
            {"ranks": [a, b], "count": len(index_sets[a] & index_sets[b])}
            for a, b in combinations(range(len(ranks)), 2)
        ],
        "coverage": len(union) / dataset_size if dataset_size else 1.0,
        "rng_unchanged": all(row["rng_unchanged"] for row in ranks),
        "ranks": ranks,
    }
