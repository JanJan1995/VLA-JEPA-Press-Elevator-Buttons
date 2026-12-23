"""Strict epoch/cursor recovery for deterministic, Accelerate-sharded data.

The dataset must have deterministic item decoding/transforms. Worker RNG state
is not checkpointed; stochastic augmentation requires a different contract.
"""
from contextlib import contextmanager
from copy import deepcopy
import random

import numpy as np
import torch
from accelerate import skip_first_batches
from accelerate.data_loader import BatchSamplerShard, DataLoaderShard, SeedableRandomSampler
from torch.utils.data import DistributedSampler, IterableDataset


@contextmanager
def preserve_model_rng():
    """Isolate data iteration, including lazy first-next initialization, from RNG."""
    python_state = random.getstate()
    numpy_state = deepcopy(np.random.get_state())
    cpu_state = torch.get_rng_state().clone()
    # Do not initialize CUDA in a CPU process merely to preserve its RNG.
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def _sampler_nodes(root):
    seen, pending = set(), [root]
    while pending:
        node = pending.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        pending.extend(getattr(node, name, None) for name in ("batch_sampler", "sampler"))


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


class ResumableDataIterator:
    """Consume an endless sequence of epochs, with a strict serializable cursor.

    Save state only after every returned batch has completed its optimizer/GA
    window. Prefetched but not yet returned batches do not advance this cursor.
    ``load_state_dict`` must precede ``initialize``/``next``. A missing state is
    deliberately rejected: legacy checkpoints cannot claim strict data resume.
    """
    SCHEMA_VERSION = 1

    def __init__(self, loader, *, world_size, gradient_accumulation_steps,
                 per_device_batch_size, data_seed, deterministic_dataset=True):
        if deterministic_dataset is not True:
            raise ValueError("Strict cursor resume requires a deterministic dataset")
        if not isinstance(loader, DataLoaderShard) or isinstance(loader.dataset, IterableDataset):
            raise ValueError("Expected an Accelerate prepared map-style DataLoaderShard")
        nodes = list(_sampler_nodes(loader.batch_sampler))
        if any(isinstance(node, DistributedSampler) for node in nodes):
            raise ValueError("Repeated sharding is incompatible with strict data resume")
        seedable = [node for node in nodes if isinstance(node, SeedableRandomSampler)]
        if len(seedable) != 1:
            raise ValueError("Strict data resume requires exactly one SeedableRandomSampler")
        if seedable[0].initial_seed != data_seed:
            raise ValueError("Prepared sampler data seed differs from the resume contract")
        shards = [node for node in nodes if isinstance(node, BatchSamplerShard)]
        if len(shards) > 1 or (shards and shards[0].split_batches):
            raise ValueError("Strict data resume requires a single nonsplit batch sharding layer")
        actual_world_size = shards[0].num_processes if shards else 1
        if actual_world_size != world_size:
            raise ValueError("Prepared loader world_size differs from the resume contract")
        actual_batch_size = next((node.batch_size for node in nodes if getattr(node, "batch_size", None) is not None), None)
        if actual_batch_size != per_device_batch_size:
            raise ValueError("Prepared loader batch size differs from the resume contract")
        self.loader = loader
        self.contract = {
            "world_size": _integer(world_size, "world_size", 1),
            "gradient_accumulation_steps": _integer(gradient_accumulation_steps, "gradient_accumulation_steps", 1),
            "per_device_batch_size": _integer(per_device_batch_size, "per_device_batch_size", 1),
            "data_seed": _integer(data_seed, "data_seed"),
            "loader_length": _integer(len(loader), "loader_length", 1),
            "dataset_length": _integer(len(loader.dataset), "dataset_length", 1),
        }
        self.epoch = 0
        self.batches_consumed_in_epoch = 0
        self.total_batches_consumed = 0
        self._iterator = None
        self._active_loader = None

    def state_dict(self):
        return {
            "schema_version": self.SCHEMA_VERSION,
            "contract": dict(self.contract),
            "epoch": self.epoch,
            "batches_consumed_in_epoch": self.batches_consumed_in_epoch,
            "total_batches_consumed": self.total_batches_consumed,
        }

    def load_state_dict(self, state):
        if self._iterator is not None:
            raise RuntimeError("Load data cursor before initializing its iterator")
        if (not isinstance(state, dict) or type(state.get("schema_version")) is not int
                or state["schema_version"] != self.SCHEMA_VERSION):
            raise ValueError("Strict resume requires a supported saved data cursor; legacy checkpoint rejected")
        contract = state.get("contract")
        if not isinstance(contract, dict) or set(contract) != set(self.contract):
            raise ValueError("Saved data cursor has an incomplete loader contract")
        for name, expected in self.contract.items():
            value = _integer(contract[name], name, 0 if name == "data_seed" else 1)
            if value != expected:
                raise ValueError(f"Data resume contract mismatch for {name}: saved={value}, current={expected}")
        epoch = _integer(state.get("epoch"), "epoch")
        cursor = _integer(state.get("batches_consumed_in_epoch"), "batches_consumed_in_epoch")
        total = _integer(state.get("total_batches_consumed"), "total_batches_consumed")
        if cursor > self.contract["loader_length"]:
            raise ValueError("Saved data cursor exceeds the prepared loader length")
        if total != epoch * self.contract["loader_length"] + cursor:
            raise ValueError("Saved total microbatches disagree with epoch/cursor")
        self.epoch, self.batches_consumed_in_epoch = epoch, cursor
        self.total_batches_consumed = total

    def initialize(self):
        if self._iterator is None:
            with preserve_model_rng():
                self.loader.set_epoch(self.epoch)
                self._active_loader = (
                    skip_first_batches(self.loader, self.batches_consumed_in_epoch)
                    if self.batches_consumed_in_epoch else self.loader
                )
                self._active_loader.set_epoch(self.epoch)
                self._iterator = iter(self._active_loader)
        return self

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            self.initialize()
            try:
                # DataLoaderShard.__iter__ is lazy: worker/base-seed creation
                # happens on the first next(), not necessarily at iter(loader).
                with preserve_model_rng():
                    batch = next(self._iterator)
            except StopIteration:
                if self.batches_consumed_in_epoch != self.contract["loader_length"]:
                    raise RuntimeError("Prepared loader exhausted before its declared length")
                self.epoch += 1
                self.batches_consumed_in_epoch = 0
                self._iterator = None
                self._active_loader = None
                continue
            if self.batches_consumed_in_epoch >= self.contract["loader_length"]:
                raise RuntimeError("Prepared loader yielded more than its declared length")
            self.batches_consumed_in_epoch += 1
            self.total_batches_consumed += 1
            return batch
