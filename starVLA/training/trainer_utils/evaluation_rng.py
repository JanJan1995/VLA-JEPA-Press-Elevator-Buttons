"""Repeatable evaluation without consuming the training RNG streams."""
from contextlib import contextmanager
import random

import numpy as np
import torch

from .resumable_data import preserve_model_rng


@contextmanager
def isolated_evaluation(model, loader, seed):
    """Fix eval RNG/order and restore each module's original mode, even on failure.

    The loader must use deterministic data transforms, as in the current v3
    dataset. Resetting its epoch does not checkpoint stochastic worker state.
    CUDA is seeded/restored only when already initialized; CPU tests do not
    initialize CUDA or queue seeds for a future CUDA initialization.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
        raise ValueError("Evaluation seed must be an integer in [0, 2**64)")
    modes = [(module, module.training) for module in model.modules()]
    with preserve_model_rng():
        try:
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.random.default_generator.manual_seed(seed)
            if torch.cuda.is_initialized():
                torch.cuda.manual_seed_all(seed)
            if callable(getattr(loader, "set_epoch", None)):
                loader.set_epoch(0)
            model.eval()
            yield
        finally:
            # Restore heterogeneous modes too (e.g. a frozen encoder kept eval
            # while the enclosing model is training). No recursive overwrite.
            for module, training in modes:
                module.training = training
