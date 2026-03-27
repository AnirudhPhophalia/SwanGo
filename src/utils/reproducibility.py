"""
Reproducibility utilities – seed everything and optionally force deterministic ops.
"""

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """
    Set the random seed for ``random``, ``numpy``, and ``torch`` (CPU + CUDA).

    Parameters
    ----------
    seed : int
        Random seed value.
    deterministic : bool
        If *True*, enable PyTorch deterministic algorithms and disable CuDNN
        benchmark.  This may slow training but improves reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass  # older PyTorch versions may not support this
