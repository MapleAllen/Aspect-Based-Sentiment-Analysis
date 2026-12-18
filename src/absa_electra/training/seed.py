"""Random seed and GPU memory cleanup helpers."""

from __future__ import annotations

import gc
import random


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, PyTorch, and Hugging Face Transformers for reproducibility."""
    import numpy as np
    import torch
    from transformers import set_seed as hf_set_seed

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    hf_set_seed(seed)


def cleanup_gpu() -> None:
    """Release cached PyTorch CUDA memory between runs."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
