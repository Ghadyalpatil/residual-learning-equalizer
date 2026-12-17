"""Seeding, device choice and project paths."""
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data"


def seed_everything(seed: int) -> None:
    """Fix all random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str = "cpu") -> torch.device:
    """'cpu', 'cuda' or 'auto'. Falls back to CPU with a warning if CUDA is missing."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        print("warning: CUDA not available, using CPU")
        name = "cpu"
    return torch.device(name)
