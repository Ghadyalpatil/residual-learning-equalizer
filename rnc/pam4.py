"""PAM4 helpers: levels, Gray mapping, slicer, BER/SER.

Levels are {-3,-1,+1,+3}. Gray map: bits 00,01,11,10 -> -3,-1,+1,+3.
"""
import numpy as np

LEVELS = np.array([-3.0, -1.0, 1.0, 3.0])
GRAY_BITS = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])  # row = level index


def random_symbols(n: int, rng: np.random.Generator) -> np.ndarray:
    """n symbol indices in {0,1,2,3}."""
    return rng.integers(0, 4, size=n)


def idx_to_level(idx: np.ndarray) -> np.ndarray:
    return LEVELS[idx]


def slice_pam4(y: np.ndarray) -> np.ndarray:
    """Hard decision to the nearest level index."""
    return np.clip(np.floor((y + 4.0) / 2.0), 0, 3).astype(int)


def idx_to_bits(idx: np.ndarray) -> np.ndarray:
    return GRAY_BITS[idx].reshape(-1)


def ser(idx_tx: np.ndarray, idx_rx: np.ndarray) -> float:
    return float(np.mean(idx_tx != idx_rx))


def ber(idx_tx: np.ndarray, idx_rx: np.ndarray) -> float:
    """Bit error rate with Gray coding."""
    return float(np.mean(idx_to_bits(idx_tx) != idx_to_bits(idx_rx)))
