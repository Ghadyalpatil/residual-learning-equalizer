"""Day 3 capstone: rebuild a miniature RNC pipeline yourself, from memory. Budget: about 2 h.

Close lessons/00 and the rnc/ files while you do this. Only NumPy and PyTorch.
Run:  .venv\\Scripts\\python lessons\\exercises\\ex4_rebuild.py
"""
import os

import numpy as np
import torch
from torch import nn

from _check import run

H = np.array([0.1, 1.0, 0.4, 0.2, 0.1])   # symbol-rate channel, main cursor at index 1
CURSOR = 1
LEVELS = np.array([-3.0, -1.0, 1.0, 3.0])


# R1  Received samples aligned to the cursor. symbols: (N,) levels. r[n] = sum_k H[k]*s[n+CURSOR-k] + noise,
#     zero outside the stream. Noise std = sqrt(signal_power / 10**(snr_db/10)), signal_power = mean over noiseless r**2.
def make_rx(symbols: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    raise NotImplementedError("R1")


# R2  FFE output f[n] = sum_{i=0}^{taps-1} w[i] * r[n+pre-i]   (r is zero outside the stream)
def apply_ffe(r: np.ndarray, w: np.ndarray, pre: int) -> np.ndarray:
    raise NotImplementedError("R2")


# R3  Least-squares FFE taps: choose w to minimise sum (apply_ffe(r, w, pre) - s)**2.  Hint: build the matrix of shifted r.
def fit_ffe(r: np.ndarray, s: np.ndarray, taps: int, pre: int) -> np.ndarray:
    raise NotImplementedError("R3")


# R4  Symbol error rate of a slicer: nearest level to y vs the true levels s.
def ser(s: np.ndarray, y: np.ndarray) -> float:
    raise NotImplementedError("R4")


# R5  A tiny residual corrector: Linear(n_in -> width), hardtanh, one skip block h = h + hardtanh(Linear(h)),
#     Linear(width -> 1), with the OUTPUT layer initialised to zero. forward: (B, n_in) -> (B,)
class TinyRes(nn.Module):
    def __init__(self, n_in: int, width: int = 16):
        super().__init__()
        raise NotImplementedError("R5 __init__")

    def forward(self, x):
        raise NotImplementedError("R5 forward")


# R6  Training loop: Adam, MSE between model(x) and target, `steps` full-batch steps. Return the list of loss values.
def train_toy(model: nn.Module, x: torch.Tensor, target: torch.Tensor, steps: int = 300, lr: float = 1e-2) -> list:
    raise NotImplementedError("R6")


# ---------------------------------------------------------------- checks (do not edit below)
if os.environ.get("RNC_SOLUTIONS"):
    from solutions import TinyRes, apply_ffe, fit_ffe, make_rx, ser, train_toy  # noqa: F811


def check_rx():
    rng = np.random.default_rng(0)
    s = LEVELS[rng.integers(0, 4, 20000)]
    r = make_rx(s, 90.0, rng)                      # almost no noise
    assert r.shape == s.shape
    n = np.arange(4, 19990)
    want = sum(H[k] * s[n + CURSOR - k] for k in range(len(H)))
    assert np.allclose(r[n], want, atol=0.005), "noiseless part wrong (check alignment: r[n] holds the cursor of s[n])"
    noise_var = np.var(make_rx(s, 20.0, np.random.default_rng(1)) - make_rx(s, 200.0, np.random.default_rng(1)))
    snr = 10 * np.log10(np.mean(make_rx(s, 200.0, rng) ** 2) / noise_var)
    assert abs(snr - 20.0) < 1.0, f"measured SNR {snr:.1f} dB, expected about 20"


def check_ffe():
    rng = np.random.default_rng(0)
    r = rng.standard_normal(30)
    w = np.zeros(6)
    w[2] = 1.0
    assert np.allclose(apply_ffe(r, w, pre=2), r), "one-hot tap at index pre must reproduce r"
    w = np.array([0.0, 1.0, 0, 0, 0, 0])           # tap 1 = r[n+pre-1]
    got = apply_ffe(r, w, pre=2)
    assert np.allclose(got[:-1], r[1:]) and got[-1] == 0.0, "shift/edge handling wrong"


def check_pipeline():
    rng = np.random.default_rng(3)
    s = LEVELS[rng.integers(0, 4, 60000)]
    r = make_rx(s, 24.0, rng)
    w = fit_ffe(r[:30000], s[:30000], taps=12, pre=3)
    raw, eq = ser(s[30000:], r[30000:]), ser(s[30000:], apply_ffe(r, w, 3)[30000:])
    print(f"       raw slicer SER {raw:.4f}   FFE(12) SER {eq:.5f}")
    assert eq < 0.5 * raw and eq < 0.02, "FFE should clearly beat the raw slicer on this channel"


def check_net_and_training():
    torch.manual_seed(0)
    m = TinyRes(3)
    x = torch.randn(4096, 3)
    assert m(x).shape == (4096,) and float(m(x).abs().max().detach()) == 0.0, "output must be (B,) and exactly 0 before training"
    target = 0.5 * x[:, 1] + 0.3 * x[:, 0] * x[:, 2]
    losses = train_toy(m, x, target)
    assert losses[-1] < 0.5 * losses[0], f"loss only went {losses[0]:.3f} -> {losses[-1]:.3f}"
    assert float(m(x).abs().max().detach()) > 0, "model still outputs 0 after training"


if __name__ == "__main__":
    for name, fn in [("R1 make_rx", check_rx), ("R2 apply_ffe", check_ffe), ("R3/R4 fit_ffe + ser pipeline", check_pipeline),
                     ("R5/R6 TinyRes + training", check_net_and_training)]:
        run(name, fn)
