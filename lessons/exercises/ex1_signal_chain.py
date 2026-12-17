"""Day 1 exercises: the signal chain (PAM4, FIR, windows, DFE).  Budget: about 2.5 h of the 8 h day.

Run:  .venv\\Scripts\\python lessons\\exercises\\ex1_signal_chain.py
Fill in each function (replace `raise NotImplementedError`). PASS = your code matches the project's code.
Do not open solutions.py until you have tried for 20 minutes per exercise.
"""
import math
import os

import numpy as np
import torch

from _check import run


# E1.1  Gray-coded bit errors. PAM4 index 0..3 -> bits 00,01,11,10. Count differing bits between two index tensors.
# Do NOT copy rnc/eval.py. Hint: a 4x2 lookup table and (table[a] != table[b]).sum() works.
def gray_bit_errors(a: torch.Tensor, b: torch.Tensor) -> int:
    raise NotImplementedError("E1.1")


# E1.2  An FIR filter by explicit loops: y[n] = sum_k h[k] * x[n-k], with x[m] = 0 for m < 0. Same length as x.
# This is exactly what F.conv1d does in channels.py (after flipping h).
def fir_manual(x, h):
    raise NotImplementedError("E1.2")


# E1.3  Sliding windows without unfold: x of shape (T,) -> (T-W+1, W), row i = x[i:i+W].
def sliding_windows(x: torch.Tensor, W: int) -> torch.Tensor:
    raise NotImplementedError("E1.3")


# E1.4  A DFE on one stream. f = list of soft FFE outputs, d = feedback taps [d1, d2, ...].
#   y[n] = f[n] - sum_j d[j-1] * level_decided[n-j]     (decided levels start at 0 before the first symbol)
#   level_decided[n] = nearest of -3,-1,1,3 to y[n]  (thresholds at -2, 0, 2)
# Return the list of decided levels. Trace the 4-symbol example in check_dfe_by_hand on paper FIRST.
def dfe_1d(f, d):
    raise NotImplementedError("E1.4")


# ---------------------------------------------------------------- checks (do not edit below)
if os.environ.get("RNC_SOLUTIONS"):
    from solutions import dfe_1d, fir_manual, gray_bit_errors, sliding_windows  # noqa: F811


def check_gray():
    from rnc.eval import bit_errors
    g = torch.Generator().manual_seed(0)
    a, b = torch.randint(0, 4, (2, 5000), generator=g)
    assert gray_bit_errors(a, b) == bit_errors(a, b), "differs from rnc.eval.bit_errors"
    assert gray_bit_errors(torch.tensor([1]), torch.tensor([2])) == 1, "adjacent levels must differ by 1 bit"
    assert gray_bit_errors(torch.tensor([0]), torch.tensor([3])) == 1, "levels -3 and +3 differ by 1 bit in this map (00 vs 10)"


def check_fir():
    rng = np.random.default_rng(0)
    x, h = rng.standard_normal(50), rng.standard_normal(6)
    assert np.allclose(fir_manual(x, h), np.convolve(x, h)[:50]), "differs from np.convolve(x,h)[:len(x)]"


def check_windows():
    x = torch.arange(10.0)
    got = sliding_windows(x, 4)
    assert got.shape == (7, 4), f"shape {tuple(got.shape)}, expected (7, 4)"
    assert torch.equal(got, x.unfold(0, 4, 1)), "differs from x.unfold(0, 4, 1)"


def check_dfe_by_hand():
    out = dfe_1d([3.2, 0.6, 2.9, -0.4], [0.5])
    # n0: 3.2 -> 3 | n1: 0.6-0.5*3=-0.9 -> -1 | n2: 2.9-0.5*(-1)=3.4 -> 3 | n3: -0.4-0.5*3=-1.9 -> -1
    assert list(out) == [3, -1, 3, -1], f"got {list(out)}, expected [3, -1, 3, -1]"


def check_dfe_vs_project():
    from rnc.baselines import run_ffe_dfe
    from rnc.channels import PAM4_LEVELS
    from rnc.config import FfeDfeCfg
    cfg = FfeDfeCfg()
    g = torch.Generator().manual_seed(1)
    r = torch.randn(1, 300, generator=g, dtype=torch.float64) * 2.0
    w = torch.zeros(cfg.ffe_taps, dtype=torch.float64)
    w[cfg.ffe_pre] = 1.0                    # one-hot FFE: f[n] = r[n], so only the DFE is tested
    d = torch.tensor([0.5, 0.2, 0.1, 0.05, 0.02], dtype=torch.float64)
    _, dec = run_ffe_dfe(r, w, d, cfg)
    want = PAM4_LEVELS[dec[0]].tolist()
    got = list(dfe_1d(r[0].tolist(), d.tolist()))
    assert got == want, "differs from rnc.baselines.run_ffe_dfe at first mismatch index " + str(
        next(i for i, (p, q) in enumerate(zip(got, want)) if p != q))


def observe_ffe_taps():
    """E1.5 (observe, no code): how do the FFE/DFE taps change with channel loss? Answer the questions below in a notes file."""
    from rnc.baselines import fit_ffe_dfe
    from rnc.channels import Channel
    from rnc.config import ChannelCfg, FfeDfeCfg
    for loss in (7, 21):
        ch = Channel(ChannelCfg(loss_db=loss))
        w, d = fit_ffe_dfe(ch, FfeDfeCfg(), 22.0)
        print(f"  loss {loss:2d} dB: h[10:16]={np.round(ch.h[10:16].numpy(), 2)}  largest FFE tap index={int(w.abs().argmax())} "
              f"value={w.abs().max():.2f}  DFE d={np.round(d.numpy(), 2)}")
    print("  Q1: why is the largest FFE tap near index 8 (= ffe_pre)?  Q2: why do the DFE taps grow with loss?")
    print("  Q3: if DFE d1 = 1.1 and the previous decision was wrong by one level (2 units), by how much is y[n] shifted?")


if __name__ == "__main__":
    for name, fn in [("E1.1 gray_bit_errors", check_gray), ("E1.2 fir_manual", check_fir),
                     ("E1.3 sliding_windows", check_windows), ("E1.4a dfe_1d by hand", check_dfe_by_hand),
                     ("E1.4b dfe_1d vs project", check_dfe_vs_project)]:
        run(name, fn)
    print("E1.5 observe")
    observe_ffe_taps()
