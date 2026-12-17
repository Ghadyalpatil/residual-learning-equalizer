"""Reference solutions. Try each exercise for at least 20 minutes before opening this file."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# ---- ex1
_GRAY = torch.tensor([[0, 0], [0, 1], [1, 1], [1, 0]])


def gray_bit_errors(a, b):
    return int((_GRAY[a] != _GRAY[b]).sum())


def fir_manual(x, h):
    y = np.zeros(len(x))
    for n in range(len(x)):
        for k in range(len(h)):
            if n - k >= 0:
                y[n] += h[k] * x[n - k]
    return y


def sliding_windows(x, W):
    return torch.stack([x[i:i + W] for i in range(len(x) - W + 1)])


def dfe_1d(f, d):
    levels = [-3, -1, 1, 3]
    hist = [0.0] * len(d)
    out = []
    for fn in f:
        y = fn - sum(di * hi for di, hi in zip(d, hist))
        lv = levels[min(max(int(math.floor((y + 4) / 2)), 0), 3)]
        out.append(lv)
        hist = [lv] + hist[:-1]
    return out


# ---- ex2
def params_formula(window, n_margin, width, depth):
    n_in = window + n_margin
    return (n_in * width + width) + depth * (width * width + width) + (width + 1)


def macs_formula(window, n_margin, width, depth):
    return (window + n_margin) * width + depth * width * width + width


def margin_scalar(y):
    t = min((-2.0, 0.0, 2.0), key=lambda t: abs(y - t))
    return max(-1.0, min(1.0, y - t))


def forward_manual(model, x):
    xs = torch.cat([x[..., :9] / 3.0, x[..., 9:]], dim=-1)
    h = F.hardtanh(model.inp(xs))
    for blk in model.blocks:
        h = h + F.hardtanh(blk(h))
    return model.out(h).squeeze(-1)


# ---- ex3
def quant_step(bits, lim):
    return lim / 2 ** (bits - 1)


def weight_lim(max_abs):
    return 2.0 ** math.ceil(math.log2(max(max_abs, 1e-8)))


def fake_quant(x, bits, lim):
    step = lim / 2 ** (bits - 1)
    q = torch.clamp(torch.round(x / step), -2 ** (bits - 1), 2 ** (bits - 1) - 1) * step
    return x + (q - x).detach()


# ---- ex4
_H = np.array([0.1, 1.0, 0.4, 0.2, 0.1])
_LEVELS = np.array([-3.0, -1.0, 1.0, 3.0])


def make_rx(symbols, snr_db, rng):
    N = len(symbols)
    r = np.zeros(N)
    for k, hk in enumerate(_H):
        shift = 1 - k                      # r[n] += hk * s[n + CURSOR - k]
        idx = np.arange(N) + shift
        ok = (idx >= 0) & (idx < N)
        r[ok] += hk * symbols[idx[ok]]
    sigma = np.sqrt(np.mean(r ** 2) / 10 ** (snr_db / 10))
    return r + sigma * rng.standard_normal(N)


def _shifted(r, taps, pre):
    N = len(r)
    cols = []
    for i in range(taps):
        idx = np.arange(N) + pre - i
        col = np.zeros(N)
        ok = (idx >= 0) & (idx < N)
        col[ok] = r[idx[ok]]
        cols.append(col)
    return np.stack(cols, axis=1)


def apply_ffe(r, w, pre):
    return _shifted(r, len(w), pre) @ w


def fit_ffe(r, s, taps, pre):
    return np.linalg.lstsq(_shifted(r, taps, pre), s, rcond=None)[0]


def ser(s, y):
    idx = np.clip(np.floor((y + 4) / 2), 0, 3).astype(int)
    return float(np.mean(_LEVELS[idx] != s))


class TinyRes(nn.Module):
    def __init__(self, n_in, width=16):
        super().__init__()
        self.inp, self.blk, self.out = nn.Linear(n_in, width), nn.Linear(width, width), nn.Linear(width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h = F.hardtanh(self.inp(x))
        h = h + F.hardtanh(self.blk(h))
        return self.out(h).squeeze(-1)


def train_toy(model, x, target, steps=300, lr=1e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = ((model(x) - target) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses
