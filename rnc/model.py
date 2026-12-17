"""Residual Neural Corrector (RNC): a tiny feed-forward net that predicts a correction for the FFE/DFE output.

What you learn here (PyTorch lessons 4-5):
  * nn.Module: a class that owns learnable tensors (nn.Parameter) and defines forward().
  * nn.Linear(in, out): y = x @ W.T + b, applied to the LAST dimension, so (B, T, in) -> (B, T, out).
  * Skip connection: h = h + f(h). The block only learns a *change* to h, which trains easily and in
    hardware is just an adder next to a small MAC array.
  * Hardtanh = clip(x, -1, 1): piecewise linear, so RTL needs only a comparator, no lookup table.

Data flow (W = past + 1 + future window of baseline outputs y):
  x (B, T, W) --Linear--> (B, T, width) --hardtanh--> [h = h + hardtanh(Linear(h))] x depth --Linear--> (B, T, 1)
  delta[n] = output.   Final decision = slice(y[n] + delta[n]).
The output layer starts at zero, so before training the RNC does exactly nothing (delta = 0 -> pure FFE/DFE).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelCfg

# --- Quantization (PyTorch lesson 10) -------------------------------------------------------------------------
# Fake quantization: values stay float tensors but are snapped to the integer grid the hardware would use.
# round() has zero gradient almost everywhere, so training would stall. The straight-through estimator (STE)
# fixes that: forward = quantized value, backward = gradient of the identity ("pretend round() was not there").
# Trick:  x + (q - x).detach()  -> value is q, gradient flows to x as if q = x.
def fake_quant(x: torch.Tensor, bits: int, lim: float) -> torch.Tensor:
    """Signed uniform quantizer on [-lim, lim): step = lim / 2^(bits-1), integer codes in [-2^(b-1), 2^(b-1)-1]."""
    step = lim / 2 ** (bits - 1)
    q = torch.clamp(torch.round(x / step), -2 ** (bits - 1), 2 ** (bits - 1) - 1) * step
    return x + (q - x).detach()


def pow2_lim(w: torch.Tensor) -> float:
    """Smallest power of two >= max|w|, so the weight step is a power of two (a shift in hardware)."""
    return 2.0 ** math.ceil(math.log2(max(float(w.detach().abs().max()), 1e-8)))


Y_SCALE = 3.0  # inputs are divided by 3 so PAM4 levels land in [-1, 1]; delta is still in level units


class ResidualCorrector(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg
        self.window = cfg.past + 1 + cfg.future
        self.n_in = self.window + cfg.n_margin                             # y window + margin features
        self.inp = nn.Linear(self.n_in, cfg.width)                       # weight (width, W), bias (width,)
        self.blocks = nn.ModuleList([nn.Linear(cfg.width, cfg.width) for _ in range(cfg.depth)])
        self.out = nn.Linear(cfg.width, 1)                                 # weight (1, width)
        nn.init.zeros_(self.out.weight)                                    # start as "do nothing"
        nn.init.zeros_(self.out.bias)
        self.act = {"hardtanh": nn.Hardtanh(), "relu": nn.ReLU()}[cfg.act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, W + n_margin) -> delta: (B, T). Columns [:W] are y (scaled), the rest are margins (already +-1)."""
        W = self.window
        x = torch.cat([x[..., :W] / Y_SCALE, x[..., W:]], dim=-1)   # (B, T, n_in): only y needs scaling
        bw, ba = self.cfg.bits_w, self.cfg.bits_a

        def lin(layer: nn.Linear, h: torch.Tensor) -> torch.Tensor:
            """Linear layer; weights/bias fake-quantized when bits_w > 0. Accumulation stays wide (float32)."""
            if bw == 0:
                return layer(h)
            lim = pow2_lim(layer.weight)
            return F.linear(h, fake_quant(layer.weight, bw, lim), fake_quant(layer.bias, bw, lim))

        def qa(h: torch.Tensor, lim: float) -> torch.Tensor:
            """Activation fake-quant on the fixed range [-lim, lim) (no-op in float mode)."""
            return h if ba == 0 else fake_quant(h, ba, lim)

        x = qa(x, 2.0)                                              # input range: y/3 within +-1.33, margins +-1
        h = qa(self.act(lin(self.inp, x)), 1.0)                     # (B, T, width), hardtanh output in [-1, 1]
        for blk in self.blocks:
            h = qa(h + qa(self.act(lin(blk, h)), 1.0), 2.0)         # residual add can reach +-2, (B, T, width)
        return qa(lin(self.out, h), 2.0).squeeze(-1)                # delta in level units, (B, T, 1) -> (B, T)


def count_params(model: nn.Module) -> int:
    """Number of learnable scalars (weights + biases)."""
    return sum(p.numel() for p in model.parameters())


def count_macs(model: ResidualCorrector) -> int:
    """Multiplies per output symbol (weights only, biases are adds). Compare: NeuralEQ uses 2,080."""
    return sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))


def make_windows(y: torch.Tensor, past: int, future: int, start: int, length: int) -> torch.Tensor:
    """Sliding windows of y around each time n in [start, start+length).

    y: (B, Tt) -> (B, length, past+1+future); column 0 = y[n-past], last column = y[n+future].
    unfold(dim, size, step) makes all windows as a view, so no copy is made.
    """
    seg = y[:, start - past: start + length + future]          # (B, length + past + future)
    return seg.unfold(1, past + 1 + future, 1)                 # (B, length, W)


THRESHOLDS = torch.tensor([-2.0, 0.0, 2.0])  # PAM4 decision thresholds


def margin_feature(y: torch.Tensor) -> torch.Tensor:
    """Signed distance from y to its nearest decision threshold, clipped to [-1, 1]. Same shape as y.

    Small |m| = the slicer decision was shaky (likely wrong); sign = which side of the threshold y fell on,
    i.e. which way a wrong decision would have pushed the DFE feedback."""
    thr = THRESHOLDS.to(y.dtype).to(y.device)
    diff = y.unsqueeze(-1) - thr                                  # (..., 3) distance to each threshold
    nearest = diff.abs().argmin(dim=-1, keepdim=True)             # (..., 1) index of the closest threshold
    return diff.gather(-1, nearest).squeeze(-1).clamp(-1.0, 1.0)  # (...,)


def make_inputs(y: torch.Tensor, cfg: ModelCfg, start: int, length: int) -> torch.Tensor:
    """NN input for times n in [start, start+length): (B, length, past+1+future + n_margin)."""
    win = make_windows(y, cfg.past, cfg.future, start, length)   # (B, length, W)
    if cfg.n_margin == 0:
        return win
    m = margin_feature(y)                                         # (B, Tt)
    feats = [m[:, start - k: start - k + length] for k in range(1, cfg.n_margin + 1)]   # each (B, length)
    return torch.cat([win, torch.stack(feats, dim=-1)], dim=-1)  # (B, length, W + n_margin)


def set_quant(model: ResidualCorrector, bits_w: int, bits_a: int) -> None:
    """Switch an existing model between float (0, 0) and fake-quantized inference/training."""
    model.cfg.bits_w, model.cfg.bits_a = bits_w, bits_a
