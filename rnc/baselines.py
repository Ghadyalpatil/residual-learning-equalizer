"""Baseline equalizer: MMSE FFE(24) + DFE(5). Produces the soft sample y[n] the NN will correct.

What you learn here (PyTorch lessons 1-2): `Tensor.unfold` turns a (B, T) stream into sliding windows
(B, T-W+1, W) without copying; a matrix-vector product with the FFE taps is then an FIR filter.
`torch.linalg.lstsq` solves the MMSE (least-squares) tap fit. No autograd is needed for these baselines,
so everything runs under torch.no_grad().

Signal flow for one stream (r is cursor-aligned, see channels.py):
  f[n] = sum_{i=0}^{ffe_taps-1} w[i] * r[n + pre - i]           FFE (pre = ffe_pre future taps)
  y[n] = f[n] - sum_{j=1}^{dfe_taps} d[j] * shat[n-j]            DFE feedback of the slicer's own decisions
  shat[n] = slice(y[n])                                          the baseline decision
The DFE loop uses its own decisions only; the NN sits after it and never enters the feedback loop.
"""
import torch

from .channels import Channel, PAM4_LEVELS
from .config import FfeDfeCfg


def slice_levels(y: torch.Tensor) -> torch.Tensor:
    """Nearest PAM4 level index of y. Any shape -> same shape, int64 in {0..3}."""
    return torch.clamp(torch.floor((y + 4.0) / 2.0), 0, 3).long()


def ffe_windows(r: torch.Tensor, cfg: FfeDfeCfg) -> torch.Tensor:
    """Sliding windows of r for the FFE. r: (B, Tt) -> (B, Tt, ffe_taps).

    Window n holds [r[n+pre], r[n+pre-1], ..., r[n+pre-ffe_taps+1]] (so column i multiplies w[i]).
    Positions outside the stream are zero; the guard region absorbs that edge effect.
    """
    taps, pre = cfg.ffe_taps, cfg.ffe_pre
    # pad `taps-1-pre` zeros left (oldest samples) and `pre` zeros right (future samples)
    rp = torch.nn.functional.pad(r, (taps - 1 - pre, pre))        # (B, Tt + taps - 1)
    win = rp.unfold(dimension=1, size=taps, step=1)               # (B, Tt, taps), oldest -> newest
    return win.flip(-1)                                           # (B, Tt, taps), newest first = index i


def fit_ffe_dfe(ch: Channel, cfg: FfeDfeCfg, snr_db: float, seed: int = 0,
                B: int = 64, T: int = 2000, guard: int = 48):
    """MMSE fit of FFE taps w (ffe_taps,) and DFE taps d (dfe_taps,) with ideal (true-symbol) feedback."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        idx, s, r = ch.make_stream(B, T, snr_db, gen, guard)
        X_ffe = ffe_windows(r, cfg)                               # (B, Tt, taps)
        # past true symbols s[n-1..n-dfe]: shift s right by j
        past = torch.stack([torch.nn.functional.pad(s, (j, 0))[:, :s.shape[1]]
                            for j in range(1, cfg.dfe_taps + 1)], dim=-1)   # (B, Tt, dfe)
        X = torch.cat([X_ffe, -past], dim=-1)                     # (B, Tt, taps+dfe); minus sign: y = f - d.s
        sl = slice(guard, s.shape[1] - guard)
        A = X[:, sl].reshape(-1, X.shape[-1])                     # (B*T, taps+dfe)
        b = s[:, sl].reshape(-1, 1)                               # (B*T, 1)
        sol = torch.linalg.lstsq(A, b, driver="gelsd").solution.squeeze(1)   # (taps+dfe,)
    return sol[:cfg.ffe_taps].clone(), sol[cfg.ffe_taps:].clone()


def run_ffe_dfe(r: torch.Tensor, w: torch.Tensor, d: torch.Tensor, cfg: FfeDfeCfg):
    """Apply FFE + decision-feedback loop to a batch of streams.

    r: (B, Tt). Returns y (B, Tt) soft samples after DFE, dec (B, Tt) baseline decision indices.
    The loop runs over time (sequential by nature: y[n] needs decisions n-1..n-5) but is vectorised over B.
    """
    with torch.no_grad():
        f = ffe_windows(r, cfg) @ w                               # (B, Tt, taps) @ (taps,) -> (B, Tt)
        B, Tt = f.shape
        D = d.numel()
        y = torch.empty_like(f)
        dec = torch.zeros(B, Tt, dtype=torch.long)
        hist = torch.zeros(B, D, dtype=f.dtype)                   # hist[:, j-1] = level decided at n-j
        for n in range(Tt):
            y[:, n] = f[:, n] - hist @ d                          # (B, D) @ (D,) -> (B,)
            dec[:, n] = slice_levels(y[:, n])
            hist = torch.cat([PAM4_LEVELS[dec[:, n]].unsqueeze(1), hist[:, :-1]], dim=1)  # shift in newest
    return y, dec
