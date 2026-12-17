"""Evaluation: BER/SER of FFE+DFE vs FFE+DFE+RNC on identical noisy streams.

What you learn here (PyTorch lesson 8): model.eval() switches layers like dropout/batch-norm to inference
mode (none here, but keep the habit); torch.no_grad() stops autograd bookkeeping so evaluation is faster
and uses less memory. Both equalizers see the SAME received samples, so the BER difference is not noise.
"""
import torch

from .baselines import run_ffe_dfe, slice_levels
from .channels import Channel
from .config import Cfg
from .model import ResidualCorrector, make_inputs


def bit_errors(idx_a: torch.Tensor, idx_b: torch.Tensor) -> int:
    """Gray-coded bit errors between two index tensors (same shape). gray = i ^ (i >> 1)."""
    x = (idx_a ^ (idx_a >> 1)) ^ (idx_b ^ (idx_b >> 1))   # differing bits, values 0..3
    return int(((x & 1) + (x >> 1)).sum())


def evaluate(cfg: Cfg, ch: Channel, w: torch.Tensor, d: torch.Tensor,
             model: ResidualCorrector | None, snr_db: float, seed: int | None = None) -> dict:
    """One SNR point. Returns counts and rates for the baseline and (if model given) the RNC."""
    ec, mc = cfg.eval, cfg.model
    gen = torch.Generator().manual_seed(ec.seed if seed is None else seed)
    guard = cfg.train.guard
    with torch.no_grad():
        idx, s, r = ch.make_stream(ec.n_streams, ec.stream_len, snr_db, gen, guard)
        y, dec = run_ffe_dfe(r, w, d, cfg.ffe)
        sl = slice(guard, guard + ec.stream_len)
        tx = idx[:, sl]
        n = tx.numel()
        out = {"snr_db": snr_db, "n_symbols": n}
        out["ffe_dfe_sym_err"] = int((dec[:, sl] != tx).sum())
        out["ffe_dfe_bit_err"] = bit_errors(dec[:, sl], tx)
        if model is not None:
            model.eval()
            x = make_inputs(y, mc, guard, ec.stream_len).float()   # (B, T, W)
            delta = model(x).double()                                              # (B, T)
            dec_rnc = slice_levels(y[:, sl] + delta)                               # (B, T)
            out["rnc_sym_err"] = int((dec_rnc != tx).sum())
            out["rnc_bit_err"] = bit_errors(dec_rnc, tx)
    for k in ("ffe_dfe", "rnc"):
        if f"{k}_sym_err" in out:
            out[f"{k}_ser"] = out[f"{k}_sym_err"] / n
            out[f"{k}_ber"] = out[f"{k}_bit_err"] / (2 * n)
    return out
