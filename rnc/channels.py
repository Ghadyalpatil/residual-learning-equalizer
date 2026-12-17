"""Synthetic PCB-like channel: pulse response, PAM4 stream generation, AWGN.

What you learn here (PyTorch lesson 1-2): tensors and shapes. A batch of independent symbol streams is a
(B, T) tensor: B streams, T symbols each. An FIR channel is a 1-D convolution, torch.nn.functional.conv1d,
which wants input (B, C_in, T) and weight (C_out, C_in, K). Everything is float64 here (signal-processing
precision); the NN later uses float32.

Channel model (synthetic, a deviation from the paper's measured channels, see DEVIATIONS.md):
  loss(f) in dB = L * (0.35*sqrt(x) + 0.65*x), x = f / f_Nyquist   -> equals L at Nyquist
  magnitude -> minimum-phase response via the cepstrum, blended toward zero phase by `pre_mix`
  (gives some precursor ISI), times a 1-UI rectangular TX pulse (sinc), then sampled at 1 sample/UI.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .config import ChannelCfg

PAM4_LEVELS = torch.tensor([-3.0, -1.0, 1.0, 3.0], dtype=torch.float64)  # (4,)


def pulse_response(cfg: ChannelCfg):
    """Returns (h, cursor): symbol-rate pulse response h[k] (n_taps,), main cursor of the unskewed grid = 1."""
    n = cfg.osr * cfg.span_ui
    f = np.fft.rfftfreq(n, d=1.0 / cfg.osr)            # cycles per UI, 0 .. osr/2
    x = f / 0.5                                          # f / Nyquist
    loss_db = cfg.loss_db * (0.35 * np.sqrt(x) + 0.65 * x)
    mag = 10.0 ** (-loss_db / 20.0) * np.sinc(f)         # channel * rect TX pulse
    mag = np.maximum(mag, 1e-9)                          # avoid log(0) at the sinc nulls
    # minimum-phase via real cepstrum: fold the cepstrum onto positive time
    cep = np.fft.irfft(np.log(mag), n)
    fold = np.zeros(n)
    fold[0] = cep[0]
    fold[1:n // 2] = 2 * cep[1:n // 2]
    fold[n // 2] = cep[n // 2]
    phase_min = np.imag(np.fft.rfft(fold))              # = -(Hilbert transform of log-mag)
    phase = (1.0 - cfg.pre_mix) * phase_min - 2 * np.pi * f * cfg.delay_ui
    g = np.fft.irfft(mag * np.exp(1j * phase), n)       # oversampled pulse, n samples
    # sample at 1/UI, with optional fractional phase offset (skew) by linear interpolation
    t = np.arange(cfg.n_taps) + cfg.skew_ui              # in UI
    t_os = np.arange(n) / cfg.osr
    # find the cursor on the *unskewed* grid so skew shifts the sampling instant, not the reference
    grid = np.arange(cfg.n_taps)
    h0 = np.interp(grid, t_os, g)
    c = int(np.argmax(np.abs(h0)))
    h = np.interp(t, t_os, g)
    return h / h0[c], c


class Channel:
    """Holds h and the cursor index; generates received streams aligned to the main cursor."""

    def __init__(self, cfg: ChannelCfg):
        self.cfg = cfg
        h, c = pulse_response(cfg)
        self.h = torch.tensor(h, dtype=torch.float64)    # (K,)
        self.cursor = c

    def tx_levels(self, s: torch.Tensor) -> torch.Tensor:
        """Optional TX compression. s: (B, T) PAM4 levels -> (B, T)."""
        a = self.cfg.nl_a
        return s * (1.0 - a * (s / 3.0) ** 2) if a else s

    def signal_power(self) -> float:
        """E[r^2] without noise, for iid equiprobable PAM4 through h (analytic)."""
        tx = self.tx_levels(PAM4_LEVELS)
        return float(torch.mean(tx ** 2) * torch.sum(self.h ** 2))

    def make_stream(self, B: int, T: int, snr_db: float, gen: torch.Generator, guard: int):
        """Random PAM4 stream through the channel + AWGN.

        Returns idx (B, T) symbol indices, s (B, T) levels, r (B, T) received samples aligned so that
        r[:, n] holds the main cursor of s[:, n]. All three have length T + 2*guard; the caller trims the
        guard AFTER equalising, because the filters need that context.
        """
        Tt = T + 2 * guard
        # (B, Tt) random symbol indices in {0..3}; the generator makes this reproducible
        idx = torch.randint(0, 4, (B, Tt), generator=gen)
        s = PAM4_LEVELS[idx]                                   # (B, Tt) levels (indexing = lookup table)
        tx = self.tx_levels(s)                                 # (B, Tt)
        K = self.h.numel()
        # conv1d computes cross-correlation, so flip h to get a true convolution; pad K-1 zeros on the left
        x = F.pad(tx.unsqueeze(1), (K - 1, 0))                 # (B, 1, Tt+K-1)
        w = self.h.flip(0).view(1, 1, K)                       # (1, 1, K)
        full = F.conv1d(x, w).squeeze(1)                       # (B, Tt)  full[n] = sum_k h[k] tx[n-k]
        # align the cursor: r[n] = full[n + c] (pad the end with zeros; guard absorbs the edge)
        r = F.pad(full, (0, self.cursor))[:, self.cursor:]     # (B, Tt)
        sigma = (self.signal_power() / 10.0 ** (snr_db / 10.0)) ** 0.5
        r = r + sigma * torch.randn(r.shape, generator=gen, dtype=torch.float64)  # AWGN, (B, Tt)
        return idx, s, r
