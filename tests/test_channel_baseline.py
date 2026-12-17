"""Checks for channels.py and baselines.py."""
import torch

from rnc.baselines import fit_ffe_dfe, run_ffe_dfe
from rnc.channels import Channel
from rnc.config import ChannelCfg, FfeDfeCfg


def test_cursor_alignment_noiseless():
    # With almost no noise and a mild channel, r[n] must be dominated by s[n] (cursor aligned)
    ch = Channel(ChannelCfg(loss_db=7))
    g = torch.Generator().manual_seed(0)
    idx, s, r = ch.make_stream(8, 400, 80.0, g, 48)
    corr = (r[:, 48:-48] * s[:, 48:-48]).mean() / (s[:, 48:-48] ** 2).mean()
    assert 0.9 < corr < 1.1  # main cursor normalised to ~1


def test_noise_power_matches_snr():
    ch = Channel(ChannelCfg(loss_db=12))
    g0 = torch.Generator().manual_seed(1)
    g1 = torch.Generator().manual_seed(1)
    _, _, clean = ch.make_stream(64, 1000, 200.0, g0, 48)
    _, _, noisy = ch.make_stream(64, 1000, 20.0, g1, 48)
    # same symbols (same seed order for idx); noise = difference
    noise_var = (noisy - clean)[:, 48:-48].var().item()
    sig = clean[:, 48:-48].pow(2).mean().item()
    snr = 10 * torch.log10(torch.tensor(sig / noise_var)).item()
    assert abs(snr - 20.0) < 0.5


def test_dfe_does_not_use_future_symbols():
    # Changing s at time n+3 must not change y[n] (causality of decision feedback, FFE sees only r)
    ch = Channel(ChannelCfg(loss_db=12))
    fc = FfeDfeCfg()
    w, d = fit_ffe_dfe(ch, fc, 20.0)
    g = torch.Generator().manual_seed(2)
    _, _, r = ch.make_stream(4, 200, 20.0, g, 48)
    r2 = r.clone()
    r2[:, 150:] += 5.0  # perturb samples far in the future of n=100
    y1, _ = run_ffe_dfe(r, w, d, fc)
    y2, _ = run_ffe_dfe(r2, w, d, fc)
    assert torch.allclose(y1[:, :130], y2[:, :130])  # FFE sees only pre=8 future samples


def test_baseline_beats_raw_slicer():
    ch = Channel(ChannelCfg(loss_db=12))
    fc = FfeDfeCfg()
    w, d = fit_ffe_dfe(ch, fc, 22.0)
    g = torch.Generator().manual_seed(3)
    idx, s, r = ch.make_stream(32, 300, 22.0, g, 48)
    _, dec = run_ffe_dfe(r, w, d, fc)
    from rnc.baselines import slice_levels
    raw = slice_levels(r)
    sl = slice(48, 348)
    assert (dec[:, sl] != idx[:, sl]).float().mean() < (raw[:, sl] != idx[:, sl]).float().mean()
