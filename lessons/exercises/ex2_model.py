"""Day 2 exercises: the neural network (parameters, margin features, forward pass, ablation). Budget: about 3 h.

Run:  .venv\\Scripts\\python lessons\\exercises\\ex2_model.py
Optional (takes about 4 minutes, run when you have time):  ... ex2_model.py --ablation
"""
import os
import sys

import torch
import torch.nn.functional as F

from _check import run


# E2.1  Count parameters and multiplies of the RNC by FORMULA (no model object).
#   Layers: Linear(n_in -> width), `depth` x Linear(width -> width), Linear(width -> 1).  n_in = window + n_margin.
#   params counts weights AND biases; macs counts weights only.
def params_formula(window: int, n_margin: int, width: int, depth: int) -> int:
    raise NotImplementedError("E2.1 params")


def macs_formula(window: int, n_margin: int, width: int, depth: int) -> int:
    raise NotImplementedError("E2.1 macs")


# E2.2  Margin feature for ONE number: signed distance from y to its nearest threshold in (-2, 0, 2), clipped to [-1, 1].
#   e.g. y=2.3 -> +0.3 | y=1.8 -> -0.2 | y=0.05 -> +0.05 | y=-3.4 -> -1.0 (nearest threshold -2, distance -1.4, clipped)
def margin_scalar(y: float) -> float:
    raise NotImplementedError("E2.2")


# E2.3  Write the model's forward pass by hand, using the model's own layers (model.inp, model.blocks, model.out).
#   x has shape (B, T, 11): first 9 columns are y samples (divide by 3), last 2 are margins (leave as they are).
#   h = hardtanh(inp(x)); for each block: h = h + hardtanh(block(h)); delta = out(h) squeezed to (B, T).
def forward_manual(model, x: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError("E2.3")


# ---------------------------------------------------------------- checks (do not edit below)
if os.environ.get("RNC_SOLUTIONS"):
    from solutions import forward_manual, macs_formula, margin_scalar, params_formula  # noqa: F811


def check_counts():
    from rnc.config import ModelCfg
    from rnc.model import ResidualCorrector, count_macs, count_params
    for width, depth, nm in [(16, 2, 2), (8, 3, 0), (32, 1, 4)]:
        cfg = ModelCfg(width=width, depth=depth, n_margin=nm)
        m = ResidualCorrector(cfg)
        win = cfg.past + 1 + cfg.future
        assert params_formula(win, nm, width, depth) == count_params(m), \
            f"params: width={width} depth={depth} margin={nm}: yours {params_formula(win, nm, width, depth)} vs {count_params(m)}"
        assert macs_formula(win, nm, width, depth) == count_macs(m), \
            f"macs: width={width} depth={depth} margin={nm}: yours {macs_formula(win, nm, width, depth)} vs {count_macs(m)}"


def check_margin():
    from rnc.model import margin_feature
    assert abs(margin_scalar(2.3) - 0.3) < 1e-9 and abs(margin_scalar(1.8) + 0.2) < 1e-9 and margin_scalar(-3.4) == -1.0
    ys = torch.rand(500, dtype=torch.float64) * 10 - 5
    want = margin_feature(ys)
    got = torch.tensor([margin_scalar(float(v)) for v in ys], dtype=torch.float64)
    assert torch.allclose(got, want), "differs from rnc.model.margin_feature"


def check_forward():
    from rnc.config import ModelCfg
    from rnc.model import ResidualCorrector
    torch.manual_seed(0)
    m = ResidualCorrector(ModelCfg())
    torch.nn.init.normal_(m.out.weight, std=0.5)      # make the output non-zero so the test means something
    x = torch.randn(3, 20, 11)
    assert torch.allclose(forward_manual(m, x), m(x), atol=1e-6), "differs from model(x)"


def check_zero_start():
    """Observe + assert: an untrained RNC outputs exactly 0 (zero-initialised output layer)."""
    from rnc.config import ModelCfg
    from rnc.model import ResidualCorrector
    m = ResidualCorrector(ModelCfg())
    assert float(m(torch.randn(2, 5, 11)).abs().max().detach()) == 0.0, "untrained model should output exactly 0"
    print("       (Q: why does this matter for the 'never worse than FFE+DFE' guarantee in train.py?)")


def ablation():
    """E2.4 (observe): train 600 steps with and without margin features; compare best validation symbol errors."""
    from rnc.baselines import fit_ffe_dfe
    from rnc.channels import Channel
    from rnc.config import Cfg
    from rnc.train import train_rnc
    for nm in (2, 0):
        cfg = Cfg()
        cfg.channel.nl_a, cfg.train.snr_db, cfg.train.steps, cfg.model.n_margin = 0.15, 19.0, 600, nm
        ch = Channel(cfg.channel)
        w, d = fit_ffe_dfe(ch, cfg.ffe, 19.0)
        _, hist = train_rnc(cfg, ch, w, d, log_every=300)
        best = min(h["val_sym_err"] for h in hist)
        print(f"==> n_margin={nm}: best validation errors {best} vs baseline {hist[0]['val_sym_err_base']}")
    print("Q: which one beats the baseline? Why does the other one not?")


if __name__ == "__main__":
    for name, fn in [("E2.1 params/macs formulas", check_counts), ("E2.2 margin_scalar", check_margin),
                     ("E2.3 forward_manual", check_forward), ("E2.3b zero start", check_zero_start)]:
        run(name, fn)
    if "--ablation" in sys.argv:
        ablation()
    else:
        print("(E2.4 ablation skipped: add --ablation to run it, about 4 minutes)")
