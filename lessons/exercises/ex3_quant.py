"""Day 3 exercises: quantization and the straight-through estimator. Budget: about 2 h.

Run:  .venv\\Scripts\\python lessons\\exercises\\ex3_quant.py
"""
import math
import os

import torch

from _check import run


# E3.1  Quantization step for a signed uniform quantizer on [-lim, lim) with `bits` bits.
#   There are 2**bits codes, so step = lim / 2**(bits-1). Codes run from -2**(bits-1) to 2**(bits-1)-1.
def quant_step(bits: int, lim: float) -> float:
    raise NotImplementedError("E3.1 step")


# E3.2  Power-of-two limit for weights: the smallest 2**k >= max|w|  (a power-of-two step is a shift in hardware).
def weight_lim(max_abs: float) -> float:
    raise NotImplementedError("E3.2 weight_lim")


# E3.3  Fake quantization with the straight-through estimator.
#   forward value: round x to the grid, clip to the code range, multiply back by step.
#   backward: gradient 1 everywhere, as if rounding were not there. Hint: x + (q - x).detach()
def fake_quant(x: torch.Tensor, bits: int, lim: float) -> torch.Tensor:
    raise NotImplementedError("E3.3")


# ---------------------------------------------------------------- checks (do not edit below)
if os.environ.get("RNC_SOLUTIONS"):
    from solutions import fake_quant, quant_step, weight_lim  # noqa: F811


def check_step():
    assert quant_step(8, 2.0) == 2.0 / 128 and quant_step(4, 2.0) == 0.25 and quant_step(6, 1.0) == 1.0 / 32


def check_weight_lim():
    from rnc.model import pow2_lim
    for m in (0.01, 0.3, 0.5, 0.51, 1.0, 1.7, 3.9):
        assert weight_lim(m) == pow2_lim(torch.tensor([m])), f"max|w|={m}: yours {weight_lim(m)}, project {pow2_lim(torch.tensor([m]))}"


def check_fake_quant():
    from rnc.model import fake_quant as ref
    x = torch.linspace(-3, 3, 241, requires_grad=True)
    for bits, lim in [(4, 2.0), (6, 1.0), (8, 2.0), (3, 1.0)]:
        got = fake_quant(x, bits, lim)
        assert torch.allclose(got, ref(x, bits, lim)), f"values differ at bits={bits} lim={lim}"
        x.grad = None
        got.sum().backward()
        assert torch.equal(x.grad, torch.ones_like(x)), "STE gradient must be exactly 1 everywhere"
    q = fake_quant(torch.tensor([0.0, 0.3, 5.0, -5.0]), 4, 2.0)
    assert q.tolist() == [0.0, 0.25, 1.75, -2.0], f"clipping/rounding wrong: {q.tolist()} (expected [0.0, 0.25, 1.75, -2.0])"


def observe_why_4bit_activations_fail():
    """E3.4 (observe): the margin feature lives in [-1, 1] and the 'shaky' band is about 0.3 wide."""
    print("   bits  step on lim=2 (input range)   step on lim=1 (hardtanh outputs)")
    for b in (3, 4, 6, 8):
        print(f"   {b:4d}  {2.0 / 2 ** (b - 1):8.4f}                       {1.0 / 2 ** (b - 1):8.4f}")
    print("  Q1: with 4 bits at lim=2 the margin feature can only take steps of 0.25. How many distinct values fall inside +-0.3?")
    print("  Q2: so what information is destroyed? Compare with the results table: w5/a6 keeps the gain, w4/a4 loses it.")
    print("  Q3: why does QAT not rescue 4-bit activations, when it rescues 3-bit weights at 16 dB?")


def observe_weight_distribution():
    """E3.5 (observe): load a saved float model and see how many bits its weights really need."""
    from rnc.common import RESULTS
    from rnc.config import ModelCfg
    from rnc.model import ResidualCorrector, pow2_lim
    f = RESULTS / "models" / "rnc_float_L12_nl0.15.pt"
    if not f.exists():
        print("  (no saved model; run exp03_quant first, or skip)")
        return
    m = ResidualCorrector(ModelCfg())
    m.load_state_dict(torch.load(f))
    for name, p in m.named_parameters():
        if p.dim() == 2:
            print(f"  {name:22s} max|w|={float(p.detach().abs().max()):.3f}  pow2 lim={pow2_lim(p.detach())}  step at 5 bits={pow2_lim(p.detach()) / 16:.4f}")


if __name__ == "__main__":
    for name, fn in [("E3.1 quant_step", check_step), ("E3.2 weight_lim", check_weight_lim),
                     ("E3.3 fake_quant + STE", check_fake_quant)]:
        run(name, fn)
    print("E3.4 observe"); observe_why_4bit_activations_fail()
    print("E3.5 observe"); observe_weight_distribution()
