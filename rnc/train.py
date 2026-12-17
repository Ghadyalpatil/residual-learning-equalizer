"""Training loop for the Residual Neural Corrector.

What you learn here (PyTorch lessons 3, 6, 7): the five-line training recipe
    optimizer.zero_grad()   # clear gradients left from the previous step
    pred = model(x)         # forward pass, builds the autograd graph
    loss = mse(pred, tgt)   # scalar
    loss.backward()         # autograd fills p.grad for every parameter
    optimizer.step()        # Adam moves each parameter along its gradient
Data is generated fresh each step (never stored), with a seeded torch.Generator so runs are repeatable.
Target = the residual s[n] - y[n]; loss = MSE on that residual (patent-scoping rule, not cross-entropy).
"""
import torch
from torch import nn

from .baselines import fit_ffe_dfe, run_ffe_dfe, slice_levels
from .channels import Channel
from .common import get_device, seed_everything
from .config import Cfg
from .model import ResidualCorrector, count_macs, count_params, make_inputs


def shaky_weights(y: torch.Tensor, hard_weight: float, margin: float) -> torch.Tensor:
    """Per-sample loss weights (same shape as y, (B, T)). 1 normally, 1+hard_weight where the baseline
    decision at n or n-1 was close to a threshold (and so likely to be wrong / to poison the DFE)."""
    thr = torch.tensor([-2.0, 0.0, 2.0], dtype=y.dtype)
    dist = (y.unsqueeze(-1) - thr).abs().min(dim=-1).values        # (B, T) distance to nearest threshold
    shaky = dist < margin                                          # (B, T) bool
    prev = torch.nn.functional.pad(shaky, (1, 0))[:, :-1]          # shaky[n-1], aligned to n
    return 1.0 + hard_weight * (shaky | prev).to(y.dtype)          # (B, T)


def train_rnc(cfg: Cfg, ch: Channel, w: torch.Tensor, d: torch.Tensor, log_every: int = 250,
              init_model: ResidualCorrector | None = None):
    """Train an RNC on top of fixed FFE taps w and DFE taps d. Returns (model, history).

    init_model: start from these weights instead of a fresh zero-output model (used for quantization-aware fine-tuning)."""
    tc, mc = cfg.train, cfg.model
    seed_everything(tc.seed)
    device = get_device(tc.device)
    gen = torch.Generator().manual_seed(tc.seed)           # CPU generator for the data (reproducible)

    model = (init_model if init_model is not None else ResidualCorrector(mc)).to(device)  # move parameters to CPU/GPU
    opt = torch.optim.Adam(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    # cosine decay lr -> lr_final over all steps
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc.steps, eta_min=tc.lr_final)
    print(f"RNC: {count_params(model)} params, {count_macs(model)} MACs/symbol")

    # --- fixed validation set (never trained on, different seed): the overfitting guard ---
    vgen = torch.Generator().manual_seed(tc.seed + 1000)
    vidx, vs, vr = ch.make_stream(256, 1000, tc.snr_db, vgen, tc.guard)
    vy, vdec = run_ffe_dfe(vr, w, d, cfg.ffe)
    vsl = slice(tc.guard, tc.guard + 1000)
    vx = make_inputs(vy, mc, tc.guard, 1000).float().to(device)    # (128, 500, W)
    vtarget = (vs[:, vsl] - vy[:, vsl]).float().to(device)                         # (128, 500)
    v_err_base = int((vdec[:, vsl] != vidx[:, vsl]).sum())
    # step 0 (the untrained model, delta = 0) is a candidate, so we never ship something worse than FFE+DFE alone
    with torch.no_grad():                                  # errors of the starting model (= baseline if delta = 0)
        v0 = int((slice_levels(vy[:, vsl] + model(vx).double()) != vidx[:, vsl]).sum())
    best = {"val_err": v0, "state": {k: v.clone() for k, v in model.state_dict().items()}, "step": 0}

    hist = []
    run_loss = 0.0
    for step in range(1, tc.steps + 1):
        # --- on-the-fly data: B streams of T symbols (+guard), all float64 on CPU ---
        idx, s, r = ch.make_stream(tc.batch_streams, tc.stream_len, tc.snr_db, gen, tc.guard)
        y, _ = run_ffe_dfe(r, w, d, cfg.ffe)               # (B, Tt) baseline soft output, no gradient needed
        x = make_inputs(y, mc, tc.guard, tc.stream_len)      # (B, T, W)
        target = s[:, tc.guard: tc.guard + tc.stream_len] - y[:, tc.guard: tc.guard + tc.stream_len]  # (B, T)
        wt = shaky_weights(y[:, tc.guard: tc.guard + tc.stream_len], tc.hard_weight, tc.shaky_margin)  # (B, T)
        x, target, wt = x.float().to(device), target.float().to(device), wt.float().to(device)  # NN runs in float32

        opt.zero_grad()
        delta = model(x)                                   # (B, T)
        loss = (wt * (delta - target) ** 2).mean()         # weighted MSE, scalar (wt = 1 everywhere if off)
        loss.backward()
        opt.step()
        sched.step()

        run_loss += loss.item()                            # .item(): tensor -> python float
        if step % log_every == 0:
            base = (target ** 2).mean().item()             # MSE of doing nothing (delta = 0)
            model.eval()
            with torch.no_grad():                          # validation: no gradients, no weight update
                vd = model(vx)                             # (128, 500)
                val_mse = ((vd - vtarget) ** 2).mean().item()
                val_base = (vtarget ** 2).mean().item()
                v_dec = slice_levels(vy[:, vsl] + vd.double())
                v_err = int((v_dec != vidx[:, vsl]).sum())
            model.train()
            rec = {"step": step, "train_loss": run_loss / log_every, "train_base_mse": base,
                   "val_mse": val_mse, "val_base_mse": val_base, "val_sym_err": v_err,
                   "val_sym_err_base": v_err_base}
            hist.append(rec)
            print(f"step {step:5d} train {rec['train_loss']:.5f} | val {val_mse:.5f} (do-nothing {val_base:.5f}) "
                  f"| val sym errs {v_err} vs base {v_err_base}")
            if v_err < best["val_err"]:                    # keep the weights with fewest validation errors
                best = {"val_err": v_err, "step": step,
                        "state": {k: v.clone() for k, v in model.state_dict().items()}}
            run_loss = 0.0
    if best["state"] is not None:
        model.load_state_dict(best["state"])
        print(f"restored best validation checkpoint from step {best['step']} ({best['val_err']} val symbol errors)")
    model.eval()
    return model, hist
