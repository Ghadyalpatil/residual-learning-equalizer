"""Exp 03: does the RNC gain survive quantization?

1. train a float RNC, 2. post-training quantization (PTQ) at several (weight bits, activation bits),
3. quantization-aware fine-tuning (QAT, straight-through estimator) from the float weights.
All evaluated on the same large test stream, error counts relative to FFE+DFE and to the float RNC.

Run: python -m rnc.experiments.exp03_quant --loss 12 --nl 0.15 --train-snr 19 --op-snr 19
"""
import argparse
import copy
import json
from dataclasses import asdict

import torch

from ..baselines import fit_ffe_dfe
from ..channels import Channel
from ..common import RESULTS
from ..config import Cfg
from ..eval import evaluate
from ..model import count_macs, count_params, set_quant
from ..train import train_rnc

GRID = [(8, 8), (6, 8), (6, 6), (5, 6), (4, 6), (4, 4), (3, 6)]   # (weight bits, activation bits)
QAT_GRID = [(6, 8), (5, 6), (4, 6), (4, 4), (3, 6)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", type=float, default=12.0)
    ap.add_argument("--nl", type=float, default=0.15)
    ap.add_argument("--train-snr", type=float, default=19.0)
    ap.add_argument("--op-snr", type=float, default=19.0, help="SNR where BER is measured")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--qat-steps", type=int, default=600)
    ap.add_argument("--eval-streams", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = Cfg()
    cfg.channel.loss_db, cfg.channel.nl_a = a.loss, a.nl
    cfg.train.snr_db, cfg.train.steps, cfg.train.seed = a.train_snr, a.steps, a.seed
    cfg.eval.n_streams = a.eval_streams
    ch = Channel(cfg.channel)
    w, d = fit_ffe_dfe(ch, cfg.ffe, cfg.train.snr_db)

    model, _ = train_rnc(cfg, ch, w, d)                       # float model
    tag = f"L{a.loss:g}_nl{a.nl:g}"
    (RESULTS / "models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), RESULTS / "models" / f"rnc_float_{tag}.pt")

    def test(m):
        r = evaluate(cfg, ch, w, d, m, a.op_snr)
        return r["ffe_dfe_bit_err"], r["rnc_bit_err"], r["n_symbols"]

    base, flt, n = test(model)
    rows = [{"mode": "float", "bits_w": 0, "bits_a": 0, "bit_err": flt}]
    print(f"\n{tag} @ {a.op_snr} dB, {n} symbols. FFE+DFE bit errors = {base}, float RNC = {flt} "
          f"({(flt - base) / base:+.1%})")

    for bw, ba in GRID:                                       # PTQ: just snap the trained weights
        q = copy.deepcopy(model)
        set_quant(q, bw, ba)
        _, e, _ = test(q)
        rows.append({"mode": "PTQ", "bits_w": bw, "bits_a": ba, "bit_err": e})
        print(f"PTQ  w{bw} a{ba}: {e}  ({(e - base) / base:+.1%} vs FFE+DFE)")

    qcfg = copy.deepcopy(cfg)                                 # QAT: fine-tune with the quantizer in the loop
    qcfg.train.steps, qcfg.train.lr, qcfg.train.lr_final = a.qat_steps, 1e-3, 1e-4
    for bw, ba in QAT_GRID:
        q = copy.deepcopy(model)
        set_quant(q, bw, ba)
        q, _ = train_rnc(qcfg, ch, w, d, log_every=200, init_model=q)
        _, e, _ = test(q)
        rows.append({"mode": "QAT", "bits_w": bw, "bits_a": ba, "bit_err": e})
        print(f"QAT  w{bw} a{ba}: {e}  ({(e - base) / base:+.1%} vs FFE+DFE)")
        torch.save(q.state_dict(), RESULTS / "models" / f"rnc_qat_w{bw}a{ba}_{tag}.pt")

    out = {"cfg": asdict(cfg), "op_snr": a.op_snr, "n_symbols": n, "ffe_dfe_bit_err": base,
           "params": count_params(model), "macs": count_macs(model), "rows": rows}
    (RESULTS / "quant").mkdir(exist_ok=True)
    (RESULTS / "quant" / f"quant_{tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
