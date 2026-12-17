"""Exp 01: train the RNC on one channel, compare BER vs SNR against FFE(24)+DFE(5).

Run:  python -m rnc.experiments.exp01_rnc_basic --loss 12 --nl 0.15 --train-snr 19 --snr 15 17 19 21 23
"""
import argparse
from dataclasses import asdict

from ..baselines import fit_ffe_dfe
from ..channels import Channel
from ..config import Cfg
from ..eval import evaluate
from ..model import count_macs, count_params
from ..runlog import append_row, log_run
from ..train import train_rnc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", type=float, default=12.0)
    ap.add_argument("--nl", type=float, default=0.0, help="TX compression a (0 = linear channel)")
    ap.add_argument("--train-snr", type=float, default=19.0)
    ap.add_argument("--snr", type=float, nargs="+", default=[15, 17, 19, 21, 23])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--hard-weight", type=float, default=0.0)
    ap.add_argument("--out", default="", help="write cfg+rows+history to this JSON (for later import)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()

    cfg = Cfg()
    cfg.channel.loss_db, cfg.channel.nl_a = a.loss, a.nl
    cfg.train.snr_db, cfg.train.steps, cfg.train.device, cfg.train.seed = a.train_snr, a.steps, a.device, a.seed
    cfg.eval.snr_db = tuple(a.snr)
    cfg.train.hard_weight = a.hard_weight

    ch = Channel(cfg.channel)
    w, d = fit_ffe_dfe(ch, cfg.ffe, cfg.train.snr_db)         # baseline taps fitted at the training SNR
    model, hist = train_rnc(cfg, ch, w, d)

    rows = []
    print(f"\n{'SNR':>5} {'BER FFE+DFE':>12} {'BER +RNC':>12} {'errs base':>10} {'errs rnc':>9}")
    for snr in cfg.eval.snr_db:
        r = evaluate(cfg, ch, w, d, model, snr)
        rows.append(r)
        print(f"{snr:5.1f} {r['ffe_dfe_ber']:12.3e} {r['rnc_ber']:12.3e} {r['ffe_dfe_bit_err']:10d} {r['rnc_bit_err']:9d}")

    if a.out:
        import json
        from ..model import count_macs as _m, count_params as _p
        json.dump({"args": vars(a), "cfg": asdict(cfg), "rows": rows, "hist": hist,
                   "params": _p(model), "macs": _m(model)}, open(a.out, "w"), indent=1, default=str)
    if a.no_log:
        return
    macs, params = count_macs(model), count_params(model)
    name = f"exp01_L{a.loss:g}_nl{a.nl:g}{a.tag}"
    run_id = log_run(name, 1, a.seed, a.device, asdict(cfg), {"eval": rows, "train_hist": hist},
                     notes="synthetic channel; RNC window y[n-4..n+4], width16 depth2")
    for r in rows:
        for eq, key in (("FFE24+DFE5", "ffe_dfe"), ("FFE24+DFE5+RNC", "rnc")):
            append_row("BER_vs_SNR", {"run_id": run_id, "channel": f"synthetic_nl{a.nl:g}", "loss_db": a.loss,
                                      "snr_db": r["snr_db"], "equalizer": eq, "n_symbols": r["n_symbols"],
                                      "n_errors": r[f"{key}_bit_err"], "ber": r[f"{key}_ber"],
                                      "ser": r[f"{key}_ser"]})
    append_row("Complexity", {"run_id": run_id, "equalizer": "FFE24+DFE5+RNC", "ffe_taps": cfg.ffe.ffe_taps,
                              "dfe_taps": cfg.ffe.dfe_taps, "nn_params": params, "nn_macs_per_symbol": macs,
                              "nn_activations": cfg.model.width * (cfg.model.depth + 1),
                              "bits_weights": 32, "bits_act": 32})
    print("logged", run_id)


if __name__ == "__main__":
    main()
