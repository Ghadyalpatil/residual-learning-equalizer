"""Exp 04: statistics. One (channel, seed) per call: train the RNC, test at 6 SNR points on ~2M symbols each.

The seed changes everything random: training data, FFE/DFE fit, validation stream and test noise.
Output: results/stats/L{loss}_nl{nl}_s{seed}.json. Aggregate with: python -m rnc.experiments.agg_stats

Run: python -m rnc.experiments.exp04_stats --loss 12 --nl 0.15 --train-snr 19 --seed 0
"""
import argparse
import json
from dataclasses import asdict

from ..baselines import fit_ffe_dfe
from ..channels import Channel
from ..common import RESULTS
from ..config import Cfg
from ..eval import evaluate
from ..model import count_macs, count_params
from ..train import train_rnc

SNR_OFFSETS = (-4, -2, -1, 0, 1, 2)   # relative to the training / operating SNR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", type=float, required=True)
    ap.add_argument("--nl", type=float, required=True)
    ap.add_argument("--train-snr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--eval-streams", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--lr-final", type=float, default=None)
    ap.add_argument("--batch", type=int, default=None, help="streams per step (default 64)")
    ap.add_argument("--outdir", default="stats", help="subfolder of results/")
    a = ap.parse_args()

    cfg = Cfg()
    cfg.channel.loss_db, cfg.channel.nl_a = a.loss, a.nl
    cfg.train.snr_db, cfg.train.steps, cfg.train.seed = a.train_snr, a.steps, a.seed
    cfg.eval.n_streams = a.eval_streams
    if a.lr is not None:
        cfg.train.lr = a.lr
    if a.lr_final is not None:
        cfg.train.lr_final = a.lr_final
    if a.batch is not None:
        cfg.train.batch_streams = a.batch
    ch = Channel(cfg.channel)
    w, d = fit_ffe_dfe(ch, cfg.ffe, a.train_snr, seed=a.seed)
    model, hist = train_rnc(cfg, ch, w, d, log_every=500)

    rows = [evaluate(cfg, ch, w, d, model, a.train_snr + o, seed=1234 + a.seed) for o in SNR_OFFSETS]
    for r in rows:
        print(f"snr {r['snr_db']:5.1f}  base {r['ffe_dfe_bit_err']:7d}  rnc {r['rnc_bit_err']:7d}")
    out = {"args": vars(a), "cfg": asdict(cfg), "rows": rows, "hist": hist,
           "params": count_params(model), "macs": count_macs(model)}
    (RESULTS / a.outdir).mkdir(exist_ok=True)
    (RESULTS / a.outdir / f"L{a.loss:g}_nl{a.nl:g}_s{a.seed}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
