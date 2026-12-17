"""Aggregate results/stats/*.json: per channel and SNR, mean +- std over seeds of the relative bit-error change.

Relative change = (rnc_errors - base_errors) / base_errors on the same noisy samples (paired). Negative = RNC better.
Also reports pooled error counts and how many seeds improved. Writes results/stats/summary.md and summary.json.

Run: python -m rnc.experiments.agg_stats [folder under results/, default stats]
"""
import json
import sys
from collections import defaultdict

import numpy as np

from ..common import RESULTS


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "stats"
    groups = defaultdict(list)                       # (loss, nl) -> list of per-seed result dicts
    for f in sorted((RESULTS / folder).glob("L*_s*.json")):
        j = json.loads(f.read_text())
        groups[(j["args"]["loss"], j["args"]["nl"])].append(j)
    lines = ["| loss dB | nl | SNR dB | seeds | base errs (sum) | RNC errs (sum) | change mean +- std (%) | seeds improved | base BER |",
             "|---|---|---|---|---|---|---|---|---|"]
    summary = []
    for (loss, nl), runs in sorted(groups.items()):
        snrs = [r["snr_db"] for r in runs[0]["rows"]]
        for i, snr in enumerate(snrs):
            base = np.array([run["rows"][i]["ffe_dfe_bit_err"] for run in runs], float)
            rnc = np.array([run["rows"][i]["rnc_bit_err"] for run in runs], float)
            nsym = runs[0]["rows"][i]["n_symbols"]
            ok = base > 0
            rel = (rnc[ok] - base[ok]) / base[ok] * 100
            mean, std = (rel.mean(), rel.std(ddof=1) if len(rel) > 1 else float("nan")) if len(rel) else (float("nan"),) * 2
            improved = int((rnc[ok] < base[ok]).sum())
            ber = base.sum() / (2 * nsym * len(runs))
            lines.append(f"| {loss:g} | {nl:g} | {snr:g} | {len(runs)} | {int(base.sum())} | {int(rnc.sum())} | "
                         f"{mean:+.1f} +- {std:.1f} | {improved}/{int(ok.sum())} | {ber:.2e} |")
            summary.append({"loss": loss, "nl": nl, "snr": snr, "seeds": len(runs), "base_sum": int(base.sum()),
                            "rnc_sum": int(rnc.sum()), "rel_mean_pct": float(mean), "rel_std_pct": float(std),
                            "improved": improved, "n_valid": int(ok.sum()), "base_ber": float(ber)})
    (RESULTS / folder / "summary.md").write_text("\n".join(lines) + "\n")
    (RESULTS / folder / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
