# 00 - How the project fits together

Status: current as of 2026-12-17. Describes: everything in `rnc/`, `scripts/`, `tests/`, `results/`.

## 1. The idea in one paragraph
A conventional receiver equalizer (FFE then DFE) leaves a residual error `s[n] - y[n]`. The Residual Neural Corrector (RNC)
is a tiny network that reads the FFE/DFE output `y` (plus two "how close to a threshold" features) and predicts a correction
`delta[n]`. Final decision = slice(`y[n] + delta[n]`). The DFE feedback loop never sees the NN.

## 2. Data flow, with tensor shapes (B = parallel streams, T = symbols, Tt = T + 2*guard)
```
config.py  (all numbers)
   |
channels.py   Channel.make_stream(B, T, snr_db, generator, guard)
   |  random PAM4 idx (B,Tt) -> levels s (B,Tt) -> [TX compression] -> conv with h -> align cursor -> + noise
   |  returns idx (B,Tt), s (B,Tt), r (B,Tt)      r = received samples
   v
baselines.py  fit_ffe_dfe()  -> w (24,), d (5,)         least squares, ideal feedback
              run_ffe_dfe(r,w,d) -> y (B,Tt), dec (B,Tt)  FFE = windows @ w, then DFE loop over time
   v
model.py      make_inputs(y, cfg, start, length) -> x (B,T,9+2)   9 y-samples + 2 margin features
              ResidualCorrector(x) -> delta (B,T)
   v
train.py      train_rnc(): loss = weighted MSE( delta, s - y ), Adam, validation checkpointing
eval.py       evaluate(): compares slice(y) and slice(y+delta) on the same noisy streams -> bit/symbol errors
   v
experiments/  exp01_rnc_basic.py, exp03_quant.py, diag_errors.py   <- the things you actually run
   v
runlog.py     log_run(), append_row()  -> results/<run_id>.json  +  results/rnc_results.xlsx
```
Side modules: `common.py` (seeds, device, paths), `pam4.py` (NumPy slicer/BER, used by tests and MATLAB bridge, NOT by the
torch pipeline; the torch slicer is `baselines.slice_levels`), `matlab_bridge.py` (Python<->MATLAB), `prune.py` (empty stub).

## 3. Who imports whom (checked against the source on 2026-12-17)
| Module | Imports from the project |
|---|---|
| `config` | nothing |
| `common` | nothing (torch, numpy only) |
| `channels` | config |
| `baselines` | channels, config |
| `model` | config |
| `train` | baselines, channels, common, config, model |
| `eval` | baselines, channels, config, model |
| `runlog` | common |
| `experiments/exp01`, `exp03` | baselines, channels, config, eval, model, train, runlog (exp03: common instead of runlog) |

Imports only point "downward": experiments use everything, `config` uses nothing. To swap the channel, model or metric you
change one file and the rest keeps working. `model` does not know about `baselines`: it only receives tensors.

## 4. How to run things (PowerShell or Git Bash, from the project root)
Always run from the project root and use `-m` for experiment files, because they use package-relative imports (`from ..config`).
Use the venv Python, not the system one.

| Goal | Command | Time |
|---|---|---|
| Check environment | `.venv\Scripts\python scripts\check_env.py` | seconds |
| Run tests | `.venv\Scripts\python -m pytest -q tests` | ~5 s |
| Train + evaluate one channel | `.venv\Scripts\python -m rnc.experiments.exp01_rnc_basic --loss 12 --nl 0.15 --train-snr 19 --snr 17 19 21 --steps 1500` | ~2.5 min |
| Same, without touching the workbook, save JSON | add `--no-log --out results/sweep/NAME.json` | |
| Quantization study | `.venv\Scripts\python -m rnc.experiments.exp03_quant --loss 12 --nl 0.15 --train-snr 19 --op-snr 19` | ~8 min |
| Statistics: one channel+seed (5 seeds x 5 channels were run) | `.venv\Scripts\python -m rnc.experiments.exp04_stats --loss 16 --nl 0.15 --train-snr 21 --seed 0` | ~5 min |
| Aggregate statistics over seeds | `.venv\Scripts\python -m rnc.experiments.agg_stats` | seconds |
| Where do errors come from | `.venv\Scripts\python -m rnc.experiments.diag_errors` | ~30 s |
| Tensor lesson | `.venv\Scripts\python lessons\lesson_01_tensors.py` | seconds |
| Import saved JSON into the workbook | close Excel, then `.venv\Scripts\python scripts\import_pending.py` | seconds |

Useful flags of exp01: `--loss` (dB at Nyquist), `--nl` (TX compression a), `--train-snr`, `--snr` (list), `--steps`, `--hard-weight`,
`--seed`, `--device cpu|cuda|auto`, `--tag`, `--no-log`, `--out`.
Hyperparameters are in `rnc/config.py`; change them there (or via flags) rather than inside modules.

## 5. Where the output shows up
| Output | Location | Created by |
|---|---|---|
| Live progress (loss, validation errors, BER table) | the terminal (stdout) | `train.py`, experiments |
| One JSON per logged run | `results/<experiment>_<timestamp>.json` | `runlog.log_run` |
| Sweep / quantization results waiting for the workbook | `results/sweep/*.json`, `results/quant/*.json` | `--out`, `exp03_quant` |
| Per-seed statistics, and the aggregated table | `results/stats/L*_s*.json`, `results/stats/summary.md` | `exp04_stats`, `agg_stats` |
| Trained weights | `results/models/*.pt` (PyTorch `state_dict`) | `exp03_quant` |
| Spreadsheet of everything (sheets: Runs, BER_vs_SNR, Complexity, Pruning, Quantization, Generalisation, Impairments, MATLAB_Crosscheck, RTL) | `results/rnc_results.xlsx` | `runlog`, `import_pending.py` |
| Plots | none yet (planned, gap G7) | |
| Narrative log | `docs/PROJECT_LOG.md`, deviations in `DEVIATIONS.md` | by hand |

Excel locks the workbook while open: a logged run then fails at the spreadsheet step. Close Excel or use `--no-log --out`.

## 6. Reading a result (example)
```
L12_nl0.15 @ 19.0 dB, 1024000 symbols. FFE+DFE bit errors = 2490, float RNC = 2259 (-9.3%)
```
BER = bit errors / (2 x symbols) because PAM4 has 2 bits per symbol (Gray coded). "-9.3%" = fewer errors than FFE+DFE on the
*same* noisy samples, so it is a paired comparison. About 0.1 dB of SNR. Counts below ~1000 errors carry several % of noise.

## 7. Reproducibility rules the code follows
Fixed seeds (`common.seed_everything`, a `torch.Generator` per data stream), training/validation/test use different seeds
(seed, seed+1000, 1234), data is generated on the fly and never stored, every run records the git commit.

## Change log
| Date | Change |
|---|---|
| 2026-12-17 | Created |
| 2026-12-17 | Added exp04_stats / agg_stats and results/stats |
