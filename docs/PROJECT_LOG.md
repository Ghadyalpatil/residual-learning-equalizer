# Project log (append-only, newest entry at the bottom of each section)

Rule: after every work step, add a dated entry under **Log** and update the **Gap list** status. Raw numbers live in
`results/` (JSON + workbook); this file records what was done, why, and what it means. Failures are logged too.

## Where things stand (2026-12-17)
- Phase 0 done. Phase 1 partly done: channel, FFE(24)+DFE(5), Residual Neural Corrector (RNC), training with validation,
  evaluation, error diagnostics, quantization study. Not done: NeuralEQ baseline, pruning, generalisation, MATLAB
  cross-check, hardware cost table, plots, multi-seed statistics.
- Repo: private GitHub `Ghadyalpatil/residual-learning-equalizer`. Do not make it public (patent scoping, see CLAUDE.md).

## Headline results (5 seeds, synthetic channels, see DEVIATIONS.md; table in results/stats/summary.md)
| Finding | Number | Where |
|---|---|---|
| RNC on linear channel | 0% gain, all 5 seeds identical to baseline (12 dB tested with 5 seeds; other losses single-seed) | results/stats, results/sweep |
| RNC on nonlinear channel (nl_a=0.15), at BER about 1e-3, mean of 5 seeds | 12 dB: -6.0 +- 3.4% (4 of 5 seeds improve); 16 dB: -9.7 +- 0.4% (5/5); 21 dB: -12.6 +- 0.8% (5/5); 7 dB: 0 | results/stats |
| Gain grows with SNR (lower BER) | 16 dB channel: -4% at BER 1e-2, -19% at 1.6e-4 | results/stats |
| Equivalent SNR gain | about 0.1 dB at BER 1e-3, about 0.15 dB at 2e-4 (16 dB channel) | BER slope of that channel |
| FFE+DFE errors that are DFE error propagation | 42% linear, 35% nonlinear | rnc/experiments/diag_errors.py |
| Quantization | gain kept down to 5-bit weights / 6-bit activations; lost at 4-bit activations | results/quant |
| Size | 753 params, 704 MACs/symbol (+29 for FFE24/DFE5) vs NeuralEQ 2,080 MACs, 38,564 params | docs/NEURALEQ_NOTES.md |

## External review (pasted 2026-12-17) and triage
Reviewer scores: paper-compatible 4/10, complete project 5/10, attractive to hardware companies 3/10.
My assessment of each point:

| # | Review point | Verdict | Plan |
|---|---|---|---|
| G1 | 256k symbols/point too thin for BER <1e-3; 3 SNR points; one seed | True for exp01 sweep. Quantization used 1M symbols. | 5 seeds, >=1e6 symbols/point, 6 SNR points, report mean +- std |
| G2 | No NeuralEQ baseline | True, biggest paper gap | Build NeuralEQ-style baseline from the paper text (figure not machine-readable, so reconstruct and check parameter count vs the paper's 38,564). Log as deviation |
| G3 | RNC does nothing on linear channel | True. NeuralEQ does gain on linear channels, so this is a real weakness, not just a scope note | Investigate why (y after the FFE has lost information the raw samples keep). Needs a decision from Prasen: widen the NN input beyond the residual path? |
| G4 | No generalisation test | True | Use the paper's skew (tap noise 0/1/2%) and an unseen channel. Hold-out/unknown data from Prasen if available |
| G5 | Pruning is a stub | True | Write prune.py, sparsity vs BER, on top of the quantized model |
| G6 | No hardware cost / latency / RTL | True | Cost table first (MACs, comparators, bit widths, latency in UI), then MATLAB fixed-point reference, then RTL |
| G7 | No plots | True | BER waterfall per channel (use the dataviz skill) |
| G8 | Workbook sheets empty | True. Cause: workbook locked by Excel, results waiting in JSON | `python scripts/import_pending.py` after closing Excel |
| G9 | 3-10% gain is a hard sell without a cost argument | Agree. The case has to be "gain per MAC and per mm2", not BER alone | G6 feeds this; also compare against simply adding FFE/DFE taps |
| G10 | MATLAB cross-check not logged | True | After G6 |

Note on fairness (reviewer's 704 vs 2,080 MACs): RNC sits on top of FFE24+DFE5, so the like-for-like total is about
704 + 29 = 733 MACs vs 2,080. Still smaller, but NeuralEQ gains more on linear channels where we gain nothing.

Order of work (decided 2026-12-17): G1 -> G2 -> G4 -> G5 -> G6 -> G7, with G3 decided after G2 gives the real comparison.
Status is tracked in the table below.

| Gap | Status | Date |
|---|---|---|
| G1 statistics | DONE with batch 64 (one 12 dB seed stalled). Confirmation with batch 256 running | 2026-12-17 |
| G2 NeuralEQ baseline | not started | |
| G3 linear-channel weakness | open question | |
| G4 generalisation | not started | |
| G5 pruning | not started | |
| G6 cost/latency/MATLAB/RTL | quantization done; rest not started | 2026-12-17 |
| G7 plots | not started | |
| G8 workbook import | blocked (Excel lock); importer now also reads results/stats | 2026-12-17 |

## Log
### 2026-12-10 - Phase 0
Environment, `rnc/common.py runlog.py matlab_bridge.py pam4.py`, tests, workbook schema, MATLAB smoke test. `check_env.py` passes.

### 2026-12-17 - Phase 1 build
1. Parameters in `rnc/config.py`. Channel `rnc/channels.py`: loss(f)=L(0.35 sqrt(x)+0.65 x) dB, min-phase blended 5% to zero phase,
   optional TX compression `nl_a`. Tests added (`tests/test_channel_baseline.py`), 10 pass.
2. Baseline `rnc/baselines.py`: FFE(24, 8 precursor taps) + DFE(5), least-squares fit, DFE loop vectorised over B streams.
3. Model `rnc/model.py`, trainer `rnc/train.py`, evaluator `rnc/eval.py`, `exp01_rnc_basic.py`.
4. exp01 first runs (12 dB, 3000 steps): RNC did not beat baseline (nl0: 5.66e-4 -> 7.44e-4, worse; nl0.15: 1.297e-3 -> 1.289e-3).
   The logged train loss of 0.0098 on nl0.15 did not reproduce later: treated as unreliable.
5. Added validation set + best checkpoint (overfitting guard). Train and validation loss matched: no overfitting.
6. Diagnostic `diag_errors.py`: all errors are one-level slips, equal across levels and neighbours, residual is Gaussian.
   35-42% of errors are DFE error propagation (P(err | prev err)=0.33-0.39). The rest is noise nobody can predict.
7. Step 3a: loss weighting on shaky samples: failed (+8% errors). Bug found in own code: the untrained model was not a
   checkpoint candidate; fixed so the RNC can never be worse than FFE+DFE on validation.
8. Step 3b: margin features (distance of y[n-1], y[n-2] to nearest threshold): -9.6% errors at 19 dB (12 dB nl0.15 channel).
9. Sweep over 4 losses x {linear, nl0.15}: gain only on nonlinear channels, 0% on linear (table above).
10. Read NeuralEQ paper -> `docs/NEURALEQ_NOTES.md`. Found my skew definition was wrong (paper: tap noise); corrected.
11. Quantization (`exp03_quant.py`): fake-quant with STE. Results (bit errors vs FFE+DFE): 12 dB nl0.15 float -9.3%,
    w5a6 -7.7%, w4a4 +0.6%; 16 dB float -10.2%, w5a6 -9.9%, w4a4 +4.0%. QAT only helps at 3-4 bit weights.
12. Private GitHub repo created and pushed (commit 1a4324c).
13. External review received; triaged above. Lessons written in `lessons/`.

### 2026-12-17 - G1 statistics (exp04_stats.py, agg_stats.py)
- 25 runs (5 channels x 5 seeds), ~2M symbols per SNR point, seed changes train data, FFE/DFE fit, validation and test noise.
- Earlier single-seed numbers were slightly optimistic at 12 dB (-9.8% then, -6.0 +- 3.4% now). 16 dB and 21 dB are tight (std <= 0.8%).
- One of five 12 dB seeds (seed 3) never beat the baseline on validation, so the RNC fell back to doing nothing: training is not
  reliable at 12 dB with 1500 steps. Unconfirmed suspect: the long initial plateau seen earlier. Where trained, gain is -7% to -8.6% at 19 dB.
- Gain grows as SNR rises. Unconfirmed explanation: at low SNR errors are noise-dominated, at high SNR a larger share is DFE propagation.
- 7 dB nonlinear: no gain (as before). Linear 12 dB: exactly 0 in all seeds.
- Equivalent SNR gain is small: about 0.1-0.15 dB. The cost argument (G9) is therefore essential.

### 2026-12-17 - Fixing the stalled seed (tuning, results/tune_*)
- Seed 3 (12 dB nl0.15) learned the bias fix but not the propagation fix; loss flat from step 500. Looks like gradient noise: the
  useful signal comes from rare events (about 1 symbol in 1000).
- Four variants on seeds 3 and 0, chosen by validation errors only: 4000 steps (-7.2%/-8.7%), lr 1e-2 (stalled/-8.0%),
  no lr decay (stalled/-8.5%), batch 256 streams (-9.0%/-8.0%). Batch 256 is cheapest (DFE loop is vectorised over streams).
- Only 2 seeds tested, so a confirmation run of all 25 jobs with `--batch 256 --outdir stats_b256` was started (not finished at
  the time of this entry). If it holds, make batch 256 the default and re-aggregate. Until then the headline numbers above are the batch-64 ones.

### 2026-12-17 - Study exercises (lessons/exercises)
- 3-day plan (about 24 h) with fill-in exercises: ex1 signal chain, ex2 model, ex3 quantization, ex4 rebuild. Checks compare student code with the
  project's own functions. Verified using a reference `solutions.py`: all PASS with it, all TODO without. Two of my own checks were wrong at first
  (a negative-index wraparound in R1, a noise tolerance in R1) and were fixed. E2.4 ablation not run.

### Things that went wrong (kept on purpose)
- A long wait on the confirmation run timed out and killed its jobs (about 2 hours lost); relaunched as a background task.
- One 12 dB seed stalled (see above).
- First sweep ran 8 jobs at once and the workbook was locked by Excel; results sit in JSON until `scripts/import_pending.py` runs.
- exp01's first two runs had no validation set; their notes in the workbook say so.
