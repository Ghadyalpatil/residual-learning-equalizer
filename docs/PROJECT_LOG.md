# Project log (append-only, newest entry at the bottom of each section)

Rule: after every work step, add a dated entry under **Log** and update the **Gap list** status. Raw numbers live in
`results/` (JSON + workbook); this file records what was done, why, and what it means. Failures are logged too.

## Where things stand (2026-12-17)
- Phase 0 done. Phase 1 partly done: channel, FFE(24)+DFE(5), Residual Neural Corrector (RNC), training with validation,
  evaluation, error diagnostics, quantization study. Not done: NeuralEQ baseline, pruning, generalisation, MATLAB
  cross-check, hardware cost table, plots, multi-seed statistics.
- Repo: private GitHub `Ghadyalpatil/residual-learning-equalizer`. Do not make it public (patent scoping, see CLAUDE.md).

## Headline results so far (all single seed, synthetic channels, see DEVIATIONS.md)
| Finding | Number | Where |
|---|---|---|
| RNC on linear channel (4 losses) | 0% gain (falls back to baseline) | results/sweep |
| RNC on nonlinear channel (nl_a=0.15), operating SNR | -9% (12 dB), -12% (16 dB), -9% (21 dB) bit errors; 0% at 7 dB | results/sweep |
| Equivalent SNR gain | about 0.1 dB | slope of 12 dB channel BER curve |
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
| G1 statistics | not started | |
| G2 NeuralEQ baseline | not started | |
| G3 linear-channel weakness | open question | |
| G4 generalisation | not started | |
| G5 pruning | not started | |
| G6 cost/latency/MATLAB/RTL | quantization done; rest not started | 2026-12-17 |
| G7 plots | not started | |
| G8 workbook import | blocked (Excel lock) | 2026-12-17 |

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

### Things that went wrong (kept on purpose)
- First sweep ran 8 jobs at once and the workbook was locked by Excel; results sit in JSON until `scripts/import_pending.py` runs.
- exp01's first two runs had no validation set; their notes in the workbook say so.
