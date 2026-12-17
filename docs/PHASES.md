# Project phases

| Phase | Goal | Done when |
|---|---|---|
| 0 | Setup: tools, env, layout, logging, Excel workbook, MATLAB + RTL toolchain checks | `scripts/check_env.py` all PASS, tests pass |
| 1 | Build, train, test the residual NN in Python; fuse with FFE and DFE simulations; cross-check in MATLAB with PAM4; record everything | See `PHASE1_PLAN.md` acceptance list |
| 2 | RTL: SystemVerilog NN + FFE + DFE, verified against the bit-accurate MATLAB/Python model; area/power/timing if a synthesis tool is available | RTL output matches golden vectors, results in the `RTL` sheet |
| Paper | Write up Phase 1 (or Phase 1 + 2). arXiv first, then venue (see patent/venue note) | — |

Everything measured goes to `results/rnc_results.xlsx` (sheets: Runs, BER_vs_SNR, Complexity,
Pruning, Quantization, Generalisation, Impairments, MATLAB_Crosscheck, RTL) and a JSON file per run.

It complements FFE/DFE rather than replacing them. NeuralEQ, the closest same-domain paper, replaces them.
It is trained on the FFE/DFE residual, not on raw received samples. Nothing in the electrical-wireline papers I found does this.
It targets pre-cursor ISI, the part a DFE cannot remove. That angle looked especially open, since the existing precursor-ISI work is classical or rule-based.
It runs in parallel with the DFE, so it adds pipeline latency but nothing to the DFE feedback loop. Latency would be reported in UI, which NN-equalizer papers usually don't do.
It is quantized and built for RTL from the start, which sets up the Phase-2 silicon work
