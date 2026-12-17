# Phase 1 plan: where the NN is built and how it is tested in MATLAB

## Where we build the NN
- **Python + PyTorch, in `rnc/`**, on CPU in the project venv (`.venv`). Torch 2.15 CPU is installed.
- The network is tiny (hundreds to a few thousand weights), so CPU training is fine. Data is generated
  on the fly in batches (never stored). Long runs can move to Colab/Kaggle with `--device cuda`.
- Why not train in MATLAB: PyTorch gives autograd, quantization-aware training and pruning with less friction.
  MATLAB is used as the **independent golden reference**, which is also what Phase 2 RTL will be checked against.

## Signal chain (all in `rnc/`)
1. `pam4.py` — PAM4 symbols {-3,-1,+1,+3}, Gray map, slicer, BER/SER. (done in Phase 0)
2. `channels.py` — toy ISI channel + synthetic PCB-like channels (-7/-12/-16/-21 dB loss), AWGN, channel skew.
3. `baselines.py` — MMSE FFE(24) + DFE(5); NeuralEQ-style baseline for comparison.
4. FFE/DFE produce the soft sample `y[n]` and the slicer error `e[n] = y[n] - s_hat[n]`.
5. `model.py` — **Residual Neural Corrector**: small feed-forward net, fixed depth K=2-3, residual (skip) blocks,
   piecewise-linear activation (hard-tanh/ReLU). Input: window of `y[n-M..n+M]` (7-12 samples), optionally past
   slicer errors. Output: scalar correction `delta[n]`. Decision: `slice(y[n] + delta[n])`.
6. `train.py` — target is the residual `s[n] - y[n]`, **MSE loss**, Adam, on-the-fly data, fixed seeds.
7. `prune.py` — iterative global magnitude pruning. `eval.py` — BER vs SNR, generalisation, impairments.

**Design constraints from the patent note (keep unless Prasen decides otherwise):** NN input is the FFE/DFE
residual path (not raw channel samples), and the loss is MSE/sign-LMS on the residual, not cross-entropy on LLRs.
This is scoping, not legal clearance.

## How we test it in MATLAB with PAM4 values
Bridge: Python writes `.mat` files (`rnc/matlab_bridge.py`), MATLAB R2025b runs in batch mode
(`matlab -batch`), writes a `.mat` back, Python compares. Already working for the slicer (Phase 0 smoke test).
1. **PAM4 mapping check:** same random symbols, same noisy samples; MATLAB `pam4_slice` / `pam4_ber`
   (and Communications Toolbox `pammod`/`pamdemod`) must give identical decisions and BER as Python.
2. **FFE/DFE check:** Python exports channel output, FFE/DFE taps. MATLAB re-runs the FFE+DFE independently;
   soft outputs must agree to ~1e-9 (double) and decisions must be identical.
3. **NN check:** Python exports trained weights. MATLAB runs the forward pass in double (agree ~1e-9), then in
   fixed point (`fi`, same bit widths) — this fixed-point model is the bit-exact reference for Phase 2.
4. **BER check:** MATLAB BER on the same vectors equals Python BER exactly; results go to the
   `MATLAB_Crosscheck` sheet. MATLAB-native channel runs are extra independent confirmation.

## What gets recorded (Excel + JSON)
BER and SER vs SNR on each channel for FFE+DFE, NeuralEQ-style, and RNC; parameter and MAC counts; latency in UI;
pruning sweep (sparsity vs BER); quantization sweep (bits vs BER); generalisation (unseen channel, 0/1/2% skew);
optional impairments (6-bit ADC with clipping, ps-RMS jitter, level asymmetry).

## Acceptance (Phase 1 is done when)
- RNC BER < FFE(24)+DFE(5) BER, most clearly on the high-loss channels where pre-cursor ISI dominates.
- RNC matches or beats NeuralEQ-style BER with fewer NN multiplies (NeuralEQ: 2,080).
- MATLAB cross-check passes (decisions identical, BER equal).
- Pruning and quantization curves recorded. Anything that fails is reported as failed, and deviations go in `DEVIATIONS.md`.

## Known risks
- The paper's measured PCB channels are not available; we use synthetic ones (logged as a deviation).
  Absolute BER will not match the paper; only relative ordering of equalizers is comparable.
- Novelty is not proven (DesignCon/IEEE Xplore pass still pending, per the patent/venue note).
