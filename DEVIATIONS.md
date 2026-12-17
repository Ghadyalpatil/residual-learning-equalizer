# Deviations from the paper / spec

| # | Date | Deviation | Reason |
|---|---|---|---|
| 1 | 2026-12-10 | Project is a residual corrector on FFE/DFE, not a NeuralEQ replacement; NeuralEQ becomes a baseline | Research direction chosen in the notes |
| 2 | 2026-12-10 | `PHASE1_SPEC.md` referenced in old CLAUDE.md does not exist; replaced by `docs/PHASE1_PLAN.md` | File never created |
| 3 | 2026-12-17 | Synthetic channel: loss(f)=L(0.35 sqrt(x)+0.65 x) dB, minimum phase blended 5% toward zero phase for some precursor ISI, 1 sample/UI | Paper's measured PCB channels unavailable. Absolute BER not comparable to the paper |
| 4 | 2026-12-17 | Optional TX compression `nl_a` (tx = s(1-a(s/3)^2)) added as a channel parameter | A purely linear channel + AWGN leaves little for a nonlinear corrector to learn; needed to test the idea. Not in the paper |
| 5 | 2026-12-17 | CORRECTED 2026-12-17: skew was first implemented as sampling-phase offset; the paper (Sec. IV-C) defines it as h_skew = h + N(0, (p*max(h))^2) per tap, p = 0, 1%, 2%. Use the paper definition for the Generalisation sheet. `skew_ui` stays as an extra timing-offset option | Read the paper |
| 6 | 2026-12-17 | DFE loop uses the baseline slicer's own decisions; RNC sits after it and does not feed back. RNC sees future samples y[n+1..n+4] | Keeps NN out of the critical feedback loop (RTL-friendly); future samples cost pipeline latency, counted later in the Complexity sheet |
| 7 | 2026-12-17 | FFE/DFE taps fitted by least squares with ideal (true-symbol) feedback; no LMS adaptation yet | Simple, deterministic MMSE solution; adaptive taps are future work |
| 8 | 2026-12-17 | New file `rnc/config.py` (dataclasses for all parameters) | Not in the original layout; keeps hyperparameters in one place |
| 9 | 2026-12-17 | Training now keeps the best-on-validation checkpoint (fixed val stream, seed+1000) | Overfitting guard requested by Prasen. Final unseen-channel / external-data test planned later |
| 10 | 2026-12-17 | NN input = y window (9) + 2 margin features (signed distance of y[n-1], y[n-2] to nearest slicer threshold, clipped +-1) | Plain y window could not learn the error-propagation fix. Margin is derived from the FFE/DFE output (residual path), costs 2 comparators. Params 721 -> 753 |
