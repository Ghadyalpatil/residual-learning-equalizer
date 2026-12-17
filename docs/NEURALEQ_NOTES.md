# NeuralEQ (arXiv 2308.02133) - what the paper actually says

Read 2026-12-17 from `docs/Neural-Network-Based Equalizer.pdf` (not committed to git: third-party PDF).

## Method
- Feed-forward net inspired by the forward-backward (BCJR) algorithm. tanh activations, N neurons per layer, N=32.
- Input = T=12 raw received samples (T=24 for the -21 dB channel), decodes the symbol at position D=4. Output = 4 PAM4 logits.
- Loss = cross-entropy. Adam, lr 1e-3, batch 8192, single epoch, data generated on the fly.
  Train / valid / test symbols = 2e9 / 2e8 / 1e7.
- Complexity (Table II): 2N^2+N = 2,080 multipliers and 3N = 96 tanh per symbol. Parameters 38,564
  (76,964 for -21 dB). After iterative magnitude pruning (10% of weights per round): 13,446 / 16,600 / 18,445 / 36,812 (-65 .. -52%).

## Baselines and channels
- FFE(24)+DFE(5) on four real PCB stripline channels: -7, -12, -16, -21 dB at Nyquist (with pre-cursors).
- FCL-based equalizer (2 hidden layers, TPE-tuned) at SNR = 11 dB, BER x1e-3, FCL vs NeuralEQ:
  -7 dB 1.126 vs 0.961 | -12 dB 2.845 vs 2.309 | -16 dB 12.56 vs 11.221 | -21 dB 56.054 vs 50.516.
- Forward-backward only on a toy channel h=[1,0.4,0.2,0.1] (FFE8/DFE3); too many states for real channels.
- NeuralEQ vs FFE+DFE is shown only in Fig. 6 (curves, no numbers in the text). Paper: better over the whole SNR range, gap grows with loss.

## Robustness test ("skew")
- h_skew = h + s, s ~ N(0, sigma^2 I), sigma = max(h) * p, p in {0, 0.01, 0.02}. I.e. per-tap Gaussian perturbation, NOT a timing offset.
  (Our DEVIATIONS row 5 had this wrong; corrected.)

## What the paper does NOT contain
- No nonlinear distortion test: channel is x = z*h + n (linear ISI + AWGN) plus a remark about reflection channels.
- No quantization, fixed-point, synthesis, RTL, area, power or latency numbers.
- Their "SNR = 11 dB" is on a different scale from ours (17-25 dB); absolute BER is not comparable.

## Consequences for us
- NeuralEQ gains on LINEAR channels (sequence-detection gain). Our RNC currently gets 0% on linear channels. Honest gap.
- Our gain is on the nonlinear channel, which the paper never tests, but the nonlinearity is our own addition (DEVIATIONS 4).
- tanh and 2,080 multipliers/symbol at 100+ GBd is the hardware issue; the paper gives no hardware evidence either way.
  We should say "no synthesis or quantization is reported", not "cannot be synthesised".
- Training budget: they use 2e9 symbols; we use about 1.2e7 (1500 steps x 8192).
