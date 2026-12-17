# 01 - PyTorch, concept by concept, in this project

Status: current as of 2026-12-17. Open the file named in each row and read the commented lines. Shapes: B = streams,
T = symbols, Tt = T + 2*guard, W = 9 (window), width = 16.

## A. Tensors and shapes (roadmap 1-2)
| Concept | Where | What it does here |
|---|---|---|
| `torch.randint(0, 4, (B,Tt), generator=gen)` | `channels.py: make_stream` | random PAM4 symbol indices; the `Generator` makes it repeatable |
| indexing as lookup `PAM4_LEVELS[idx]` | `channels.py` | index tensor (B,Tt) -> levels (B,Tt) |
| `F.pad`, `conv1d` | `channels.py` | channel = FIR filter. conv1d wants input (B,1,Tt), weight (1,1,K); it computes correlation, so `h` is flipped |
| `Tensor.unfold(1, size, 1)` | `baselines.ffe_windows`, `model.make_windows` | sliding windows without copying: (B,Tt) -> (B,Tt,taps) |
| `@` matrix product | `baselines.run_ffe_dfe` | FFE = windows (B,Tt,24) @ taps (24,) -> (B,Tt) |
| `torch.linalg.lstsq` | `baselines.fit_ffe_dfe` | solves the least-squares FFE/DFE taps (no gradients involved) |
| `torch.cat`, `stack`, `flip`, `gather`, `argmin`, `clamp` | `model.margin_feature`, `make_inputs` | build the margin features: signed distance to nearest threshold |

## B. Autograd (roadmap 3)
`requires_grad` is on by default for `nn.Parameter`s. `loss.backward()` (`train.py`) fills `p.grad` for every weight.
`torch.no_grad()` is used wherever gradients are not needed: `baselines.run_ffe_dfe`, `fit_ffe_dfe`, all of `eval.evaluate`, and
validation inside `train_rnc`. Because the channel and FFE/DFE are non-learned, they run in float64 under no_grad; only the NN
(float32) builds a graph.

## C. nn.Module (roadmap 4-5), `model.py`
- `ResidualCorrector(nn.Module)`: `__init__` creates layers (`nn.Linear`), `forward` defines the computation.
- `nn.Linear(in,out)` acts on the LAST dimension: (B,T,in) -> (B,T,out). That is why one model handles every window of every stream at once.
- Skip connection: `h = h + act(blk(h))`. Zero-initialised output layer (`nn.init.zeros_`) means the untrained model outputs delta = 0,
  i.e. starts as pure FFE/DFE.
- `nn.Hardtanh` = clip(x,-1,1): piecewise linear, a comparator in hardware.
- `count_params` sums `p.numel()`; `count_macs` sums Linear weight sizes (multiplies per symbol).
- `state_dict()` / `load_state_dict()`: how weights are copied (best checkpoint) and saved (`results/models/*.pt`).

## D. The training loop (roadmap 6-7), `train.py: train_rnc`
```
opt.zero_grad()                       # forget last step's gradients
delta = model(x)                      # (B,T)  forward pass
loss = (wt * (delta - target)**2).mean()   # weighted MSE; wt = 1 when hard_weight = 0
loss.backward()                       # autograd
opt.step(); sched.step()              # Adam update; cosine learning-rate decay
```
- Data is generated fresh each step (no Dataset/DataLoader) - same as the NeuralEQ paper's single-epoch training.
- Validation: a fixed stream with seed+1000, evaluated with `model.eval()` + `no_grad`; we keep the weights with the fewest
  validation symbol errors, and the untrained model counts as candidate zero. This is the overfitting guard.
- `.item()` turns a 0-d tensor into a Python float; `.to(device)` moves tensors (`--device cuda` for Colab/Kaggle).
- Target is the residual `s - y`, loss is MSE: this is the project's patent-scoping rule (not cross-entropy on LLRs).

## E. Evaluation (roadmap 8), `eval.py`
Both equalizers are evaluated on the SAME noisy streams. Gray-coded bit errors via integer tricks on tensors:
`gray = i ^ (i >> 1)`, then popcount of the XOR of two gray codes.

## F. Quantization-aware training (roadmap 10), `model.py: fake_quant`
`round()` has zero gradient, so training would stall. The straight-through estimator: `x + (q - x).detach()` has value `q` in the
forward pass and gradient 1 in the backward pass. Weights get a per-layer power-of-two scale (hardware shift), activations get fixed
ranges. Arithmetic stays float32 ("fake" quantization), so it is NOT yet a bit-exact integer model.

## G. Not yet used (roadmap 9, 11, 12)
Pruning (`prune.py` is an empty stub), exporting integer weights to MATLAB/RTL, Optuna tuning.

## Exercise
Run `exp01` for 300 steps with `--no-log`. In `train.py`, print `delta.abs().mean()` after `model(x)`; watch it grow from exactly 0.
Explain why it starts at 0 (zero-initialised `self.out`).

## Change log
| Date | Change |
|---|---|
| 2026-12-17 | Created. Covers channels, baselines, model (incl. margin features, fake-quant), train, eval |
