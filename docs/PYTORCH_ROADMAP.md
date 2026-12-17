# PyTorch roadmap for this project

Each lesson is taught inside the file where it is first needed. Order follows the build order.

| # | Concept | Used in | What you must be able to do afterwards |
|---|---|---|---|
| 1 | Tensors: create, dtype, shape, `view/reshape`, indexing, `unfold` (sliding windows), NumPy <-> torch | `channels.py`, `baselines.py` | Turn a 1-D sample stream into a (B, T) batch of windows |
| 2 | Tensor ops and broadcasting, `conv1d` as an FIR filter | `baselines.py` (FFE) | Write an FFE as a convolution; read shape errors |
| 3 | Autograd: `requires_grad`, `.backward()`, `.grad`, `no_grad` | `train.py` | Explain what a gradient is and when not to track it |
| 4 | `nn.Module`, `nn.Linear`, `forward`, parameters, `state_dict` | `model.py` | Write the residual corrector; count parameters |
| 5 | Activations, skip (residual) connections, hard-tanh/ReLU | `model.py` | Explain why `x + f(x)` trains well and maps to RTL |
| 6 | Loss (`MSELoss`), optimizer (`Adam`), the train loop: zero_grad, forward, loss, backward, step | `train.py` | Write the loop from memory |
| 7 | On-the-fly data generation, batching, seeds, device (`.to(device)`), reproducibility | `train.py`, `common.py` | Run the same code on CPU or CUDA |
| 8 | Evaluation: `model.eval()`, `torch.no_grad()`, BER counting on tensors | `eval.py` | Get BER vs SNR curves |
| 9 | Pruning: masks, `torch.nn.utils.prune` vs manual global magnitude masks, fine-tuning with masks | `prune.py` | Prune to X% sparsity and recover accuracy |
| 10 | Quantization-aware training: fake-quant, straight-through estimator (custom `autograd.Function`) | `quant.py` | Train with 4-6 bit weights |
| 11 | Exporting weights to MATLAB/RTL (`state_dict` -> `.mat`, integer weights) | `matlab_bridge.py`, Phase 2 | Hand a weight file to MATLAB and RTL |
| 12 | Optional: Optuna tuning, `torch.profiler`/timing | experiments | Tune width/depth/window |

Skipped on purpose: DataLoader/Dataset classes (data is generated on the fly), distributed training, torchvision,
convolutional/recurrent layers beyond conv1d for FFE, TorchScript/ONNX.
