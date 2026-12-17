# 02 - The same pipeline in TensorFlow / Keras

Status: UNTESTED. TensorFlow is not installed in this project (`ModuleNotFoundError`) and is not part of the plan; the project uses
PyTorch because autograd, pruning and quantization-aware training are less friction there (`docs/PHASE1_PLAN.md`). The snippets
below come from knowledge of the TF2 API and have NOT been run here. If you use them, test them first and note it in the change log.

## Concept map
| Task | PyTorch (used here) | TensorFlow 2 / Keras |
|---|---|---|
| tensor | `torch.tensor`, dtype `float32` | `tf.constant`, `tf.float32` |
| random with seed | `torch.Generator().manual_seed(s)` | `tf.random.Generator.from_seed(s)` |
| sliding windows | `x.unfold(1, W, 1)` | `tf.signal.frame(x, W, 1)` |
| FIR filter | `F.conv1d` (layout N,C,L; correlation) | `tf.nn.conv1d` (layout N,L,C; correlation) |
| fully connected layer | `nn.Linear(i,o)` | `tf.keras.layers.Dense(o)` (input size inferred) |
| clip activation | `nn.Hardtanh()` | `tf.clip_by_value(x,-1,1)` or `layers.Lambda` |
| model class | `nn.Module.forward` | `tf.keras.Model.call` |
| gradients | `loss.backward()` | `with tf.GradientTape() as tape: ...; tape.gradient(loss, vars)` |
| optimizer | `torch.optim.Adam` | `tf.keras.optimizers.Adam` + `apply_gradients` |
| no gradient / eval | `torch.no_grad()`, `model.eval()` | no tape, `model(x, training=False)` |
| STE | `x + (q - x).detach()` | `x + tf.stop_gradient(q - x)` (or `@tf.custom_gradient`) |
| save weights | `state_dict()` / `torch.save` | `model.save_weights(...)` |
| pruning | manual masks (planned) | `tensorflow_model_optimization` prune API |
| quantization | manual fake-quant (here) | `tfmot` QAT, or TFLite post-training quantization |

## The residual corrector in Keras (sketch, not run)
```python
import tensorflow as tf

class ResidualCorrector(tf.keras.Model):
    def __init__(self, width=16, depth=2):
        super().__init__()
        self.inp = tf.keras.layers.Dense(width)
        self.blocks = [tf.keras.layers.Dense(width) for _ in range(depth)]
        self.out = tf.keras.layers.Dense(1, kernel_initializer="zeros", bias_initializer="zeros")  # starts as "do nothing"

    def call(self, x):                       # x: (B, T, 11)
        h = tf.clip_by_value(self.inp(x), -1.0, 1.0)
        for blk in self.blocks:
            h = h + tf.clip_by_value(blk(h), -1.0, 1.0)
        return tf.squeeze(self.out(h), -1)   # (B, T)

def fake_quant(x, bits, lim):                # STE quantizer
    step = lim / 2 ** (bits - 1)
    q = tf.clip_by_value(tf.round(x / step), -2 ** (bits - 1), 2 ** (bits - 1) - 1) * step
    return x + tf.stop_gradient(q - x)

@tf.function
def train_step(model, opt, x, target):
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean((model(x) - target) ** 2)
    grads = tape.gradient(loss, model.trainable_variables)
    opt.apply_gradients(zip(grads, model.trainable_variables))
    return loss
```
## Differences that bite
- Layout: PyTorch conv is channels-first (N,C,L), TF is channels-last (N,L,C).
- PyTorch `Linear` needs the input size at construction; Keras infers it on first call.
- PyTorch accumulates gradients (hence `zero_grad`); a `GradientTape` is fresh each step.
- Hardware flow: this project goes PyTorch -> `.mat` -> MATLAB fixed point -> SystemVerilog. TF would need its own export step.

## Change log
| Date | Change |
|---|---|
| 2026-12-17 | Created. Snippets untested, TF not installed |
