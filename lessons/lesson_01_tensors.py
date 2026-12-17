"""Lesson 1: tensors, shapes, indexing, sliding windows, a channel as conv1d.

Run:  .venv\\Scripts\\python lessons\\lesson_01_tensors.py
Read the file top to bottom, run it, and compare each printed line with the comment above it.

What you learn here
  1. What a tensor is, and its three key properties: shape, dtype, device.
  2. Making random PAM4 symbols and mapping them to levels by indexing.
  3. reshape / view / unsqueeze, and why "batch" dimensions exist.
  4. Sliding windows with unfold (this is how the NN gets its 7-12 sample input).
  5. conv1d as an FIR filter (this is both the channel and the FFE).
  6. NumPy <-> torch conversion.
"""
import numpy as np
import torch

# ---------------------------------------------------------------------------
# 1. A tensor is an n-dimensional array (like a NumPy array) that can also
#    (a) live on a GPU and (b) remember how it was computed, so PyTorch can
#    compute gradients later (lesson 3).
# ---------------------------------------------------------------------------
a = torch.tensor([1.0, 2.0, 3.0])        # from a Python list
print("a            :", a)
print("a.shape      :", a.shape)         # torch.Size([3])  -> 1-D, 3 elements
print("a.dtype      :", a.dtype)         # torch.float32    -> default float type
print("a.device     :", a.device)        # cpu

# dtype matters. Neural nets use float32. Integer indices use int64 (torch.long).
idx = torch.tensor([0, 3, 1])
print("idx.dtype    :", idx.dtype)       # torch.int64

# Common constructors: zeros, ones, arange, randn (normal noise), randint.
print("zeros(2,3)   :\n", torch.zeros(2, 3))      # shape (2, 3): 2 rows, 3 columns

# ---------------------------------------------------------------------------
# 2. Random numbers and seeds.
#    A torch.Generator is a private random stream. Passing it to every random
#    call makes the result repeatable and independent of other code.
#    (common.seed_everything seeds the global one; a Generator is safer when
#    you need separate streams, e.g. train data vs test data.)
# ---------------------------------------------------------------------------
g = torch.Generator().manual_seed(0)

N = 12                                                    # number of symbols
# randint(low, high, size): integers in [low, high). Here symbol indices 0..3.
sym_idx = torch.randint(0, 4, (N,), generator=g)          # shape (N,), int64
print("\nsym_idx      :", sym_idx.tolist())

# PAM4 levels as a tensor. Indexing a tensor WITH a tensor of integers is a
# lookup table: levels[sym_idx][n] = levels[ sym_idx[n] ].
levels = torch.tensor([-3.0, -1.0, 1.0, 3.0])             # shape (4,)
x = levels[sym_idx]                                       # shape (N,), float32
print("x (PAM4)     :", x.tolist())

# ---------------------------------------------------------------------------
# 3. Shapes. The #1 source of PyTorch bugs. Get used to writing them in comments.
#    Convention in this project:
#        B = batch (independent examples processed together)
#        T = time (samples in a window)
#        L = length of a long stream
# ---------------------------------------------------------------------------
# reshape: same numbers, new shape. The element count must match (12 = 3 * 4).
x2 = x.reshape(3, 4)                                      # shape (3, 4)
print("\nx.reshape(3,4):\n", x2)
print("x2[1]        :", x2[1].tolist())       # row 1
print("x2[:, 0]     :", x2[:, 0].tolist())    # column 0 (':' means "all")
print("x2[:, -2:]   :\n", x2[:, -2:])         # last two columns of every row

# unsqueeze adds a size-1 dimension; squeeze removes it. conv1d needs this.
x3 = x.unsqueeze(0).unsqueeze(0)                          # (N,) -> (1, 1, N)
print("x3.shape     :", tuple(x3.shape), "= (batch=1, channels=1, length=N)")

# ---------------------------------------------------------------------------
# 4. A channel is an FIR filter: y[n] = sum_k h[k] * x[n-k].
#    PyTorch's conv1d computes a SLIDING DOT PRODUCT (cross-correlation):
#        out[n] = sum_k w[k] * in[n+k]
#    which is a true convolution only if we FLIP the taps. So we flip h.
#
#    conv1d shapes:
#        input  (B, C_in, L)
#        weight (C_out, C_in, K)      K = number of taps
#        output (B, C_out, L - K + 1)  (no padding -> output is shorter)
# ---------------------------------------------------------------------------
h = torch.tensor([0.1, 1.0, 0.4, 0.15])     # toy channel: small pre-cursor 0.1, main 1.0, post-cursors
# Reading h: main tap is index 1 (value 1.0). Index 0 is a PRE-cursor: it makes
# the *next* symbol leak into the current sample. The DFE can't remove that
# (it only knows past decisions) - this is the gap the NN will fill.

L = 20                                       # a longer stream, long enough to filter
sym_long = torch.randint(0, 4, (L,), generator=g)
s = levels[sym_long]                         # (L,)

s_in = s.reshape(1, 1, L)                    # (B=1, C=1, L)
w = h.flip(0).reshape(1, 1, -1)              # (C_out=1, C_in=1, K=4), flipped for true convolution
y = torch.nn.functional.conv1d(s_in, w)      # (1, 1, L-K+1) = (1, 1, 17)
y = y.reshape(-1)                            # (17,)  drop the size-1 dims
print("\nchannel out length:", y.shape[0], "(= L - taps + 1 =", L - len(h) + 1, ")")

# Check against the textbook formula, written with a plain loop.
# Output sample n of conv1d lines up with input samples n..n+3.
# With the flip: y[n] = h[0]*s[n+3] + h[1]*s[n+2] + h[2]*s[n+1] + h[3]*s[n]
manual = torch.stack([
    h[0] * s[n + 3] + h[1] * s[n + 2] + h[2] * s[n + 1] + h[3] * s[n]
    for n in range(L - 3)
])
print("conv1d == manual loop:", torch.allclose(y, manual))   # allclose: equal within float tolerance
assert torch.allclose(y, manual)

# Add noise: randn gives N(0,1); multiply by the std-dev you want.
sigma = 0.1
y_noisy = y + sigma * torch.randn(y.shape, generator=g)      # (17,)  noise added elementwise

# ---------------------------------------------------------------------------
# 5. Sliding windows with unfold.
#    The NN does not look at one sample; it looks at a window of T samples
#    around each decision. unfold(dim, size, step) builds ALL windows at once
#    - no Python loop - and returns shape (num_windows, size).
#    That (num_windows, T) tensor is exactly a "batch" of NN inputs: B = num_windows.
# ---------------------------------------------------------------------------
T = 5                                                         # window length
windows = y_noisy.unfold(0, T, 1)                             # dim 0, size T, step 1 -> (17-5+1, 5) = (13, 5)
print("\nwindows.shape:", tuple(windows.shape), "= (B, T)")
print("windows[0]   :", windows[0].tolist())
print("windows[1]   :", windows[1].tolist(), "(shifted by one sample)")
assert torch.equal(windows[1, :-1], windows[0, 1:])          # neighbours overlap

# Note: unfold returns a VIEW (no copy; shares memory with y_noisy). Changing
# y_noisy in place would change windows. Use .clone() if you need a real copy.

# ---------------------------------------------------------------------------
# 6. Hard decision (slicer) on tensors - same rule as rnc/pam4.py but vectorised.
#    torch.floor, torch.clamp work elementwise on the whole tensor.
#    .long() converts float -> int64 so the result can be used as an index.
# ---------------------------------------------------------------------------
dec_idx = torch.clamp(torch.floor((y_noisy + 4.0) / 2.0), 0, 3).long()    # (17,)
dec_level = levels[dec_idx]                                               # (17,)
# Which transmitted symbols does y[n] correspond to? Main tap is h[1], so
# y[n] ~ s[n+2]. Compare decisions with those symbols:
tx_for_y = sym_long[2: 2 + y.shape[0]]
print("decision errors (toy channel, no equalizer):", int((dec_idx != tx_for_y).sum()), "of", y.shape[0])
# (!=) gives a bool tensor; .sum() counts the Trues; int() turns it into a Python number.

# ---------------------------------------------------------------------------
# 7. NumPy <-> torch. They can share memory on CPU, so conversion is cheap.
#    Use this at the boundary with MATLAB (.mat files) and pam4.py (NumPy).
# ---------------------------------------------------------------------------
y_np = y_noisy.numpy()                      # torch -> NumPy (shares memory!)
y_back = torch.from_numpy(y_np.copy())      # NumPy -> torch (copy to be safe)
print("\nnumpy dtype  :", y_np.dtype, "| roundtrip equal:", torch.equal(y_noisy, y_back))
# If a tensor will need gradients (lesson 3) use .detach().cpu().numpy().

# ---------------------------------------------------------------------------
# 8. Device. The same code runs on CPU or GPU by moving tensors with .to().
#    All tensors in one operation must be on the SAME device.
# ---------------------------------------------------------------------------
from rnc.common import get_device                              # our one --device switch
dev = get_device("cpu")
y_dev = y_noisy.to(dev)
print("device       :", y_dev.device)

print("\nLesson 1 done. Try the exercises below.")

# ---------------------------------------------------------------------------
# Exercises (edit and re-run):
#   1. Change T to 7 and predict windows.shape before running.
#   2. Set sigma to 0.0, then 1.0. How do the decision errors change?
#   3. Set h = [0, 1, 0, 0] (no ISI). Should the errors be 0 at sigma=0? Check.
#   4. Make a (B=4, L=20) batch of symbol streams and filter all four with ONE
#      conv1d call: input shape (4, 1, 20).
# ---------------------------------------------------------------------------
