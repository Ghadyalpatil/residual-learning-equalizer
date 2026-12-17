# 03 - MATLAB: the golden reference

Status: the bridge and the PAM4 slicer/BER check EXIST and pass (`scripts/check_env.py`). The FFE/DFE, NN and fixed-point checks
are PLANNED (gap G6) and are marked as such. Files: `rnc/matlab_bridge.py`, `matlab/pam4_slice.m`, `matlab/pam4_ber.m`,
`matlab/smoke_pam4.m`.

## Why MATLAB at all
PyTorch trains the network; MATLAB R2025b is an independent second implementation. If two programs written separately agree to
1e-9 (double) or bit-exactly (fixed point), the Python model is right. The same MATLAB fixed-point model is then the
reference the Phase 2 SystemVerilog is checked against.

## How Python talks to MATLAB (no MATLAB Engine needed)
```
Python                                              MATLAB (matlab -batch)
save_mat(in.mat, y=..., idx_tx=...)   ->  .mat  ->  d = load(in_mat);  ... computes ...
run_matlab("smoke_pam4('in','out')")  ->  starts MATLAB in matlab/ with addpath('matlab/')
load_mat(out.mat)                     <-  .mat  <-  save(out_mat, 'idx_rx', 'ber', 'ser', '-v7')
compare in NumPy                           stdout shows MATLAB_OK ber=... (fprintf)
```
- `MATLAB_EXE` env var overrides the path (default `C:\Users\Prasen\Documents\MATLAB\bin\matlab.exe`).
- `run_matlab` raises `RuntimeError` with MATLAB's output if the exit code is non-zero.
- Each call starts MATLAB (several seconds). Batch your checks into one call; do not call it inside a training loop.
- Arrays are saved as float64 so both sides see identical numbers.

## Where output is visible
Terminal: whatever MATLAB `fprintf`s, returned by `run_matlab`. Files: the `out.mat` you asked for. Spreadsheet: the
`MATLAB_Crosscheck` sheet (columns run_id, n_symbols, py_ber, matlab_ber, py_matlab_max_abs_diff, bit_exact, notes) - currently EMPTY.

## What exists (Phase 0)
| File | Does |
|---|---|
| `pam4_slice.m` | hard decision, index 0..3 = `min(max(floor((y+4)/2),0),3)` |
| `pam4_ber.m` | Gray-coded BER and SER from two index vectors |
| `smoke_pam4.m` | loads `y`, `idx_tx`, slices, computes BER, saves `idx_rx`, `ber`, `ser` |
| `check_env.py` (section "Python PAM4 vs MATLAB PAM4") | 20,000 symbols, asserts MATLAB decisions == Python decisions |

## What the Phase 1 cross-check will do (PLANNED, from docs/PHASE1_PLAN.md)
1. FFE/DFE: Python exports `r`, taps `w`, `d`; MATLAB re-runs FFE (`filter`/`conv`) and the DFE loop; soft outputs agree to ~1e-9,
   decisions identical.
2. NN forward pass: Python exports `state_dict` tensors as arrays; MATLAB computes the same layers in double (agree ~1e-9).
3. Fixed point: MATLAB `fi` with the same bit widths as `exp03_quant` (e.g. w5/a6) and wide accumulators; this becomes the
   bit-exact reference for RTL. Our current fake-quant in PyTorch is float arithmetic on a quantized grid, so expect to find
   and log small differences when the true integer model is written.
4. BER: same vectors, MATLAB BER == Python BER exactly -> a row in `MATLAB_Crosscheck`.

## Pitfalls to remember
- Indexing: Python 0-based, MATLAB 1-based. Symbol indices are 0..3 in both, but `gray(idx+1,:)` needs the +1.
- Shape: `savemat` stores 1-D NumPy arrays as 1xN row vectors; MATLAB `(:)` flattens; on return use `.ravel()`.
- PyTorch `conv1d` is correlation, MATLAB `conv` is convolution: flip kernels when porting FFE taps.
- `Linear` weights in PyTorch are (out, in) and compute `x @ W.T`; in MATLAB use `W * x`.
- A different default float type (float32 in the NN, float64 in MATLAB) shows up as ~1e-7 differences: compare the float32
  model with a float32-cast MATLAB model, or use a tolerance that says so.

## Template for a new check (copy this pattern)
```python
mb.save_mat(tmp/"in.mat", r=r_np, w=w_np, d=d_np)
mb.run_matlab(f"check_ffe_dfe('{in}','{out}')")      # write matlab/check_ffe_dfe.m
m = mb.load_mat(out)
max_abs_diff = np.abs(m["y"] - y_py).max()
append_row("MATLAB_Crosscheck", {...})               # and say plainly if it fails
```

## Change log
| Date | Change |
|---|---|
| 2026-12-17 | Created. Only the slicer/BER check exists; everything else is planned |
