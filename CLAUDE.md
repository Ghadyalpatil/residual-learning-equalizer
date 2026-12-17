# Residual Neural Corrector (RNC) for PAM4 SerDes

## Goal
A small feed-forward NN that complements a conventional FFE+DFE (trained on the FFE/DFE residual) instead of
replacing it. Baseline to beat: NeuralEQ (arXiv 2308.02133). End goal: a research paper.
Background notes: `Novel NN equalizer for PAM4 SerDes.md`, `NN equalizer patent risk and venues.md`.

## Phases (details in docs/PHASES.md, docs/PHASE1_PLAN.md)
- Phase 0: setup (done when `scripts/check_env.py` passes).
- Phase 1: build/train/test the NN in Python, fuse with FFE/DFE simulation, cross-check in MATLAB with PAM4, record outputs.
- Phase 2: SystemVerilog RTL of NN + FFE + DFE, verified against the bit-accurate model.
Keep the code modular so the model, channel or metrics can be swapped.

## Working rules
- Python 3.14 venv at `.venv`; PyTorch (CPU), NumPy, SciPy, pandas, openpyxl, Optuna (only if tuning). MATLAB R2025b for the golden reference. iverilog for RTL sim.
- No GPU. Develop on CPU with small data; long runs may go to Colab/Kaggle via one `--device` flag.
- Generate training data on the fly as tensors. Never store huge sets.
- Fix random seeds. Every run: JSON in `results/` plus rows in `results/rnc_results.xlsx` (use `rnc/runlog.py`). Pruning, BER/error %, generalisation, quantization, latency, MATLAB and RTL results all go in the workbook.
- Every deviation from the paper or spec goes in `DEVIATIONS.md` with the reason.
- Do not claim a result matches the paper or that the idea is novel/patent-clear until checked. Say plainly when it does not pass.
- Patent scoping (not legal clearance): NN input is the FFE/DFE residual path, loss is MSE/sign-LMS on the residual, not cross-entropy on LLRs.
- Logging: after every work step append a dated entry to `docs/PROJECT_LOG.md` and update its gap table. When a module changes, update
  the matching lesson in `lessons/` (index in `lessons/README.md`) and add a change-log row. Failures are logged, not hidden.
- Teaching mode: Prasen is learning PyTorch. Every PyTorch step gets a comment saying what it does, the tensor shape (e.g. `# (B, T)`), and why. Start each new module with a "what you learn here" note. Roadmap in `docs/PYTORCH_ROADMAP.md`. Non-PyTorch code keeps short comments, no filler.

## Layout
```
rnc/            common.py runlog.py matlab_bridge.py pam4.py  (Phase 0, done)
                channels.py baselines.py model.py train.py prune.py eval.py experiments/  (Phase 1, stubs)
matlab/         golden-reference scripts
rtl/            SystemVerilog (Phase 2)
scripts/        check_env.py
tests/  results/  docs/  data/
```
