# Exercises for the 3-day study plan (about 24 h)

Run from the project root with the venv Python. Each file has functions to fill in (they raise `NotImplementedError` until you do).
Running a file prints `PASS`, `TODO`, `FAIL` or `ERROR` per exercise. `FAIL` messages say what differs from the project's code.
Open `solutions.py` only after about 20 minutes of trying.

| Day | File | Exercises | Budget | Run |
|---|---|---|---|---|
| 1 | `ex1_signal_chain.py` | E1.1 Gray bit errors, E1.2 FIR by loops, E1.3 sliding windows, E1.4 DFE (by hand and vs project), E1.5 observe FFE/DFE taps vs loss | 2.5 h | `.venv\Scripts\python lessons\exercises\ex1_signal_chain.py` |
| 2 | `ex2_model.py` | E2.1 parameter and MAC formulas, E2.2 margin feature, E2.3 forward pass by hand, E2.3b zero start, E2.4 margin ablation (`--ablation`, ~4 min) | 3 h | `... ex2_model.py` |
| 3 | `ex3_quant.py` | E3.1 step size, E3.2 power-of-two limit, E3.3 fake-quant with STE, E3.4/E3.5 observe | 2 h | `... ex3_quant.py` |
| 3 | `ex4_rebuild.py` | R1-R6 rebuild channel, FFE fit, slicer, tiny residual net, training loop from memory | 2 h | `... ex4_rebuild.py` |

How to use: read the matching lesson, do the exercise, then read the project file it mirrors and note differences in a notes file.
Checks compare your code with the real `rnc/` functions, so a PASS means "behaves like the project".

Verification status (2026-12-17): with `RNC_SOLUTIONS=1` all checks in ex1-ex4 PASS; without it all say TODO.
The E2.4 ablation and the observe-only parts (E1.5, E3.4, E3.5) were not run end to end (E3.5 ran and printed weight limits).

## Change log
| Date | Change |
|---|---|
| 2026-12-17 | Created |
