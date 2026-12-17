# Setup (Phase 0)

Installed on this machine: Python 3.14.3, MATLAB R2025b (Signal, Communications, Fixed-Point, Neural Network
toolboxes licensed), Icarus Verilog 12 (SystemVerilog `-g2012`). No GPU. No Verilator/Vivado/Vsim.

```
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\check_env.py      # all PASS expected
.venv\Scripts\python -m pytest -q tests
```
`requirements.lock.txt` holds the exact versions installed. MATLAB path can be overridden with env var `MATLAB_EXE`.
Phase 2 note: iverilog can simulate but not synthesize. Area/power/timing needs Yosys/OpenSTA or a vendor tool (decide in Phase 2).
