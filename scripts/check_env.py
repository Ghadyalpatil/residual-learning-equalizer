"""Phase 0 environment check. Run with the project venv python: scripts/check_env.py"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from rnc import matlab_bridge as mb
from rnc import pam4
from rnc.common import get_device, seed_everything

ok = True


def report(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"[{'PASS' if good else 'FAIL'}] {name} {detail}")


import torch, scipy, pandas, openpyxl, optuna  # noqa: E402,F401
report("python", True, sys.version.split()[0])
report("torch", True, f"{torch.__version__} cuda={torch.cuda.is_available()}")
report("device flag", get_device("auto").type in ("cpu", "cuda"))

# Python PAM4 vs MATLAB PAM4 on identical data
seed_everything(0)
rng = np.random.default_rng(0)
tx = pam4.random_symbols(20000, rng)
y = pam4.idx_to_level(tx) + 0.9 * rng.standard_normal(tx.size)
with tempfile.TemporaryDirectory() as td:
    i, o = Path(td) / "in.mat", Path(td) / "out.mat"
    mb.save_mat(i, y=y, idx_tx=tx)
    try:
        mb.run_matlab(f"smoke_pam4('{i.as_posix()}','{o.as_posix()}')")
        m = mb.load_mat(o)
        py_idx = pam4.slice_pam4(y)
        same = np.array_equal(m["idx_rx"].ravel().astype(int), py_idx)
        report("MATLAB slicer == Python slicer", same,
               f"py_ber={pam4.ber(tx, py_idx):.5f} matlab_ber={m['ber'].item():.5f}")
    except Exception as e:  # noqa: BLE001
        report("MATLAB bridge", False, str(e)[:200])

# RTL smoke test
iv = shutil.which("iverilog") or r"C:\iverilog\bin\iverilog.exe"
build = ROOT / "rtl" / "build"
build.mkdir(exist_ok=True)
try:
    subprocess.run([iv, "-g2012", "-o", str(build / "smoke.vvp"), str(ROOT / "rtl" / "smoke_tb.sv")],
                   check=True, capture_output=True, text=True)
    vvp = Path(iv).with_name("vvp.exe") if Path(iv).suffix else "vvp"
    out = subprocess.run([str(vvp), str(build / "smoke.vvp")], capture_output=True, text=True).stdout
    report("iverilog SystemVerilog smoke", "RTL_SMOKE_PASS" in out, next((l for l in out.splitlines() if "RTL_SMOKE" in l), ""))
except Exception as e:  # noqa: BLE001
    report("iverilog", False, str(e)[:200])

# Excel + JSON logging
from rnc import runlog  # noqa: E402
with tempfile.TemporaryDirectory() as td:
    wb = Path(td) / "t.xlsx"
    runlog.init_workbook(wb)
    runlog.append_row("Pruning", {"run_id": "t", "sparsity_pct": 50.0}, path=wb)
    report("Excel workbook", wb.exists())

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
