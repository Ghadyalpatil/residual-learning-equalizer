"""Run MATLAB scripts from Python in batch mode and exchange data through .mat files.

No MATLAB Engine for Python is needed (it does not support every Python version).
"""
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from .common import ROOT

MATLAB_EXE = os.environ.get("MATLAB_EXE", r"C:\Users\Prasen\Documents\MATLAB\bin\matlab.exe")
MATLAB_DIR = ROOT / "matlab"


def save_mat(path: Path, **arrays) -> Path:
    """Save arrays for MATLAB (float64 so both sides see identical values)."""
    savemat(path, {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()})
    return path


def load_mat(path: Path) -> dict:
    d = loadmat(path)
    return {k: v for k, v in d.items() if not k.startswith("__")}


def run_matlab(command: str, timeout: int = 600) -> str:
    """Run a MATLAB command string with `matlab -batch`, from the matlab/ folder."""
    cmd = [MATLAB_EXE, "-batch", f"addpath('{MATLAB_DIR}'); {command}"]
    r = subprocess.run(cmd, cwd=MATLAB_DIR, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"MATLAB failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout
