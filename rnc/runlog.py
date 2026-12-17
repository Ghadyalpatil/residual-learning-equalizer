"""Run logging: one JSON file per run in results/, plus rows in the Excel workbook."""
import json
import platform
import subprocess
import time
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

from .common import RESULTS, ROOT

WORKBOOK = RESULTS / "rnc_results.xlsx"

# Sheet name -> column headers. Add columns here, not ad hoc.
SCHEMA = {
    "Runs": ["run_id", "timestamp", "phase", "experiment", "seed", "device",
             "git_commit", "config_json", "notes"],
    "BER_vs_SNR": ["run_id", "channel", "loss_db", "snr_db", "equalizer", "n_symbols",
                   "n_errors", "ber", "ser"],
    "Complexity": ["run_id", "equalizer", "ffe_taps", "dfe_taps", "nn_params",
                   "nn_macs_per_symbol", "nn_activations", "bits_weights", "bits_act",
                   "latency_ui", "latency_ns"],
    "Pruning": ["run_id", "sparsity_pct", "nonzero_params", "ber", "ber_dense",
                "ber_penalty_db", "finetune_epochs"],
    "Quantization": ["run_id", "bits_weights", "bits_act", "method", "ber", "ber_float",
                     "ber_penalty_db"],
    "Generalisation": ["run_id", "train_channel", "test_channel", "skew_pct", "snr_db",
                       "ber", "ber_ffe_dfe", "ber_neuraleq"],
    "Impairments": ["run_id", "adc_bits", "adc_clip", "jitter_ps_rms", "level_asym_pct",
                    "ber", "ber_ffe_dfe"],
    "MATLAB_Crosscheck": ["run_id", "n_symbols", "py_ber", "matlab_ber", "py_matlab_max_abs_diff",
                          "bit_exact", "notes"],
    "RTL": ["run_id", "simulator", "n_vectors", "mismatches", "sw_ber", "rtl_ber",
            "area_um2", "power_mw", "fmax_mhz", "node", "notes"],
}


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "none"
    except Exception:
        return "none"


def init_workbook(path: Path = WORKBOOK) -> Path:
    """Create the workbook with all sheets and headers if it does not exist."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    wb.remove(wb.active)
    for name, cols in SCHEMA.items():
        ws = wb.create_sheet(name)
        ws.append(cols)
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="305496")
        ws.freeze_panes = "A2"
        for i, col in enumerate(cols, 1):
            ws.column_dimensions[ws.cell(1, i).column_letter].width = max(14, len(col) + 2)
    wb.save(path)
    return path


def append_row(sheet: str, row: dict, path: Path = WORKBOOK) -> None:
    """Append one row to a sheet. Unknown keys raise, missing keys stay empty."""
    cols = SCHEMA[sheet]
    extra = set(row) - set(cols)
    if extra:
        raise KeyError(f"{sheet}: unknown columns {sorted(extra)}")
    init_workbook(path)
    wb = load_workbook(path)
    wb[sheet].append([row.get(c) for c in cols])
    wb.save(path)


def new_run_id(experiment: str) -> str:
    return f"{experiment}_{time.strftime('%Y%m%d_%H%M%S')}"


def log_run(experiment: str, phase: int, seed: int, device: str, config: dict,
            result: dict, notes: str = "") -> str:
    """Write results/<run_id>.json and add a row to the Runs sheet. Returns run_id."""
    run_id = new_run_id(experiment)
    record = {
        "run_id": run_id, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "phase": phase, "experiment": experiment, "seed": seed, "device": device,
        "git_commit": _git_commit(), "python": platform.python_version(),
        "config": config, "result": result, "notes": notes,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{run_id}.json").write_text(json.dumps(record, indent=2, default=str))
    append_row("Runs", {"run_id": run_id, "timestamp": record["timestamp"], "phase": phase,
                        "experiment": experiment, "seed": seed, "device": device,
                        "git_commit": record["git_commit"],
                        "config_json": json.dumps(config, default=str), "notes": notes})
    return run_id
