"""Write runs saved as JSON (results/sweep, results/stats, results/quant) into results/rnc_results.xlsx.

Needed because Excel locks the workbook while it is open. Close Excel, then:  python scripts/import_pending.py
Safe to re-run: files already imported are listed in results/imported.txt and skipped.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rnc.runlog import WORKBOOK, append_row, log_run  # noqa: E402

done_file = ROOT / "results" / "imported.txt"
done = set(done_file.read_text().split("\n")) if done_file.exists() else set()

try:
    open(WORKBOOK, "ab").close()   # fails with PermissionError if Excel holds the file
except PermissionError:
    sys.exit("Workbook is locked (open in Excel?). Close it and re-run.")

# exp01 note on the two early runs
from openpyxl import load_workbook  # noqa: E402
note_f = ROOT / "results" / "exp01_note.txt"
if note_f.exists() and "exp01_note" not in done:
    wb = load_workbook(WORKBOOK)
    for row in wb["Runs"].iter_rows(min_row=2):
        if str(row[3].value).startswith("exp01_L12"):
            row[8].value = note_f.read_text()
    wb.save(WORKBOOK)
    done.add("exp01_note")

for f in sorted(list((ROOT / "results" / "sweep").glob("*.json")) + list((ROOT / "results" / "stats").glob("L*_s*.json"))):
    if f.name in done:
        continue
    j = json.loads(f.read_text()); a = j["args"]
    kind = "exp04stats" if f.parent.name == "stats" else "exp01sweep"
    rid = log_run(f"{kind}_L{a['loss']:g}_nl{a['nl']:g}_s{a['seed']}", 1, a["seed"], a.get("device", "cpu"), j["cfg"],
                  {"rows": j["rows"]}, notes=f"{kind}: margin features, plain MSE, {a['steps'] if 'steps' in a else 1500} steps, seed {a['seed']}")
    for r in j["rows"]:
        for eq, k in (("FFE24+DFE5", "ffe_dfe"), ("FFE24+DFE5+RNC", "rnc")):
            append_row("BER_vs_SNR", {"run_id": rid, "channel": f"synthetic_nl{a['nl']:g}", "loss_db": a["loss"],
                                      "snr_db": r["snr_db"], "equalizer": eq, "n_symbols": r["n_symbols"],
                                      "n_errors": r[f"{k}_bit_err"], "ber": r[f"{k}_ber"], "ser": r[f"{k}_ser"]})
    append_row("Complexity", {"run_id": rid, "equalizer": "FFE24+DFE5+RNC", "ffe_taps": j["cfg"]["ffe"]["ffe_taps"],
                              "dfe_taps": j["cfg"]["ffe"]["dfe_taps"], "nn_params": j["params"],
                              "nn_macs_per_symbol": j["macs"], "bits_weights": 32, "bits_act": 32})
    done.add(f.name)

for f in sorted((ROOT / "results" / "quant").glob("*.json")):
    if f.name in done:
        continue
    j = json.loads(f.read_text()); n2 = 2 * j["n_symbols"]
    c = j["cfg"]["channel"]
    rid = log_run(f"exp03quant_L{c['loss_db']:g}_nl{c['nl_a']:g}", 1, j["cfg"]["train"]["seed"], "cpu", j["cfg"],
                  {"rows": j["rows"], "ffe_dfe_bit_err": j["ffe_dfe_bit_err"]},
                  notes=f"PTQ/QAT at {j['op_snr']} dB, {j['n_symbols']} symbols, 1 seed")
    flt = next(r for r in j["rows"] if r["mode"] == "float")["bit_err"] / n2
    for r in j["rows"]:
        append_row("Quantization", {"run_id": rid, "bits_weights": r["bits_w"] or 32, "bits_act": r["bits_a"] or 32,
                                    "method": r["mode"], "ber": r["bit_err"] / n2, "ber_float": flt})
    append_row("BER_vs_SNR", {"run_id": rid, "channel": f"synthetic_nl{c['nl_a']:g}", "loss_db": c["loss_db"],
                              "snr_db": j["op_snr"], "equalizer": "FFE24+DFE5", "n_symbols": j["n_symbols"],
                              "n_errors": j["ffe_dfe_bit_err"], "ber": j["ffe_dfe_bit_err"] / n2})
    done.add(f.name)

done_file.write_text("\n".join(sorted(done)))
print("imported; workbook updated")
