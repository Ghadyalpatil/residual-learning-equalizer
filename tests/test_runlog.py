import pytest

from rnc import runlog


def test_workbook_schema_and_append(tmp_path):
    p = tmp_path / "w.xlsx"
    runlog.init_workbook(p)
    runlog.append_row("Pruning", {"run_id": "a", "sparsity_pct": 90.0, "ber": 1e-4}, path=p)
    from openpyxl import load_workbook
    ws = load_workbook(p)["Pruning"]
    assert ws.max_row == 2 and ws["B2"].value == 90.0


def test_unknown_column_rejected(tmp_path):
    p = tmp_path / "w.xlsx"
    with pytest.raises(KeyError):
        runlog.append_row("Pruning", {"bogus": 1}, path=p)
