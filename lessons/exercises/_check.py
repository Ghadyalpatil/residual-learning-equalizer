"""Tiny test runner shared by the exercises. Makes `import rnc` work from any folder."""
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def run(name, fn):
    try:
        fn()
        print(f"PASS   {name}")
    except NotImplementedError as e:
        print(f"TODO   {name}   ({e})")
    except AssertionError as e:
        print(f"FAIL   {name}   {e}")
    except Exception:  # noqa: BLE001
        print(f"ERROR  {name}")
        traceback.print_exc()
