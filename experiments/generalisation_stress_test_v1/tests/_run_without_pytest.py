"""Tiny standalone runner: `python3 _run_without_pytest.py test_foo.py [...]`
executes every top-level test_*() function in each given module without
requiring pytest to be installed. Used to verify the torch-free tests in
this environment; the same test files also run normally under `pytest -q`
in the mpm-dino-poc environment."""
import importlib.util
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # PACKAGE_ROOT, same as conftest.py


def run_module(path: Path) -> tuple[int, int]:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    passed = failed = 0
    for name in dir(module):
        if not name.startswith("test_"):
            continue
        function = getattr(module, name)
        if not callable(function):
            continue
        try:
            function()
            print(f"  PASS {path.name}::{name}")
            passed += 1
        except Exception:
            print(f"  FAIL {path.name}::{name}")
            traceback.print_exc()
            failed += 1
    return passed, failed


def main() -> int:
    files = [Path(arg) for arg in sys.argv[1:]] or sorted(Path(__file__).parent.glob("test_*.py"))
    total_passed = total_failed = 0
    for path in files:
        print(f"== {path.name} ==")
        passed, failed = run_module(path)
        total_passed += passed
        total_failed += failed
    print(f"\n{total_passed} passed, {total_failed} failed")
    return 1 if total_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
