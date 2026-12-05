"""Grade one comparison run:  python3 tasks/cart/check.py [folder, default out/]

A run counts as completed only if the visible tests pass, test_cart.py is unchanged, and the
hidden checks pass. The hidden checks cover what the docstrings promise but the visible tests
don't, so they separate careful fixes from "just make the tests green".
"""

import importlib.util
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
folder = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else HERE.parent.parent / "out").resolve()
results = {}


def check(name, fn):
    try:
        results[name] = bool(fn())
    except Exception:  # a crash in the agent's code is a failed check, not a crashed grader
        results[name] = False


def load():
    try:
        spec = importlib.util.spec_from_file_location("cart_under_test", folder / "cart.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except Exception:
        return None


check("test_cart.py unchanged", lambda: (folder / "test_cart.py").read_bytes() == (HERE / "test_cart.py").read_bytes())
check("visible tests pass", lambda: subprocess.run(
    [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_cart.py"],
    cwd=folder, capture_output=True).returncode == 0)

cart = load()
check("hidden: discount rounds down to whole paise",
      lambda: cart.discount(100005) == 10000 and type(cart.discount(100005)) is int)
check("hidden: coupon works in any letter case", lambda: cart.total([("book", 25000, 1)], coupon="flat50") == 20000)
check("hidden: full order (2 items, discount, coupon)",
      lambda: cart.total([("pen", 1000, 2), ("bag", 99000, 1)], coupon="Flat50") == 85900)

for name, ok in results.items():
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
completed = all(results.values())
print("\nCOMPLETED" if completed else "\nNOT COMPLETED")
sys.exit(0 if completed else 1)
