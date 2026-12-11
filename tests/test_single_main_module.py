"""`python -m backtalk.main` must run ONE copy of main.py.

Started that way, main.py executes as `__main__`, and call.py's
`from backtalk import main` imports it a second time as `backtalk.main`.
The call publishes itself in that copy's CURRENT_CALL while the kid mode
control read the `__main__` copy, so a live call answered "no call is
live" (2026-12-10). The `__main__` block hands off to the package copy.
"""
import subprocess
import sys
import textwrap

SCRIPT = textwrap.dedent("""
    import runpy, socket, sys
    import backtalk.main as pkg
    # the fresh __main__ copy must never start a voice line: hold the
    # single-instance port so its own main() exits 1 instead
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", pkg._INSTANCE_PORT))
        s.listen(1)
    except OSError:
        pass                      # a live voice line holds it already
    called = []
    pkg.main = lambda: called.append(1)
    try:
        runpy.run_module("backtalk.main", run_name="__main__")
    except SystemExit as e:
        print("exit", e.code)
    print("called", len(called))
""")

out = subprocess.run([sys.executable, "-c", SCRIPT],
                     capture_output=True, text=True, timeout=120)
ok = "called 1" in out.stdout
print(("PASS" if ok else "FAIL") + "  1. the __main__ block runs the package copy's main()")
if not ok:
    print("   " + (out.stdout + out.stderr).strip().replace("\n", "\n   "))
print()
print("ALL PASS" if ok else "FAILED: 1")
sys.exit(0 if ok else 1)
