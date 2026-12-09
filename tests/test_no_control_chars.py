# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""No stray control characters in the source.

A Windows path written through an inline Python string once turned
"\\backtalk\\voiceprint" into a backspace and a vertical tab inside a
comment (\\b and \\v are escapes). Nothing in backtalk/*.py or tests/*.py
may carry a byte in [\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f]: tab, LF and CR only.

Run:  .venv/Scripts/python tests/test_no_control_chars.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BAD = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]")

files = sorted(list((ROOT / "backtalk").glob("*.py"))
               + list((ROOT / "tests").glob("*.py")))
hits = []
for path in files:
    for n, line in enumerate(path.read_bytes().split(b"\n"), 1):
        m = BAD.search(line)
        if m:
            hits.append(f"{path.relative_to(ROOT)}:{n} byte "
                        f"0x{m.group()[0]:02x}")

ok = bool(files) and not hits
print(("ok   " if ok else "FAIL ")
      + f"no control characters in {len(files)} source files")
for h in hits:
    print("   " + h)
print()
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
