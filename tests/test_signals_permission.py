# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""signals.permission_waiting / permission_cleared: the dashboard file for
a permission prompt that is waiting on the person.

Why this exists. A face (the GUI, the phone) has to show the prompt that
the voice line is asking out loud, and answer it by id. .voice_permission
holds exactly one JSON record while a prompt waits and is gone otherwise.

Asserts:
  1. the record has exactly {ts, id, tool, what, detail, from_bg}
  2. it is written atomically (no temp file left behind)
  3. clearing a different id leaves the file
  4. clearing its own id removes it
  5. clearing with no id removes whatever is there
  6. a clean exit (heartbeat_stop) removes a waiting prompt
  7. like every bus write, it never raises (an unwritable path)
  8. a leftover .voice_permission.tmp (a write that died between the
     temp file and the replace) goes with the boot clear and the clean
     exit too

Every path is redirected into a temp folder BEFORE any write, so this
never touches the live bus files.

Run:  .venv/Scripts/python tests/test_signals_permission.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtalk import signals  # noqa: E402

failures = []


def check(name, ok):
    print(("  ok   " if ok else "  FAIL ") + name)
    if not ok:
        failures.append(name)


def main():
    tmp = tempfile.mkdtemp(prefix="backtalk-perm-")
    path = os.path.join(tmp, ".voice_permission")
    signals._PERMISSION_FILE = path
    signals._HEARTBEAT_FILE = os.path.join(tmp, ".voice_heartbeat")
    signals._ACTIVITY_FILE = os.path.join(tmp, ".voice_activity")

    signals.permission_waiting("p-aaaaaaaaaaaa", "Bash",
                               "run a git command in the terminal",
                               "run a command: git push", False)
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    check("1. exact keys",
          set(rec) == {"ts", "id", "tool", "what", "detail", "from_bg"})
    check("1. values",
          rec["id"] == "p-aaaaaaaaaaaa" and rec["tool"] == "Bash"
          and rec["from_bg"] is False)
    check("2. written atomically (no temp file left)",
          os.listdir(tmp) == [".voice_permission"])
    signals.permission_cleared("p-bbbbbbbbbbbb")
    check("3. clearing another id leaves it", os.path.exists(path))
    signals.permission_cleared("p-aaaaaaaaaaaa")
    check("4. clearing its own id removes it", not os.path.exists(path))
    signals.permission_waiting("p-cccccccccccc", "Write", "w", "d", True)
    signals.permission_cleared()
    check("5. clearing with no id removes any", not os.path.exists(path))
    signals.permission_waiting("p-dddddddddddd", "Write", "w", "d", True)
    signals.heartbeat_stop()
    check("6. a clean exit removes a waiting prompt",
          not os.path.exists(path))

    stray = path + ".tmp"
    with open(stray, "w", encoding="utf-8") as f:
        f.write("{")
    signals.permission_cleared()
    check("8. the boot clear removes a leftover temp file",
          not os.path.exists(stray))
    with open(stray, "w", encoding="utf-8") as f:
        f.write("{")
    signals.heartbeat_stop()
    check("8. a clean exit removes a leftover temp file",
          not os.path.exists(stray))

    signals._PERMISSION_FILE = os.path.join(tmp, "no", "such", "dir",
                                            ".voice_permission")
    try:
        signals.permission_waiting("p-e", "Bash", "w", "d", False)
        signals.permission_cleared("p-e")
        signals.permission_cleared()
        signals.heartbeat_stop()
        ok = True
    except Exception:
        ok = False
    check("7. never raises on an unwritable path", ok)

    print()
    if failures:
        print(f"FAILED: {len(failures)}")
        for f in failures:
            print("  - " + f)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
