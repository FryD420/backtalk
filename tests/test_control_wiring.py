# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Control wiring check, no voice session needed: a fake brain stands in
for WarmBrain, a real loop runs the handler, and a real loopback socket
carries one control end to end.

Asserts:
  1. stop routes to brain.stop_task with the id
  2. allow with nothing waiting is refused through the same path
  3. a wedged apply times out instead of hanging the inbox thread
  4. boot_controls only starts the inbox with controls on: it never
     clears the prompt file (a real prompt raised by a background agent
     during the resume recap must survive it)
  5. port 0 still means off
  6. amain clears a stale prompt left by a crash BEFORE the heartbeat
     starts, so no face ever sees a phantom prompt beside a live
     heartbeat, and before the brain exists to call the gate

Run:  .venv/Scripts/python tests/test_control_wiring.py
"""
import ast
import asyncio
import inspect
import json
import os
import queue
import socket
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtalk import inbox, main

failures = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        failures.append(name)


def free_port():
    """Ask the OS for a currently-unused loopback port, then let it go.
    Never a hardcoded port: a real session could be listening on one."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def send(port, obj):
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    s.sendall((json.dumps(obj) + "\n").encode("utf-8"))
    reply = s.makefile("r", encoding="utf-8").readline()
    s.close()
    return json.loads(reply)


# Never touch the live bus: point the permission file at a temp folder
# before anything can call permission_cleared.
tmp = tempfile.mkdtemp()
main.signals._PERMISSION_FILE = os.path.join(tmp, ".voice_permission")


class B:
    def __init__(self):
        self.stops = []

    async def stop_task(self, tid):
        self.stops.append(tid)
        return (True, None)


async def scenario():
    b = B()
    loop = asyncio.get_running_loop()
    h = main.make_control_handler(loop, b)
    main._PERM["fut"] = None
    main._PERM["id"] = None

    check("1. stop routes to brain.stop_task with the id",
          await asyncio.to_thread(h, inbox.Control("stop", "a7f3"))
          == (True, None) and b.stops == ["a7f3"])
    check("2. allow with nothing waiting is refused through the same path",
          await asyncio.to_thread(h, inbox.Control("allow", "p-x"))
          == (False, "no permission prompt is waiting"))

    async def slow(tid):
        await asyncio.sleep(10)

    old = main.CONTROL_TIMEOUT_S
    b.stop_task = slow
    main.CONTROL_TIMEOUT_S = 0.2
    try:
        check("3. a wedged apply times out, never hangs the inbox thread",
              await asyncio.to_thread(h, inbox.Control("stop", "t"))
              == (False, "timed out applying the control"))
    finally:
        main.CONTROL_TIMEOUT_S = old

    # 4: boot_controls leaves the prompt file alone, controls are on
    main._PERM["fut"] = None
    main._PERM["id"] = None
    with open(main.signals._PERMISSION_FILE, "w") as f:
        f.write('{"id": "p-real"}')
    port = main.boot_controls(loop, b, queue.Queue(), free_port())
    check("4. boot_controls never clears the prompt file",
          os.path.exists(main.signals._PERMISSION_FILE))
    check("4. controls are on",
          await asyncio.to_thread(
              send, port, {"control": {"action": "allow",
                                       "prompt_id": "p-x"}})
          == {"ok": False, "error": "no permission prompt is waiting"})
    check("5. port 0 still means off",
          main.boot_controls(loop, b, queue.Queue(), 0) is None)


asyncio.run(scenario())


def amain_call_lines(name):
    """Line numbers, inside amain's own body, of calls to signals.<name>."""
    tree = ast.parse(inspect.getsource(main))
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.AsyncFunctionDef) and n.name == "amain")
    return sorted(n.lineno for n in ast.walk(fn)
                  if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)
                  and n.func.attr == name
                  and isinstance(n.func.value, ast.Name)
                  and n.func.value.id == "signals")


cleared = amain_call_lines("permission_cleared")
beats = amain_call_lines("heartbeat_start")
check("6. amain clears the stale prompt before the heartbeat starts",
      bool(cleared) and bool(beats) and cleared[0] < beats[0])

if failures:
    print("FAILED:", failures)
    sys.exit(1)
print("all checks passed")
