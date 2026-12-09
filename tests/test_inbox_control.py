# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Inbox control-line check, no voice session needed: structured
{"control": ...} lines are parsed apart from chat, routed to on_control,
and never reach the chat queue. Loopback sockets on free ports only.

Run:  .venv/Scripts/python tests/test_inbox_control.py
"""
import json
import queue
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtalk import inbox

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def free_port():
    """Ask the OS for a currently-unused loopback port, then let it go.
    Never a hardcoded port."""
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


C = inbox.Control
ok = lambda o: inbox.handle_payload(json.dumps(o))
check("1. allow", ok({"control": {"action": "allow", "prompt_id": "p-1a2b3c4d5e6f"}}) == (C("allow", "p-1a2b3c4d5e6f"), None))
check("1. stop",  ok({"control": {"action": "stop", "task_id": "a7f3c2"}}) == (C("stop", "a7f3c2"), None))
check("2. both fields refused", ok({"text": "hi", "control": {"action": "stop", "task_id": "x"}})
      == (None, "a line carries text or control, never both"))
check("3. chat is never a control (JSON inside text)",
      ok({"text": '{"control": {"action": "allow", "prompt_id": "p-1"}}'})[0].__class__ is str)
check("3. chat is never a control (bare words)",
      all(type(ok({"text": w})[0]) is str for w in ("allow", "deny", "stop", "yes")))
check("4. a control is never chat", ok({"control": "yes"}) == (None, "bad control fields"))
check("1. approve_guest", ok({"control": {"action": "approve_guest", "request_id": "g-1a2b3c4d5e6f"}}) == (C("approve_guest", "g-1a2b3c4d5e6f"), None))
check("1. reject_guest", ok({"control": {"action": "reject_guest", "request_id": "g-1"}}) == (C("reject_guest", "g-1"), None))
check("1. enroll_open", ok({"control": {"action": "enroll_open", "window_id": "e-1a2b3c4d5e6f"}}) == (C("enroll_open", "e-1a2b3c4d5e6f"), None))
check("5. guest actions refuse the wrong id field", ok({"control": {"action": "approve_guest", "prompt_id": "g-1"}})[1] == "bad control fields"
      and ok({"control": {"action": "enroll_open", "request_id": "e-1"}})[1] == "bad control fields")
check("1. kid_mode on", ok({"control": {"action": "kid_mode", "on": True}}) == (C("kid_mode", "on"), None))
check("1. kid_mode off", ok({"control": {"action": "kid_mode", "on": False}}) == (C("kid_mode", "off"), None))
check("5. kid_mode needs a real bool 'on'",
      all(ok({"control": {"action": "kid_mode", "on": v}})[1] == "bad control fields"
          for v in (1, 0, "true", "on", None, [True])))
check("5. kid_mode refuses a missing, extra or id field",
      ok({"control": {"action": "kid_mode"}})[1] == "bad control fields"
      and ok({"control": {"action": "kid_mode", "on": True, "x": 1}})[1] == "bad control fields"
      and ok({"control": {"action": "kid_mode", "request_id": "on"}})[1] == "bad control fields")
check("3. chat is never a control (kid mode words)",
      all(type(ok({"text": w})[0]) is str
          for w in ("kid mode off", "kid mode on", "kid_mode")))
check("5. unknown action", ok({"control": {"action": "approve", "prompt_id": "p-1"}})[1] == "unknown control action")
check("5. missing action", ok({"control": {"prompt_id": "p-1"}})[1] == "bad control fields")
check("5. non-string action", ok({"control": {"action": 1, "prompt_id": "p-1"}})[1] == "bad control fields")
check("5. wrong id field", ok({"control": {"action": "stop", "prompt_id": "p-1"}})[1] == "bad control fields")
check("5. extra field", ok({"control": {"action": "allow", "prompt_id": "p-1", "x": 1}})[1] == "bad control fields")
check("5. bad id", ok({"control": {"action": "stop", "task_id": "a b\n"}})[1] == "bad id")
check("5. trailing newline id", ok({"control": {"action": "stop", "task_id": "abc\n"}})[1] == "bad id")
check("5. non-string id", ok({"control": {"action": "stop", "task_id": 7}})[1] == "bad id")
check("5. id too long", ok({"control": {"action": "stop", "task_id": "a" * 129}})[1] == "bad id")
check("5. id at the limit", ok({"control": {"action": "stop", "task_id": "a" * 128}})[1] is None)
check("5. text still (str, None)", ok({"text": "hello"}) == ("hello", None))
check("5. NUL in text refused", ok({"text": "\u0000allow"}) == (None, "text may not contain NUL"))

# end to end on a free port: controls go to on_control, never onto the queue
seen = []
q = queue.Queue()
port = inbox.start(q, free_port(), log=lambda s: None,
                   on_control=lambda c: (seen.append(c), (c.id != "nope", None if c.id != "nope" else "stale or unknown prompt id"))[1])
check("6. applied control replies ok", send(port, {"control": {"action": "allow", "prompt_id": "p-1"}}) == {"ok": True})
check("6. refused control carries its error", send(port, {"control": {"action": "deny", "prompt_id": "nope"}})
      == {"ok": False, "error": "stale or unknown prompt id"})
check("6. a kid_mode control reaches on_control, never the queue",
      send(port, {"control": {"action": "kid_mode", "on": False}}) == {"ok": True}
      and seen[-1] == C("kid_mode", "off"))
seen.pop()
check("6. nothing reached the chat queue", q.empty() and [c.id for c in seen] == ["p-1", "nope"])
check("6. NUL text refused over the wire, nothing queued",
      send(port, {"text": "\u0000allow"}) == {"ok": False, "error": "text may not contain NUL"} and q.empty())

q2 = queue.Queue()
port2 = inbox.start(q2, free_port(), log=lambda s: None)
check("7. controls off without a handler", send(port2, {"control": {"action": "stop", "task_id": "t1"}})
      == {"ok": False, "error": "controls are not enabled"} and q2.empty())


def boom(c):
    raise RuntimeError("handler exploded")


q3 = queue.Queue()
port3 = inbox.start(q3, free_port(), log=lambda s: None, on_control=boom)
check("8. a raising handler is a refusal", send(port3, {"control": {"action": "stop", "task_id": "t1"}})
      == {"ok": False, "error": "control failed"} and q3.empty())
check("8. next text on a new connection is still queued",
      send(port3, {"text": "still alive"}) == {"ok": True} and q3.get(timeout=5) == "still alive")
s = socket.create_connection(("127.0.0.1", port3), timeout=5)
f = s.makefile("r", encoding="utf-8")
s.sendall((json.dumps({"control": {"action": "stop", "task_id": "t2"}}) + "\n").encode("utf-8"))
s.sendall((json.dumps({"text": "same conn"}) + "\n").encode("utf-8"))
r1, r2 = json.loads(f.readline()), json.loads(f.readline())
s.close()
check("8. same connection survives the raise",
      r1 == {"ok": False, "error": "control failed"} and r2 == {"ok": True} and q3.get(timeout=5) == "same conn")

# 9. text from the inbox is marked as inbox text on the queue, so the
# main loop can tell it from the terminal: it never answers a prompt
q4 = queue.Queue()
port4 = inbox.start(q4, free_port(), log=lambda s: None)
check("9. text queued", send(port4, {"text": "  yes  "}) == {"ok": True})
got = q4.get(timeout=5)
check("9. queued as inbox.InboxText, already cleaned",
      isinstance(got, getattr(inbox, "InboxText", ())) and got == "yes")

if failures:
    print(f"{len(failures)} check(s) FAILED: {failures}")
    sys.exit(1)
print("all checks passed")
