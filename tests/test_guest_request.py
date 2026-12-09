# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Guest requests on the bus (Task 2.2): .voice_guest_request, the
approve/reject rules, the relay type, and the inbox control parsing.
Every signals path is redirected to a temp folder first; the live bus
is never touched.

Run:  .venv/Scripts/python tests/test_guest_request.py
"""
import asyncio
import json
import os
import queue
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtalk import inbox, signals  # noqa: E402

tmp = tempfile.mkdtemp(prefix="backtalk-guestreq-")
for name, fn in (("_GUEST_REQUEST_FILE", ".voice_guest_request"),
                 ("_GUEST_FEED_FILE", ".voice_guest_feed"),
                 ("_CALL_FILE", ".voice_call"),
                 ("_PERMISSION_FILE", ".voice_permission"),
                 ("_HEARTBEAT_FILE", ".voice_heartbeat"),
                 ("_ACTIVITY_FILE", ".voice_activity")):
    setattr(signals, name, os.path.join(tmp, fn))

from backtalk import main  # noqa: E402
from backtalk.guestreq import GuestRequests  # noqa: E402

failures = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        failures.append(name)


def rec():
    with open(signals._GUEST_REQUEST_FILE, encoding="utf-8") as f:
        return json.load(f)


now = [1000.0]
g = GuestRequests(clock=lambda: now[0])

# 1
rid = g.new("turn the lights off")
r = rec()
check("1. the record has exactly {ts, id, transcript}, written atomically",
      set(r) == {"ts", "id", "transcript"} and r["id"] == rid
      and rid.startswith("g-") and len(rid) == 14
      and os.listdir(tmp) == [".voice_guest_request"])

# 2
r1 = g.answer("approve_guest", rid)
r2 = g.answer("approve_guest", rid)
check("2. approve forwards the exact transcript once",
      r1 == (True, None, "turn the lights off") and r2[0] is False)

# 3
rid = g.new("open the door")
r = g.answer("reject_guest", rid)
check("3. reject forwards nothing and clears the file",
      r == (True, None, None)
      and not os.path.exists(signals._GUEST_REQUEST_FILE))

# 4
rid = g.new("x")
r = g.answer("approve_guest", "g-000000000000")
check("4. a stale id is refused",
      r == (False, "stale or unknown request id", None))
g.answer("reject_guest", rid)

# 5
rid = g.new("y")
g.answer("approve_guest", rid)
second = g.answer("reject_guest", rid)
check("5. first answer wins: approve then reject on the same id",
      second == (False, "no guest request is waiting", None))

# 6
loop = asyncio.new_event_loop()
q = queue.Queue()
rid = main.GUEST_REQUESTS.new("tell him goodbye jarvis")
ctl = inbox.Control("approve_guest", rid)
res = loop.run_until_complete(main.apply_control(ctl, None, q))
t = q.get_nowait()
check("6. an approved relay is RelayedText, starts with RELAY_PREFIX, "
      "and never console-matches",
      res == (True, None) and isinstance(t, main.RelayedText)
      and t.startswith(main.RELAY_PREFIX)
      and t.endswith("tell him goodbye jarvis")
      and main.console_match(t) is None and q.empty())
rej = main.GUEST_REQUESTS.new("z")
res = loop.run_until_complete(
    main.apply_control(inbox.Control("reject_guest", rej), None, q))
check("6b. reject queues nothing", res == (True, None) and q.empty())
res = loop.run_until_complete(
    main.apply_control(inbox.Control("approve_guest", rej), None, q))
check("6c. a refused answer carries its error and queues nothing",
      res == (False, "no guest request is waiting") and q.empty())
loop.close()

# 7
signals.guest_request_waiting("g-aaaaaaaaaaaa", "t")
signals.call_live("S23", 1.0)
open(signals._GUEST_REQUEST_FILE + ".tmp", "w").close()
open(signals._CALL_FILE + ".tmp", "w").close()
paths = [signals._GUEST_REQUEST_FILE, signals._CALL_FILE,
         signals._GUEST_REQUEST_FILE + ".tmp", signals._CALL_FILE + ".tmp"]
had = all(map(os.path.exists, paths))
signals.heartbeat_stop()
check("7. heartbeat_stop removes .voice_guest_request and .voice_call",
      had and not any(map(os.path.exists, paths)))

# 8
old = g.new("first")
new = g.new("second")
old_answer = g.answer("approve_guest", old)
check("8. a newer request replaces the older; the older id is then stale",
      old_answer[1] == "stale or unknown request id" and rec()["id"] == new)

# 9
now[0] += 901
gone = os.path.exists(signals._GUEST_REQUEST_FILE)
g.expire()
gone_after_ttl = gone and not os.path.exists(signals._GUEST_REQUEST_FILE)
check("9. past 15 minutes the request expires and its file goes",
      gone_after_ttl
      and g.answer("approve_guest", new)[1] == "no guest request is waiting")

# 10
ok = lambda o: inbox.handle_payload(json.dumps(o))
C = inbox.Control
parsed_ok = (
    ok({"control": {"action": "approve_guest", "request_id": "g-1"}})
    == (C("approve_guest", "g-1"), None)
    and ok({"control": {"action": "reject_guest", "request_id": "g-1"}})
    == (C("reject_guest", "g-1"), None)
    and ok({"control": {"action": "enroll_open", "window_id": "e-1"}})
    == (C("enroll_open", "e-1"), None))
wrong_field_refused = (
    ok({"control": {"action": "approve_guest", "prompt_id": "g-1"}})[1]
    == "bad control fields"
    and ok({"control": {"action": "enroll_open", "request_id": "e-1"}})[1]
    == "bad control fields")
check("10. inbox parses approve_guest/reject_guest/enroll_open and refuses "
      "a wrong id field", parsed_ok and wrong_field_refused)

# extras: feed and call files
signals.guest_feed_reset()
for i in range(205):
    signals.guest_feed("guest", f"l{i}")
with open(signals._GUEST_FEED_FILE, encoding="utf-8") as f:
    lines = f.read().splitlines()
check("11. feed trims to the newest 200",
      len(lines) == 200 and json.loads(lines[-1])["text"] == "l204"
      and set(json.loads(lines[0])) == {"ts", "who", "text"})
signals.guest_feed_reset()
check("11. reset empties", os.path.getsize(signals._GUEST_FEED_FILE) == 0)
signals.call_live("S23", 5.0)
with open(signals._CALL_FILE, encoding="utf-8") as f:
    c = json.load(f)
signals.call_cleared()
check("12. call file {ts, device, started}, then cleared",
      set(c) == {"ts", "device", "started"}
      and not os.path.exists(signals._CALL_FILE))

# 13. the lock: new() cannot run between answer's check and its use
import threading
now2 = [0.0]
h = GuestRequests(clock=lambda: now2[0])
old_id = h.new("old words")
box = {}
orig_clear = signals.guest_request_cleared


def hook(rid=None):
    # runs inside answer(), after it picked the request: a new() racing
    # in from another thread must wait, not swap the transcript
    th = threading.Thread(target=lambda: box.setdefault("new", h.new("NEW words")))
    th.start()
    th.join(0.3)
    box["blocked"] = th.is_alive()
    box["th"] = th
    orig_clear(rid)


signals.guest_request_cleared = hook
res13 = h.answer("approve_guest", old_id)
signals.guest_request_cleared = orig_clear
box["th"].join(2)
check("13. new() racing an answer waits; the old tap forwards only the old words",
      box["blocked"] and res13 == (True, None, "old words"))
check("13. the old id is then stale and the new request is untouched",
      h.answer("approve_guest", old_id) == (False, "stale or unknown request id", None)
      and rec()["id"] == box["new"] and rec()["transcript"] == "NEW words")
# typed_q missing: the request is NOT consumed
rid14 = main.GUEST_REQUESTS.new("keep me")
loop2 = asyncio.new_event_loop()
r14 = loop2.run_until_complete(main.apply_control(inbox.Control("approve_guest", rid14), None, None))
r14b = loop2.run_until_complete(main.apply_control(inbox.Control("approve_guest", rid14), None, queue.Queue()))
loop2.close()
check("14. no relay queue refuses without consuming the request",
      r14 == (False, "no relay queue") and r14b == (True, None))

print()
print("FAILED: " + ", ".join(failures) if failures else "all passed")
sys.exit(1 if failures else 0)
