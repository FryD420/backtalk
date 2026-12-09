# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Voice ID and the phone line can never take the desktop voice line down
(Task 3.5 review, Important 1), and a replaced call's sends never reach
the newer connection (review item 3).

The REAL amain() boots three times, each with one thing broken:
  A. voiceid_accept is null        -> voice ID off, the line boots
  B. phone_line_port is "abc"      -> phone calls off, the line boots
  C. the PhoneCalls constructor raises -> phone calls off, the line boots
Each boot must reach its typed-input loop with a live heartbeat, log the
problem exactly once, and close cleanly on "goodbye jarvis".

Then PhoneLine.bind_current() on a real loopback line: senders bound to
call A return False and send nothing once call B has replaced it.

Fakes only at the edges (tests/fakes.py FakeClient, a fake mouth, key and
typed input). Every signals path and the brain's session file sit in a
temp dir. Free ports only, no audio, no model.

Run:  .venv/Scripts/python tests/test_call_boot.py
"""
import asyncio
import json
import os
import queue
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtalk import signals  # noqa: E402

tmp = tempfile.mkdtemp(prefix="backtalk-callboot-")
for _n in [n for n in dir(signals)
           if n.startswith("_") and n.endswith("_FILE")]:
    setattr(signals, _n,
            os.path.join(tmp, os.path.basename(getattr(signals, _n))))
signals._BH_STATE = ""
signals._BH_WAVE = ""
signals.static_start = lambda *a, **k: None
signals.static_stop = lambda *a, **k: None

import fakes  # noqa: E402
from fakes import FakeClient, FakeMouth, message_start  # noqa: E402
from fakes import text as ftext  # noqa: E402

import backtalk.brain as brain_mod  # noqa: E402
import backtalk.call as call_mod  # noqa: E402
import backtalk.main as main  # noqa: E402
from backtalk.config import CFG  # noqa: E402
from backtalk.phoneline import Decoder, PhoneLine, encode_json  # noqa: E402

failures = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name, flush=True)
    if not ok:
        failures.append(name)


def free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def full_answer(*sentences):
    def hook(cl, prompt):
        cl.consume(prompt)
        cl.push(message_start(), ftext(" ".join(sentences)), fakes.result())
    return hook


class Ducker:
    def speech_start(self):
        pass

    def speech_end(self, *a):
        pass

    def restore_now(self):
        pass


class Mouth(FakeMouth):
    def __init__(self):
        super().__init__()
        from backtalk.mouth import PcSink
        self.sink = PcSink()
        self.ducker = Ducker()

    def set_sink(self, sink):
        self.shut_up()
        self.sink = sink

    def shutdown(self):
        self.shut_up()

    def wait_done(self, timeout=None):
        while self.queue:
            self.finish()


class FakePTT:
    def __init__(self, key=None):
        self.presses = queue.Queue()
        PTTS.append(self)

    def wait_press(self):
        return self.presses.get()

    def is_held(self):
        return False


PTTS = []
TYPED = {}
LOGS = []

brain_mod.SESSION_FILE = os.path.join(tmp, ".backtalk_session")
brain_mod.ClaudeSDKClient = FakeClient
main.Mouth = Mouth
main.mouth_mod.start_warming = lambda: None
main.mouth_mod.wait_warm = lambda *a, **k: False
main.warm_ears = lambda: None
main.PTTListener = FakePTT
main.record_held = lambda is_held, **k: None
main._typed_reader = lambda q: TYPED.__setitem__("q", q)
main.QUIT_PHRASES = ["goodbye jarvis"]
_real_log = main.log
main.log = lambda line: (LOGS.append(str(line)), _real_log(line))
sys.argv = [sys.argv[0]]


class Boom(Exception):
    pass


class RaisingPhoneCalls:
    def __init__(self, *a, **k):
        raise Boom("phone line build failed")


BASE = dict(phone_barge_in=False, inbox_port=0,
            voiceprint_path=os.path.join(tmp, "voiceprint.json"),
            voiceid_accept=0.70, voiceid_reject=0.40,
            voiceid_min_speech_s=1.0, background_speech="off",
            resume_last_session=False, effort="", mic_mode="ptt",
            permission_mode="ask")


async def until(cond, limit=5.0):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if cond():
            return True
        await asyncio.sleep(0.01)
    return bool(cond())


async def boot(**cfg):
    """One amain() run: boot, look, quit. Returns what was seen."""
    CFG.update(BASE)
    CFG.update(cfg)
    TYPED.clear()
    LOGS.clear()
    FakeClient.instances.clear()
    FakeClient.on_query = full_answer("Ready.")
    task = asyncio.create_task(main.amain())
    up = await until(lambda: "q" in TYPED or task.done(), 10)
    await asyncio.sleep(0.1)
    seen = dict(up=up and not task.done(),
                heartbeat=os.path.exists(signals._HEARTBEAT_FILE),
                enrollment=main.ENROLLMENT["obj"])
    if task.done():
        seen["exc"] = repr(task.exception())
        return seen
    TYPED["q"].put("goodbye jarvis")
    try:
        await asyncio.wait_for(task, 10)
        seen["clean_exit"] = True
    except Exception as e:
        seen["clean_exit"] = repr(e)
    for p in PTTS:
        p.presses.put(True)           # release the key waiter thread
    PTTS.clear()
    seen["logs"] = list(LOGS)
    return seen


async def boots():
    out = {}
    out["A"] = await boot(phone_line_port=free_port(), voiceid_accept=None)
    out["B"] = await boot(phone_line_port="abc")
    real = call_mod.PhoneCalls
    call_mod.PhoneCalls = RaisingPhoneCalls
    try:
        out["C"] = await boot(phone_line_port=free_port())
    finally:
        call_mod.PhoneCalls = real
    return out


def _watchdog():
    time.sleep(120)
    print("FAIL watchdog: a boot hung for 120 s", flush=True)
    os._exit(2)


threading.Thread(target=_watchdog, daemon=True).start()
try:
    R = asyncio.run(boots())
except BaseException:
    import traceback
    traceback.print_exc()
    print("FAILED: the boots raised", flush=True)
    os._exit(1)


def ok_boot(r):
    return (r.get("up") and r.get("heartbeat")
            and r.get("clean_exit") is True)


A, B, C = R["A"], R["B"], R["C"]
for k, r in R.items():
    if not ok_boot(r):
        print(f"   {k}: {({x: y for x, y in r.items() if x != 'logs'})}")
check("1. a null voiceid_accept: the desktop line still boots, heartbeat "
      "live, closes cleanly; voice ID off (no enrollment), logged once",
      ok_boot(A) and A["enrollment"] is None
      and sum("voice ID is off" in x for x in A["logs"]) == 1)
check("2. phone_line_port 'abc': the desktop line still boots, phone calls "
      "off, logged once",
      ok_boot(B) and sum("phone calls are off" in x for x in B["logs"]) == 1
      and B["enrollment"] is not None)
check("3. a PhoneCalls constructor that raises: the desktop line still "
      "boots, phone calls off, logged once",
      ok_boot(C) and sum("phone calls are off" in x
                         for x in C["logs"]) == 1)


# ---- bound senders: a replaced call's frames go nowhere -----------------
class Client:
    def __init__(self, port):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        self.got = []
        self._dec = Decoder()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            while True:
                data = self.sock.recv(65536)
                if not data:
                    return
                for kind, payload in self._dec.feed(data):
                    if kind == 1:
                        self.got.append(json.loads(payload))
        except OSError:
            pass


def wait(cond, limit=3.0):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return bool(cond())


bound = []
line = None


def on_start(device, token=None):
    bound.append(line.bind_current())


line = PhoneLine(free_port(), on_start, lambda *a: None, lambda *a: None,
                 lambda *a: None, log=lambda *a: None)
port = line.start()
a = Client(port)
a.sock.sendall(encode_json({"call": "start", "device": "A"}))
wait(lambda: len(bound) == 1)
a_json, a_audio = bound[0]
first = a_json({"state": "idle"})
wait(lambda: {"state": "idle"} in a.got)
b = Client(port)
b.sock.sendall(encode_json({"call": "start", "device": "B"}))
wait(lambda: len(bound) == 2)
time.sleep(0.1)
import numpy as np  # noqa: E402
late_json = a_json({"state": "speaking"})
late_audio = a_audio(1, np.zeros(320, np.int16))
b_json, _ = bound[1]
b_ok = b_json({"state": "thinking"})
wait(lambda: {"state": "thinking"} in b.got)
time.sleep(0.1)
check("4. senders bound to a replaced call return False and never reach "
      "the newer connection",
      first is True and late_json is False and late_audio is False
      and b_ok is True and {"state": "speaking"} not in b.got
      and {"state": "thinking"} in b.got)
line.stop()
time.sleep(0.1)
try:
    socket.create_connection(("127.0.0.1", port), timeout=1).close()
    refused = False
except OSError:
    refused = True
check("5. PhoneLine.stop() ends the call and stops listening",
      refused and wait(lambda: b.got[-1:] == [{"call": "ended",
                                                "reason": "shutdown"}]))



# ---- caller lines waiting at hang-up are filed, never lost --------------
class _Floor:
    def active(self):
        return True                     # a desk reply is playing


class _Line:
    def __init__(self, *a, **k):
        pass

    def start(self):
        return None

    def close_current(self, reason, token=None):
        pass


class _Call:
    live = True
    ended_reason = None

    async def end(self, reason):
        self.live = False
        self.ended_reason = reason


def unspoken_lines():
    try:
        with open(signals._UNSPOKEN_FILE, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]
    except FileNotFoundError:
        return []


async def pending_case():
    pc = call_mod.PhoneCalls(0, mouth=Mouth(), floor=_Floor(), turns=None,
                             make_handle=None, verifier=None,
                             enrollment=None, requests=None,
                             line_factory=_Line)
    pc.loop = asyncio.get_running_loop()
    c = _Call()
    pc.call, pc.phone_sink = c, object()
    n0 = len(unspoken_lines())
    for i in range(call_mod.PENDING_MAX + 3):
        pc._say(f"Line {i}.")
    await asyncio.sleep(0.15)          # the flusher waits: desk busy
    waiting = list(pc._pending)
    await pc._finish(c, "hangup")
    await asyncio.sleep(0.1)
    return waiting, unspoken_lines()[n0:], pc._pending

waiting, filed, left = asyncio.run(pending_case())
sup = [u for u in filed if u["reason"] == "superseded"]
drop = [u for u in filed if u["reason"] == "call_dropped"]
check("6. at most PENDING_MAX caller lines wait; the oldest overflow is "
      "filed as superseded",
      len(waiting) == call_mod.PENDING_MAX
      and [u["text"] for u in sup] == ["Line 0.", "Line 1.", "Line 2."])
check("7. caller lines still waiting at hang-up go to .voice_unspoken as "
      "call_dropped, nothing left behind",
      len(drop) == 1 and drop[0]["text"].startswith("Line 3.")
      and drop[0]["text"].endswith(f"Line {call_mod.PENDING_MAX + 2}.")
      and left == [])

print()
print("FAILED: " + ", ".join(failures) if failures else "ALL PASS",
      flush=True)
os._exit(1 if failures else 0)
