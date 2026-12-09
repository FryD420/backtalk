# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The whole-branch review's fix wave (phone-voice, Plan 1 desktop).

  1. A call starting while a desk reply is thinking or playing leaves
     that reply on the PC: nothing cut, the sink not moved. Verified
     Joe on the phone (claim) still takes the floor.
  2. .voice_guest_feed is emptied at boot (before the heartbeat) and
     removed, with its .tmp, by heartbeat_stop().
  4. A connection carries its own token through PhoneLine's callbacks:
     an old connection's close arriving after a newer call started
     never ends the newer call, and close_current(reason, token) only
     closes the call it names.
  5. The phone utterance is verified on the executor (inside the
     listen), never awaited from amain's branch: a slow first model
     load cannot hold up a desk key press. Still fail closed.
  6. A guest reply's <<...>> stage directions never reach the mouth
     (so never .voice_direction); <<pass_to_boss>> still raises a card.
  7. Only the call's own turns are forwarded as {"state": S}: a desk
     turn on the PC is not, and moving the mouth off the phone tells
     the phone "idle".

Fakes only (a fake line, mouth, floor, ears, verifier, guest brain);
real PhoneLine on free loopback ports for item 4. Every signals path is
in a temp dir. No audio hardware, no model, no SDK, nothing on disk.

Run:  .venv/Scripts/python tests/test_call_fixwave.py
"""
import asyncio
import inspect
import json
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtalk import signals  # noqa: E402

tmp = tempfile.mkdtemp(prefix="backtalk-fixwave-")
for _n in [n for n in dir(signals)
           if n.startswith("_") and n.endswith("_FILE")]:
    setattr(signals, _n,
            os.path.join(tmp, os.path.basename(getattr(signals, _n))))
signals._BH_STATE = ""
signals._BH_WAVE = ""
signals.static_start = lambda *a, **k: None
signals.static_stop = lambda *a, **k: None

from backtalk import call as call_mod  # noqa: E402
from backtalk import main  # noqa: E402
from backtalk.ears import Utterance  # noqa: E402
from backtalk.floor import Floor  # noqa: E402
from backtalk.guestreq import GuestRequests  # noqa: E402
from backtalk.phoneline import Decoder, PhoneLine, encode_json  # noqa: E402
from fakes import FakeMouth, Unspoken  # noqa: E402

failures = []
LOGS = []
call_mod.log = lambda line: LOGS.append(line)
main.QUIT_PHRASES = ["goodbye jarvis"]


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        failures.append(name)


def free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


async def until(cond, limit=3.0):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if cond():
            return True
        await asyncio.sleep(0.01)
    return bool(cond())


cwd_before = set(os.listdir(os.getcwd()))
tmp_before = set(os.listdir(tmp))


# ---- fakes for PhoneCalls ------------------------------------------------
class PcSinkStub:
    pass


class PhoneSinkStub:
    def __init__(self, send_audio, send_json):
        self.send_json = send_json


class Mouth:
    def __init__(self):
        self.sink = PcSinkStub()
        self.speaking = False
        self.sets = []
        self.said = []

    def set_sink(self, s):
        self.sets.append(s)
        self.sink = s

    def say(self, t):
        self.said.append(t)


class DeskFloor:
    fg_token = 0

    def __init__(self):
        self.is_active = False
        self.silenced = []

    def active(self):
        return self.is_active

    def silence(self, reason):
        self.silenced.append(reason)
        self.is_active = False


class Turns:
    busy = False


class Line:
    """PhoneLine's shape for PhoneCalls: records bindings and closes."""
    last = None

    def __init__(self, port, on_start, on_audio, on_control, on_close,
                 log=None):
        self.bindings = []           # one list of sent JSON per call
        self.closed = []
        Line.last = self

    def start(self):
        return None

    def stop(self, reason="shutdown"):
        pass

    def bind_current(self):
        sent = []
        self.bindings.append(sent)
        return (lambda obj: sent.append(obj) or True,
                lambda seq, pcm: True)

    def close_current(self, reason, token=None):
        self.closed.append((reason, token))


class StubEars:
    """Hands back the queued utterances, then waits for the abort."""

    def __init__(self, utts=()):
        self.in_utterance = False
        self.utts = list(utts)

    def endpoint(self, source, gate=None, timeout_s=None, abort=None):
        if self.utts:
            return self.utts.pop(0)
        while not (abort and abort()):
            time.sleep(0.01)
        return None


def utt():
    # in memory only; never written anywhere
    return Utterance(pcm=np.ones(16000, np.int16), opened_at=1.0,
                     speech_s=1.5)


HANDLED = []


def make_handle(end_hook):
    async def handle(text, spoke_from=None, source="local"):
        HANDLED.append((text, source))
        return True
    return handle


def make_pc(mouth=None, floor=None, turns=None, verifier=None, ears=None,
            transcribe_fn=None):
    return call_mod.PhoneCalls(
        0, mouth=mouth or Mouth(), floor=floor or DeskFloor(),
        turns=turns or Turns(), make_handle=make_handle,
        verifier=verifier, enrollment=None, requests=GuestRequests(),
        barge_in=False, ears_factory=lambda: ears or StubEars(),
        transcribe_fn=transcribe_fn or (lambda pcm: ""),
        sink_factory=PhoneSinkStub, line_factory=Line)


def line_start(pc, device, token):
    # the old callback took no token: call it the old way so the RED run
    # fails on behaviour, not on a TypeError
    try:
        pc._on_start(device, token)
    except TypeError:
        pc._on_start(device)


def line_close(pc, reason, token):
    try:
        pc._on_close(reason, token)
    except TypeError:
        pc._on_close(reason)


def states(sent):
    return [m["state"] for m in sent if "state" in m]


# ---- 1 + 7: a call starting beside a desk reply ---------------------------
async def begin_beside_desk(desk):
    m, f, t = Mouth(), DeskFloor(), Turns()
    if desk == "playing":
        f.is_active = True
        m.speaking = True
    elif desk == "thinking":
        t.busy = True
    pc = make_pc(m, f, t)
    pc.start(asyncio.get_running_loop())
    pc_sink = m.sink
    line_start(pc, "S23", 1)
    await until(lambda: pc.call is not None)
    await asyncio.sleep(0.05)
    sent = Line.last.bindings[-1]
    out = dict(on_pc=m.sink is pc_sink, silenced=list(f.silenced),
               sets=len(m.sets))
    # the desk turn's own states, while its reply is on the PC
    signals.set_state("thinking")
    signals.set_state("speaking")
    out["desk_states"] = states(sent)
    # the desk reply finishes; verified Joe on the phone takes the mouth
    f.is_active = m.speaking = False
    t.busy = False
    pc._claim()
    out["claimed"] = m.sink is pc.phone_sink
    signals.set_state("thinking")
    out["call_states"] = states(sent)
    # a PTT press at the desk: the mouth goes back to the PC
    pc.desk_turn()
    out["after_desk_turn"] = states(sent)
    signals.set_state("thinking")
    out["after_desk_thinking"] = states(sent)
    signals.set_state("idle")
    await pc.shutdown()
    return out


# ---- 4: the connection token ------------------------------------------------
async def token_race():
    pc = make_pc()
    pc.start(asyncio.get_running_loop())
    line_start(pc, "A", 1)
    await until(lambda: pc.call is not None and pc.call.device == "A")
    line_start(pc, "B", 2)
    await until(lambda: pc.call is not None and pc.call.device == "B")
    await asyncio.sleep(0.05)
    call_b, src_b = pc.call, pc.source
    # A's close arrives late (its reader thread lost the race to B's start)
    line_close(pc, "hangup", 1)
    await asyncio.sleep(0.15)
    out = dict(b_live=pc.call is call_b and call_b.live,
               b_src_open=not src_b._closed)
    # B quits: the line is told to close B's connection by its token
    await call_b.end("quit")
    await until(lambda: pc.call is None)
    await asyncio.sleep(0.05)
    out["closed"] = list(Line.last.closed)
    await pc.shutdown()
    return out


class Client:
    def __init__(self, port, device):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        self.got = []
        self._dec = Decoder()
        threading.Thread(target=self._read, daemon=True).start()
        self.sock.sendall(encode_json({"call": "start", "device": device}))

    def _read(self):
        try:
            while True:
                data = self.sock.recv(65536)
                if not data:
                    break
                for kind, payload in self._dec.feed(data):
                    if kind == 1:
                        self.got.append(json.loads(payload))
        except OSError:
            pass

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def wait(cond, limit=3.0):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return bool(cond())


def line_tokens():
    starts, closes, controls = [], [], []
    line = PhoneLine(free_port(),
                     lambda d, t=None: starts.append((d, t)),
                     lambda *a: None,
                     lambda m, t=None: controls.append((m, t)),
                     lambda r, t=None: closes.append((r, t)),
                     log=lambda *a: None)
    port = line.start()
    a = Client(port, "A")
    wait(lambda: len(starts) == 1)
    b = Client(port, "B")
    wait(lambda: len(starts) == 2 and len(closes) == 1)
    tok_a, tok_b = starts[0][1], starts[1][1]
    b.sock.sendall(encode_json({"enroll": "car"}))
    wait(lambda: controls)
    # a late quit for A must not close B
    try:
        line.close_current("quit", tok_a)
    except TypeError:
        line.close_current("quit")
    time.sleep(0.15)
    b_up = not any(m.get("call") == "ended" for m in b.got)
    n_closes = len(closes)
    line.close_current("quit", tok_b) if tok_b is not None else None
    wait(lambda: {"call": "ended", "reason": "quit"} in b.got)
    out = dict(tok_a=tok_a, tok_b=tok_b, closes=list(closes),
               controls=list(controls), b_up=b_up, n_closes=n_closes,
               b_got=list(b.got))
    line.stop()
    a.close()
    b.close()
    return out


# ---- 5: the verify runs on the executor -------------------------------------
class SlowVerifier:
    def __init__(self, verdict="match", boom=False):
        self.calls = []
        self.verdict = verdict
        self.boom = boom

    def assess(self, pcm, speech_s):
        self.calls.append(threading.current_thread() is threading.main_thread())
        time.sleep(0.4)              # a first model load, say
        if self.boom:
            raise RuntimeError("model went away")
        return self.verdict, None


async def verify_off_loop(boom):
    HANDLED.clear()
    v = SlowVerifier(boom=boom)
    ears = StubEars([utt()])
    pc = make_pc(verifier=v, ears=ears,
                 transcribe_fn=lambda pcm: "what's on today")
    pc.start(asyncio.get_running_loop())
    line_start(pc, "S23", 1)
    await until(lambda: pc.call is not None)
    await asyncio.sleep(0.05)
    fut = pc.waiter()
    await asyncio.wait_for(asyncio.shield(fut), 3)
    t0 = time.monotonic()
    await pc.on_done(fut)
    branch_s = time.monotonic() - t0
    out = dict(branch_s=branch_s, calls=list(v.calls),
               handled=list(HANDLED))
    await pc.shutdown()
    return out


# ---- 6: guest stage directions ---------------------------------------------
class DirGuest:
    script = ["Sure thing <<smile>>.", "Let me think. <<look_up>>",
              "I will pass that to the boss. <<pass_to_boss>>"]

    def __init__(self):
        self.asked = []

    async def ask_stream(self, text):
        self.asked.append(text)
        for s in self.script:
            await asyncio.sleep(0)
            yield s

    async def stop(self):
        pass


async def guest_directions():
    mouth = FakeMouth()
    dirs_seen = []
    orig = mouth.say_chunk

    def say_chunk(text, directions=None):
        dirs_seen.append(directions)
        return orig(text, directions)
    mouth.say_chunk = say_chunk
    floor = Floor(mouth, unspoken=Unspoken(), heard=lambda *a: None,
                  cfg={"background_speech": "off"}, logf=lambda *_: None)
    sent = []
    c = call_mod.Call("S23", mouth, floor, Turns(), make_handle(None),
                      DirGuest, lambda u: "unsure", GuestRequests(),
                      send=sent.append)
    c.kid_mode = True
    await c.on_utterance(utt(), "can you do my homework")
    if c.reply_task is not None:
        await c.reply_task
    for _ in range(50):
        mouth.finish()
        await asyncio.sleep(0)
    return dict(dirs=dirs_seen, spoken=list(mouth.enqueued), sent=sent)


async def scenarios():
    R = {}
    R["playing"] = await begin_beside_desk("playing")
    R["thinking"] = await begin_beside_desk("thinking")
    R["idle"] = await begin_beside_desk("idle")
    R["race"] = await token_race()
    R["verify"] = await verify_off_loop(boom=False)
    R["verify_boom"] = await verify_off_loop(boom=True)
    R["guest"] = await guest_directions()
    return R


def _watchdog():
    time.sleep(60)
    print("FAIL watchdog: the test hung for 60 s", flush=True)
    os._exit(2)


threading.Thread(target=_watchdog, daemon=True).start()
R = asyncio.run(scenarios())

P, T, I = R["playing"], R["thinking"], R["idle"]
check("1a. a call starting while a desk reply PLAYS leaves it on the PC, "
      "uncut", P["on_pc"] and P["silenced"] == [] and P["sets"] == 0)
check("1b. a call starting while a desk reply is still THINKING leaves "
      "the mouth on the PC (the reply will play there)",
      T["on_pc"] and T["silenced"] == [] and T["sets"] == 0)
check("1c. a call starting with the desk quiet puts the mouth on the phone",
      not I["on_pc"] and I["sets"] == 1)
check("1d. verified Joe on the phone (claim) still takes the mouth",
      P["claimed"] and T["claimed"])
check("7a. a desk turn's thinking/speaking is never forwarded to the phone",
      P["desk_states"] == [] and T["desk_states"] == [])
check("7b. the call's own turn is forwarded",
      T["call_states"] == ["thinking"])
check("7c. a desk turn taking the mouth off the phone tells it idle, and "
      "its states stay off the phone",
      T["after_desk_turn"] == ["thinking", "idle"]
      and T["after_desk_thinking"] == ["thinking", "idle"])

RC = R["race"]
check("4a. an old connection's close after the new call started leaves "
      "the new call up (and its source open)",
      RC["b_live"] and RC["b_src_open"])
check("4b. a verified quit closes the line by its own call's token",
      RC["closed"] == [("quit", 2)])
LT = line_tokens()
check("4c. PhoneLine passes a distinct token per connection to on_start "
      "and on_close (replaced carries the old one)",
      LT["tok_a"] is not None and LT["tok_b"] is not None
      and LT["tok_a"] != LT["tok_b"]
      and LT["closes"][:1] == [("replaced", LT["tok_a"])])
check("4d. on_control carries the connection's token",
      LT["controls"] == [({"enroll": "car"}, LT["tok_b"])])
check("4e. close_current(reason, old token) never closes the newer call; "
      "its own token does",
      LT["b_up"] and LT["n_closes"] == 1
      and LT["closes"][-1] == ("quit", LT["tok_b"])
      and {"call": "ended", "reason": "quit"} in LT["b_got"])

V, VB = R["verify"], R["verify_boom"]
check("5a. the phone verify runs on the executor, once, inside the listen",
      V["calls"] == [False])
check("5b. amain's phone branch never waits on the verify",
      V["branch_s"] < 0.2)
check("5c. a verified utterance still reaches handle as a call turn",
      V["handled"] == [("what's on today", "call")])
check("5d. a verify that raises is unsure (fail closed): never handled",
      VB["calls"] == [False] and VB["handled"] == []
      and VB["branch_s"] < 0.2)

G = R["guest"]
check("6a. a guest reply's <<...>> directions never reach the mouth",
      G["spoken"] and all(not d for d in G["dirs"])
      and not any("<<" in s for s in G["spoken"]))
check("6b. <<pass_to_boss>> still raises the card",
      G["sent"] == [{"guest_request": True}])

# ---- 2: the guest feed at boot and heartbeat_stop ------------------------
_src = inspect.getsource(main.amain)
check("2a. boot empties .voice_guest_feed before the heartbeat starts",
      0 <= _src.find("signals.guest_feed_reset()")
      < _src.find("signals.heartbeat_start("))
signals.guest_feed("guest", "a kid's words", voice="Voice 1")
with open(signals._GUEST_FEED_FILE + ".tmp", "w", encoding="utf-8") as _f:
    _f.write("{}")
signals.heartbeat_stop()
check("2b. heartbeat_stop removes .voice_guest_feed and its .tmp",
      not os.path.exists(signals._GUEST_FEED_FILE)
      and not os.path.exists(signals._GUEST_FEED_FILE + ".tmp"))

DOCUMENTED = {".voice_state", ".voice_heartbeat", ".voice_call",
              ".voice_unspoken", ".voice_guest_feed", ".voice_kid_mode",
              ".voice_voiceprint", ".voice_guest_request", ".voice_direction",
              ".voice_reply_done", ".voice_waveform", ".voice_activity"}
new_files = ((set(os.listdir(tmp)) - tmp_before)
             | (set(os.listdir(os.getcwd())) - cwd_before))
check("nothing on disk but the documented JSON files",
      new_files <= DOCUMENTED)
if not new_files <= DOCUMENTED:
    print("   new files:", sorted(new_files))

print()
print("FAILED: " + ", ".join(failures) if failures else "ALL PASS",
      flush=True)
os._exit(1 if failures else 0)
