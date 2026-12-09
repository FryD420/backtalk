# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Kid mode, a tap switch (Task 2.5).

Voice ID is always on: only Joe's verified voice makes Jarvis act. Kid
mode is switched ONLY by the inbox control {"action": "kid_mode", "on":
bool}, never by voice or by inbox text. Off (the default at every call
start): every other voice is ignored completely, no reply, no mute, no
guest brain. On: the 2.3/2.4 guest rules. The state is published in
.voice_kid_mode for the GUI and the phone.

Every signals path is redirected to a temp folder first; the live bus
is never touched. No audio on disk, no model, no SDK.

Run:  .venv/Scripts/python tests/test_kid_mode.py
"""
import asyncio
import inspect
import json
import os
import queue
import socket
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtalk import signals  # noqa: E402

tmp = tempfile.mkdtemp(prefix="backtalk-kidmode-")
for name in [n for n in dir(signals)
             if n.startswith("_") and n.endswith("_FILE")]:
    setattr(signals, name,
            os.path.join(tmp, os.path.basename(getattr(signals, name))))

from backtalk import call as call_mod  # noqa: E402
from backtalk import inbox, main  # noqa: E402
from backtalk.ears import Utterance  # noqa: E402
from backtalk.floor import Floor  # noqa: E402
from backtalk.guestreq import GuestRequests  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fakes import FakeMouth, Unspoken  # noqa: E402

failures = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        failures.append(name)


kid_file = getattr(signals, "_KID_MODE_FILE", None)
check("0. .voice_kid_mode is a redirected bus path",
      kid_file is not None and kid_file.startswith(tmp)
      and os.path.basename(kid_file) == ".voice_kid_mode")
kid_file = kid_file or os.path.join(tmp, ".voice_kid_mode")
feed_file = signals._GUEST_FEED_FILE
cwd_before = set(os.listdir(os.getcwd()))
tmp_before = set(os.listdir(tmp))

LOGS = []
call_mod.log = lambda line: LOGS.append(line)
main.log = lambda line: LOGS.append(line)
main.QUIT_PHRASES = ["goodbye jarvis", "hang up jarvis"]


class FakeGuest:
    def __init__(self):
        self.asked = []
        self.stopped = False

    async def ask_stream(self, text):
        self.asked.append(text)
        await asyncio.sleep(0)
        yield "Hi there, friend."

    async def stop(self):
        self.stopped = True


class FakeTurns:
    def __init__(self):
        self.stops = 0

    async def stop(self):
        self.stops += 1
        return "muted"


def utt(opened_at=12.5):
    # in memory only; never written anywhere
    return Utterance(pcm=np.zeros(160, np.int16), opened_at=opened_at,
                     speech_s=1.2)


def feed_lines():
    try:
        with open(feed_file, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]
    except FileNotFoundError:
        return []


def read_kid():
    try:
        with open(kid_file, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def build(verdict):
    mouth = FakeMouth()
    unspoken = Unspoken()
    floor = Floor(mouth, unspoken=unspoken, heard=lambda *a: None,
                  cfg={"background_speech": "off"},
                  logf=lambda *_: None)
    turns = FakeTurns()
    handle_calls = []

    async def fake_handle(text, spoke_from=None, source="local"):
        handle_calls.append((text, spoke_from, source))
        return True
    guests = []

    def guest_factory():
        g = FakeGuest()
        guests.append(g)
        return g
    raw = verdict if callable(verdict) else (lambda u: verdict)
    one_voice = np.eye(8, dtype=np.float32)[0]
    c = call_mod.Call("S23", mouth, floor, turns, fake_handle,
                      guest_factory, lambda u: (raw(u), one_voice),
                      GuestRequests(), send=lambda m: None)
    return dict(call=c, mouth=mouth, floor=floor, turns=turns,
                handle_calls=handle_calls, guests=guests, unspoken=unspoken)


def joe_reply_playing(b):
    """Joe's reply on the floor: two chunks, the first one playing."""
    token = b["floor"].fg_begin()
    b["floor"].fg_chunk("Here is your answer, boss.", None, token)
    b["floor"].fg_chunk("And the second part.", None, token)


async def settle(c):
    if c.reply_task is not None:
        await c.reply_task


async def spin(n=20):
    for _ in range(n):
        await asyncio.sleep(0)


def free_port():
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


async def scenarios():
    out = {}

    # --- 1: kid mode off, a guest sentence is ignored -------------------
    a = build("no_match")
    c = a["call"]
    out["start_off"] = c.kid_mode
    LOGS.clear()
    await c.on_utterance(utt(), "what's your favourite dinosaur")
    await settle(c)
    out[1] = dict(handle=list(a["handle_calls"]), guests=len(a["guests"]),
                  spoken=list(a["mouth"].enqueued), feed=feed_lines(),
                  logs=list(LOGS), task=c.reply_task)

    # --- 2: kid mode off, a stranger's 'stop' never mutes Joe -----------
    b = build("unsure")
    joe_reply_playing(b)
    before = (b["mouth"].outstanding, b["mouth"].shut_ups)
    for w in ("stop", "stop that", "stop stop"):
        await b["call"].on_utterance(utt(), w)
    await settle(b["call"])
    out[2] = dict(before=before, after=(b["mouth"].outstanding,
                                        b["mouth"].shut_ups),
                  turns_stops=b["turns"].stops,
                  handle=list(b["handle_calls"]),
                  guests=len(b["guests"]))
    await b["call"].end("hangup")

    # --- 3: kid mode on, the 2.3/2.4 rules hold -------------------------
    signals.guest_feed_reset()
    k = build("unsure")
    ck = k["call"]
    main.CURRENT_CALL["call"] = ck
    applied = await main.apply_control(inbox.Control("kid_mode", "on"),
                                       brain=None)
    out["3ctl"] = (applied, ck.kid_mode, read_kid())
    await ck.on_utterance(utt(), "tell me a joke")
    await settle(ck)
    joe_reply_playing(k)
    shut = k["mouth"].shut_ups
    await ck.on_utterance(utt(), "stop")
    LOGS.clear()
    await ck.on_utterance(utt(), "yes")
    out[3] = dict(asked=k["guests"][0].asked if k["guests"] else None,
                  feed=[(r["who"], r["text"]) for r in feed_lines()],
                  muted=k["mouth"].shut_ups > shut
                  and k["mouth"].outstanding == 0,
                  turns_stops=k["turns"].stops,
                  handle=list(k["handle_calls"]),
                  dropped="[call] dropped (unverified): yes" in LOGS)

    # --- 4: Joe's verified sentence acts in both modes ------------------
    j = build("match")
    await j["call"].on_utterance(utt(1.0), "what's on today")
    j["call"].kid_mode = True
    await j["call"].on_utterance(utt(2.0), "what's on today")
    out[4] = (list(j["handle_calls"]), len(j["guests"]))
    await j["call"].end("hangup")

    # --- 5: the control flips it, both ways, and publishes it -----------
    applied_off = await main.apply_control(
        inbox.Control("kid_mode", "off"), brain=None)
    out[5] = dict(off=(applied_off, ck.kid_mode, read_kid()))
    await main.apply_control(inbox.Control("kid_mode", "on"), brain=None)
    out[5]["on_again"] = (ck.kid_mode, read_kid())
    # no live call: refused, nothing written
    await ck.end("hangup")
    out[5]["cleared_at_end"] = read_kid()
    main.CURRENT_CALL["call"] = None
    out[5]["no_call"] = (await main.apply_control(
        inbox.Control("kid_mode", "on"), brain=None), read_kid())
    # a call that has ended is not a live call either
    main.CURRENT_CALL["call"] = ck
    out[5]["ended_call"] = (await main.apply_control(
        inbox.Control("kid_mode", "on"), brain=None), read_kid(),
        ck.kid_mode)
    main.CURRENT_CALL["call"] = None

    # --- 5b: switching it off mid guest reply cuts the guest ------------
    signals.guest_feed_reset()
    m = build("unsure")
    cm = m["call"]
    main.CURRENT_CALL["call"] = cm
    await main.apply_control(inbox.Control("kid_mode", "on"), brain=None)
    go = asyncio.Event()

    class SlowGuest(FakeGuest):
        async def ask_stream(self, text):
            self.asked.append(text)
            await asyncio.sleep(0)
            yield "First bit."
            await go.wait()
            yield "Tail after the switch."
    cm.guest_factory = lambda: (m["guests"].append(SlowGuest())
                                or m["guests"][-1])
    await cm.on_utterance(utt(), "tell me a long story")
    await spin()
    task = cm.reply_task
    await main.apply_control(inbox.Control("kid_mode", "off"), brain=None)
    go.set()
    await spin()
    out["5b"] = dict(cancelled=task.cancelled(),
                     idle=m["mouth"].outstanding == 0,
                     spoken=list(m["mouth"].enqueued),
                     kid=cm.kid_mode)
    await cm.end("hangup")
    main.CURRENT_CALL["call"] = None

    # --- 5e: off after the guest finished GENERATING, audio still queued
    signals.guest_feed_reset()
    n = build("unsure")
    cn = n["call"]
    main.CURRENT_CALL["call"] = cn
    await main.apply_control(inbox.Control("kid_mode", "on"), brain=None)

    class ChattyGuest(FakeGuest):
        async def ask_stream(self, text):
            self.asked.append(text)
            for s in ("One.", "Two is here.", "Three is here.",
                      "Four is here.", "Five is here."):
                await asyncio.sleep(0)
                yield s
    cn.guest_factory = lambda: (n["guests"].append(ChattyGuest())
                                or n["guests"][-1])
    await cn.on_utterance(utt(), "tell me everything")
    await settle(cn)                    # generation done, audio queued
    before = dict(done=cn.reply_task.done(),
                  outstanding=n["mouth"].outstanding,
                  shut_ups=n["mouth"].shut_ups,
                  active=n["floor"].active())
    enq_before = len(n["mouth"].enqueued)
    await main.apply_control(inbox.Control("kid_mode", "off"), brain=None)
    for _ in range(10):                 # let anything left try to play
        n["mouth"].finish()
        n["floor"].pump()
    await spin()
    out["5e"] = dict(before=before, shut_ups=n["mouth"].shut_ups,
                     outstanding=n["mouth"].outstanding,
                     active=n["floor"].active(),
                     enqueued_after=n["mouth"].enqueued[enq_before:],
                     unspoken=[(r["reason"], r["text"])
                               for r in n["unspoken"].records])
    await cn.end("hangup")
    main.CURRENT_CALL["call"] = None

    # --- 5f: off while JOE's reply plays (after a finished guest reply) --
    signals.guest_feed_reset()
    f = build("unsure")
    cf = f["call"]
    main.CURRENT_CALL["call"] = cf
    await main.apply_control(inbox.Control("kid_mode", "on"), brain=None)
    await cf.on_utterance(utt(), "hello")
    await settle(cf)
    joe_reply_playing(f)                # a new fg_begin: Joe's token
    fb = (f["mouth"].outstanding, f["mouth"].shut_ups)
    await main.apply_control(inbox.Control("kid_mode", "off"), brain=None)
    out["5f"] = dict(before=fb, after=(f["mouth"].outstanding,
                                       f["mouth"].shut_ups))
    await cf.end("hangup")
    main.CURRENT_CALL["call"] = None

    # --- 6: inbox TEXT "kid mode off" changes nothing -------------------
    t = build("unsure")
    t["call"].kid_mode = True
    main.CURRENT_CALL["call"] = t["call"]
    loop = asyncio.get_running_loop()
    q = queue.Queue()
    controls = []

    def on_control(ctl):
        controls.append(ctl)
        return main.make_control_handler(loop, None, q)(ctl)
    port = inbox.start(q, free_port(), log=lambda s: None,
                       on_control=on_control)
    replies = [await asyncio.to_thread(send, port, {"text": w})
               for w in ("kid mode off", "turn kid mode off")]
    queued = []
    while not q.empty():
        queued.append(q.get_nowait())
    out[6] = dict(replies=replies, controls=list(controls),
                  queued=[(type(x).__name__, str(x)) for x in queued],
                  kid=t["call"].kid_mode)
    # and over the wire, the control does work (sanity for the above)
    r_off = await asyncio.to_thread(
        send, port, {"control": {"action": "kid_mode", "on": False}})
    out["6ctl"] = (r_off, t["call"].kid_mode)
    await t["call"].end("hangup")
    main.CURRENT_CALL["call"] = None

    # --- 7: a spoken "kid mode off/on" changes nothing ------------------
    res = []
    for verdict in ("match", "no_match", "unsure"):
        for start in (False, True):
            for words in ("kid mode off", "kid mode on",
                          "turn kid mode off jarvis"):
                s = build(verdict)
                s["call"].kid_mode = start
                await s["call"].on_utterance(utt(), words)
                await settle(s["call"])
                res.append(s["call"].kid_mode == start)
                await s["call"].end("hangup")
    out[7] = res

    # --- 8: each call starts with kid mode off --------------------------
    p1 = build("unsure")
    main.CURRENT_CALL["call"] = p1["call"]
    await main.apply_control(inbox.Control("kid_mode", "on"), brain=None)
    on1 = p1["call"].kid_mode
    await p1["call"].end("hangup")
    p2 = build("unsure")
    out[8] = (on1, p2["call"].kid_mode, read_kid())
    main.CURRENT_CALL["call"] = None
    await p2["call"].end("hangup")

    # --- 9: kid mode never times out ------------------------------------
    p3 = build("unsure")
    main.CURRENT_CALL["call"] = p3["call"]
    await main.apply_control(inbox.Control("kid_mode", "on"), brain=None)
    await p3["call"].on_utterance(utt(), "hello again")
    await settle(p3["call"])
    out[9] = (p3["call"].kid_mode, len(p3["guests"]))
    await p3["call"].end("hangup")
    main.CURRENT_CALL["call"] = None
    return out


r = asyncio.run(scenarios())

check("8. a new call starts with kid mode off", r["start_off"] is False)
o = r[1]
check("1. kid mode off: a guest sentence is ignored, nothing spoken, "
      "guest brain never started",
      o["handle"] == [] and o["guests"] == 0 and o["spoken"] == []
      and o["feed"] == [] and o["task"] is None)
check("1a. ...and logged with its anonymous label",
      "[call] ignored (Voice 1): what's your favourite dinosaur"
      in o["logs"])
o = r[2]
check("2. kid mode off: a stranger's 'stop' does not mute Joe's reply",
      o["before"][0] > 0 and o["after"] == o["before"]
      and o["turns_stops"] == 0 and o["handle"] == [] and o["guests"] == 0)
applied, kid, rec = r["3ctl"]
check("5. kid_mode control on flips Call.kid_mode and writes "
      ".voice_kid_mode",
      applied == (True, None) and kid is True
      and isinstance(rec, dict) and rec.get("on") is True
      and isinstance(rec.get("ts"), float) and set(rec) == {"on", "ts"})
o = r[3]
check("3. kid mode on: today's 2.3/2.4 checks hold (guest, mute, drop)",
      o["asked"] == ["tell me a joke"]
      and o["feed"] == [("guest", "tell me a joke"),
                        ("jarvis", "Hi there, friend.")]
      and o["muted"] and o["turns_stops"] == 0 and o["handle"] == []
      and o["dropped"])
calls, guests = r[4]
check("4. Joe's verified sentence acts in both modes",
      calls == [("what's on today", 1.0, "call"),
                ("what's on today", 2.0, "call")] and guests == 0)
o = r[5]
check("5a. kid_mode control off flips it back and rewrites the file",
      o["off"][0] == (True, None) and o["off"][1] is False
      and (o["off"][2] or {}).get("on") is False
      and o["on_again"][0] is True
      and (o["on_again"][1] or {}).get("on") is True)
check("5b. the call's end clears .voice_kid_mode",
      o["cleared_at_end"] is None)
check("5c. no live call: the control is refused and nothing is written",
      o["no_call"][0][0] is False and o["no_call"][0][1]
      and o["no_call"][1] is None
      and o["ended_call"][0][0] is False and o["ended_call"][1] is None
      and o["ended_call"][2] is False)
o = r["5b"]
check("5d. switching kid mode off mid guest reply cuts the guest",
      o["cancelled"] and o["idle"] and o["kid"] is False
      and "Tail after the switch." not in o["spoken"])
o = r["5e"]
check("5e. off after the guest finished generating still cuts its queued "
      "audio: shut_ups up, nothing outstanding, the rest filed as "
      "'superseded' and never spoken",
      o["before"]["done"] and o["before"]["outstanding"] > 0
      and o["before"]["active"]
      and o["shut_ups"] > o["before"]["shut_ups"]
      and o["outstanding"] == 0 and not o["active"]
      and o["enqueued_after"] == []
      and any(reason == "superseded" and "Five is here." in text
              for reason, text in o["unspoken"]))
if not o["outstanding"] == 0:
    print("   5e:", o)
o = r["5f"]
check("5f. off while Joe's reply plays never cuts Joe",
      o["before"][0] > 0 and o["after"] == o["before"])
o = r[6]
check("6. inbox TEXT 'kid mode off' changes nothing",
      o["replies"] == [{"ok": True}, {"ok": True}] and o["controls"] == []
      and o["kid"] is True
      and all(t == "InboxText" for t, _ in o["queued"])
      and [x for _, x in o["queued"]] == ["kid mode off",
                                           "turn kid mode off"])
check("6a. ...while the kid_mode control over the same inbox does",
      r["6ctl"] == ({"ok": True}, False))
check("7. a spoken 'kid mode off/on' (verified or not) changes nothing",
      len(r[7]) == 18 and all(r[7]))
on1, kid2, rec = r[8]
check("8a. each call starts with kid mode off, even after one with it on",
      on1 is True and kid2 is False and rec is None)
check("9. kid mode stays on for the call (no timeout)",
      r[9] == (True, 1))

# the bus file: written atomically, cleared at boot and by heartbeat_stop
signals.kid_mode_set(True)
had = read_kid()
leftover = os.path.exists(kid_file + ".tmp")
signals.heartbeat_stop()
check("10. kid_mode_set writes {on, ts} atomically (no .tmp left)",
      (had or {}).get("on") is True and not leftover)
check("10a. heartbeat_stop removes .voice_kid_mode",
      not os.path.exists(kid_file))
signals.kid_mode_set(False)
signals.kid_mode_cleared()
check("10b. kid_mode_cleared removes it", not os.path.exists(kid_file))
src = inspect.getsource(main.amain)
check("10c. boot clears a stale .voice_kid_mode before the heartbeat",
      "signals.kid_mode_cleared()" in src
      and src.index("signals.kid_mode_cleared()")
      < src.index("signals.heartbeat_start()"))

allowed = {".voice_guest_request", ".voice_guest_feed", ".voice_call",
           ".voice_kid_mode", ".voice_permission"}
new_files = ((set(os.listdir(tmp)) - tmp_before)
             | (set(os.listdir(os.getcwd())) - cwd_before))
check("11. nothing in the temp dir or cwd but the named bus files",
      new_files <= allowed)
if not new_files <= allowed:
    print("   new files:", sorted(new_files))

print()
print("FAILED: " + ", ".join(failures) if failures else "ALL PASS")
sys.exit(1 if failures else 0)
