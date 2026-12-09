# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The guest line, end to end, with a stub verdict (Task 2.4).

One call utterance flows through call.Call: verify (a stub) -> callroute
-> Joe's handle(source="call") or the guest brain. The guest's reply is
spoken through the real speak_reply and a real Floor onto FakeMouth,
written to the guest feed, and a <<pass_to_boss>> tag raises one guest
request card. Any voice may mute; only Joe reaches handle(). Every
call here has kid mode ON (Task 2.5): with it off, no guest rule runs
(tests/test_kid_mode.py).

Every signals path is redirected to a temp folder first; the live bus
is never touched. No audio on disk, no model, no SDK.

Run:  .venv/Scripts/python tests/test_guest_line.py
"""
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtalk import signals  # noqa: E402

tmp = tempfile.mkdtemp(prefix="backtalk-guestline-")
for name in [n for n in dir(signals)
             if n.startswith("_") and n.endswith("_FILE")]:
    setattr(signals, name,
            os.path.join(tmp, os.path.basename(getattr(signals, name))))

from backtalk import call as call_mod  # noqa: E402
from backtalk import main  # noqa: E402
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


cwd_before = set(os.listdir(os.getcwd()))
tmp_before = set(os.listdir(tmp))
call_file = signals._CALL_FILE
feed_file = signals._GUEST_FEED_FILE
req_file = signals._GUEST_REQUEST_FILE

LOGS = []
call_mod.log = lambda line: LOGS.append(line)
main.QUIT_PHRASES = ["goodbye jarvis", "hang up jarvis"]


class FakeGuest:
    """Yields scripted sentences, like GuestBrain.ask_stream."""
    script = ["Nice try, you're not the boss. <<pass_to_boss>>"]

    def __init__(self):
        self.asked = []
        self.stopped = False
        self.agents_in_flight = 0
        self.tasks_in_flight = 0

    async def ask_stream(self, text):
        self.asked.append(text)
        for s in self.script:
            await asyncio.sleep(0)
            yield s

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


def build(verdict, handle=None, kid=True):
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
    sent = []
    verify = verdict if callable(verdict) else (lambda u: verdict)
    c = call_mod.Call("S23", mouth, floor, turns, handle or fake_handle,
                      guest_factory, verify, GuestRequests(),
                      send=sent.append)
    # Task 2.5: the guest rules apply only with kid mode on (a tap)
    c.kid_mode = kid
    return dict(call=c, mouth=mouth, floor=floor, turns=turns,
                handle_calls=handle_calls, guests=guests, sent=sent,
                unspoken=unspoken)


async def settle(c):
    if c.reply_task is not None:
        await c.reply_task


async def scenarios():
    out = {}
    loop = asyncio.get_running_loop()

    # --- A: an unsure voice asks for an action --------------------------
    a = build("unsure")
    c = a["call"]
    await c.on_utterance(utt(), "turn on the oven")
    await settle(c)
    try:
        with open(req_file, encoding="utf-8") as f:
            req = json.load(f)
    except Exception:
        req = {}
    out["A"] = dict(handle_calls=list(a["handle_calls"]),
                    spoken=list(a["mouth"].enqueued),
                    feed=[(r["who"], r["text"]) for r in feed_lines()],
                    req=req, sent=list(a["sent"]),
                    asked=a["guests"][0].asked if a["guests"] else None)

    # --- B: a lone 'stop' from the unsure voice, with a prompt pending ---
    fut = loop.create_future()
    main._PERM["fut"] = fut
    playing_before = a["mouth"].outstanding
    shut_before = a["mouth"].shut_ups
    await c.on_utterance(utt(), "stop")
    await settle(c)
    out["B"] = dict(playing_before=playing_before,
                    muted=(a["mouth"].shut_ups > shut_before
                           and a["mouth"].outstanding == 0),
                    perm_untouched=not fut.done(),
                    turns_stops=a["turns"].stops,
                    handle_calls=list(a["handle_calls"]),
                    asked=list(a["guests"][0].asked))
    main._PERM["fut"] = None

    # --- C: an unsure 'yes' is dropped and logged, nothing else ---------
    LOGS.clear()
    n_feed = len(feed_lines())
    await c.on_utterance(utt(), "yes")
    await settle(c)
    out["C"] = dict(logs=list(LOGS), handle_calls=list(a["handle_calls"]),
                    asked=list(a["guests"][0].asked),
                    feed_grew=len(feed_lines()) != n_feed)

    # --- D: a 'match' stub goes to handle(source="call") ----------------
    d = build("match")
    await d["call"].on_utterance(utt(12.5), "hi")
    out["D"] = dict(handle_calls=list(d["handle_calls"]),
                    guests=len(d["guests"]))

    # --- E: verified quit goes THROUGH handle, which ends the call ------
    e = build("match")
    await e["call"].on_utterance(utt(3.0), "goodbye jarvis")
    out["E1"] = (list(e["handle_calls"]), e["call"].live)
    # with the real handler: end_call ends this call ("quit")
    e2 = build("match")
    real = main.make_handler(main.Turns(brain=None, floor=e2["floor"],
                                        mouth=e2["mouth"],
                                        logf=lambda *_: None),
                             e2["floor"], e2["mouth"],
                             run_console=None,
                             end_call=lambda: e2["call"].end_soon("quit"))
    e2["call"].handle = real
    signals.call_live("S23", 1.0)
    await e2["call"].on_utterance(utt(), "goodbye jarvis")
    if e2["call"].end_task is not None:
        await e2["call"].end_task
    out["E2"] = dict(live=e2["call"].live, reason=e2["call"].ended_reason,
                     call_file=os.path.exists(call_file))

    # --- F: end('hangup') -----------------------------------------------
    signals.call_live("S23", 1.0)
    had_call_file = os.path.exists(call_file)
    feed_before = feed_lines()
    await c.end("hangup")
    out["F"] = dict(had=had_call_file,
                    guest_stopped=a["guests"][0].stopped,
                    call_file=os.path.exists(call_file), live=c.live,
                    feed_kept=feed_lines() == feed_before and feed_before)
    # after end, nothing is routed
    await c.on_utterance(utt(), "turn on the oven")
    out["F2"] = (len(a["guests"][0].asked), c.reply_task is None
                 or c.reply_task.done())

    # --- G: end mid-reply cuts with call_dropped ------------------------
    g = build("unsure")
    await g["call"].on_utterance(utt(), "tell me a joke")
    await settle(g["call"])
    playing = g["mouth"].outstanding
    await g["call"].end("hangup")
    out["G"] = dict(playing=playing,
                    reasons=g["unspoken"].reasons(),
                    idle=g["mouth"].outstanding == 0)

    # --- H: a verify that raises fails closed (never Joe) ---------------
    def boom(u):
        raise RuntimeError("no model")
    h = build(boom)
    await h["call"].on_utterance(utt(), "what's on today")
    await settle(h["call"])
    out["H"] = dict(handle_calls=list(h["handle_calls"]),
                    asked=h["guests"][0].asked if h["guests"] else [])
    await h["call"].end("hangup")
    await d["call"].end("hangup")
    await e["call"].end("hangup")

    # --- I: end() lands while on_utterance is inside _cancel_reply ------
    i = build("unsure")
    ci = i["call"]
    release = asyncio.Event()
    StepGuest.scripts = [["One moment.", ("hang", release)],
                         ["Second answer."]]
    ci.guest_factory = step_factory(i["guests"])
    await ci.on_utterance(utt(), "tell me a story")
    await spin()                              # reply streaming, then stuck
    second = asyncio.create_task(ci.on_utterance(utt(), "and another"))
    # now inside _cancel_reply (it takes reply_task first). The verify
    # runs in a worker thread, so a fixed number of spins could end
    # before it returns, and then end() would wait on the hung reply
    # forever (a hang seen in the final-review suite run)
    for _ in range(400):
        if ci.reply_task is None:
            break
        await asyncio.sleep(0.005)
    await spin()
    inside = second.done() is False
    queued_before = list(i["mouth"].enqueued)
    await ci.end("hangup")
    release.set()
    await second
    await spin()
    out["I"] = dict(inside=inside, guests=len(i["guests"]),
                    all_stopped=all(g.stopped for g in i["guests"]),
                    enqueued_after=i["mouth"].enqueued[len(queued_before):],
                    task_idle=ci.reply_task is None or ci.reply_task.done())

    # --- J: a new guest utterance cancels the reply in flight -----------
    signals.guest_feed_reset()
    j = build("unsure")
    cj = j["call"]
    let_go = asyncio.Event()
    let_go.set()                    # a cancel lands at once
    StepGuest.scripts = [["First part.", ("hang", let_go), "Stale tail."],
                         ["New answer."]]
    cj.guest_factory = step_factory(j["guests"])
    await cj.on_utterance(utt(), "question one")
    await spin()
    await cj.on_utterance(utt(), "question two")
    await settle(cj)
    g0 = j["guests"][0]
    out["J"] = dict(guests=len(j["guests"]), lock_free=not g0.lock.locked(),
                    queue=[rec.text for rec in j["mouth"].queue],
                    feed=[(r["who"], r["text"]) for r in feed_lines()])
    await cj.end("hangup")

    # --- K: a mute mid-reply stops the reply and feeds nothing more -----
    signals.guest_feed_reset()
    k = build("unsure")
    ck = k["call"]
    go = asyncio.Event()
    StepGuest.scripts = [["Hello there.", ("wait", go), "Muted tail."]]
    ck.guest_factory = step_factory(k["guests"])
    await ck.on_utterance(utt(), "hi jarvis friend")
    await spin()
    task = ck.reply_task
    await ck.on_utterance(utt(), "stop")
    go.set()
    await spin()
    out["K"] = dict(cancelled=task.cancelled(),
                    feed=[(r["who"], r["text"]) for r in feed_lines()],
                    spoken=list(k["mouth"].enqueued),
                    idle=k["mouth"].outstanding == 0)
    await ck.end("hangup")
    return out


class StepGuest(FakeGuest):
    """Each ask plays the next script in StepGuest.scripts: sentences,
    plus ("hang", ev): block forever and, when cancelled, wait for ev
    before the cancel lands; ("wait", ev): block until ev is set. Holds a
    lock per turn, like GuestBrain."""
    scripts: list = []

    def __init__(self):
        super().__init__()
        self.lock = asyncio.Lock()

    async def ask_stream(self, text):
        self.asked.append(text)
        steps = StepGuest.scripts.pop(0) if StepGuest.scripts else []
        async with self.lock:
            for s in steps:
                if isinstance(s, tuple):
                    kind, ev = s
                    if kind == "wait":
                        await ev.wait()
                        continue
                    try:
                        await asyncio.Future()
                    except asyncio.CancelledError:
                        await ev.wait()
                        raise
                else:
                    await asyncio.sleep(0)
                    yield s


def step_factory(guests):
    def make():
        g = StepGuest()
        guests.append(g)
        return g
    return make


async def spin(n=20):
    for _ in range(n):
        await asyncio.sleep(0)


r = asyncio.run(scenarios())

A = r["A"]
check("1. an unsure utterance never reaches handle", A["handle_calls"] == [])
spoken = A["spoken"]
check("2. the guest's sentences are spoken and fed, the tag is not spoken",
      spoken == ["Nice try, you're not the boss."]
      and "<<" not in "".join(spoken)
      and A["feed"] == [("guest", "turn on the oven"),
                        ("jarvis", "Nice try, you're not the boss.")])
req = A["req"]
check("3. the tag publishes one request with the verbatim transcript",
      req.get("transcript") == "turn on the oven"
      and str(req.get("id", "")).startswith("g-")
      and A["sent"] == [{"guest_request": True}]
      and A["asked"] == ["turn on the oven"])
B = r["B"]
check("4. a 'stop' from an unsure voice mutes and touches no permission "
      "future",
      B["playing_before"] > 0 and B["muted"] and B["perm_untouched"]
      and B["turns_stops"] == 0 and B["handle_calls"] == []
      and B["asked"] == ["turn on the oven"])
C = r["C"]
check("4a. an unsure 'yes' is dropped, logged, and goes nowhere",
      "[call] dropped (unverified): yes" in C["logs"]
      and C["handle_calls"] == [] and C["asked"] == ["turn on the oven"]
      and not C["feed_grew"])
D = r["D"]
check("5. a 'match' stub sends handle(text, spoke_from=opened_at, "
      "source='call')",
      D["handle_calls"] == [("hi", 12.5, "call")] and D["guests"] == 0)
check("5a. verified quit goes through handle(source='call'), not around it",
      r["E1"] == ([("goodbye jarvis", 3.0, "call")], True))
E2 = r["E2"]
check("5b. with the real handler, verified quit ends the call as 'quit'",
      E2 == dict(live=False, reason="quit", call_file=False))
F = r["F"]
check("6. end('hangup') stops the guest brain and clears .voice_call",
      F["had"] and F["guest_stopped"] and not F["call_file"]
      and F["live"] is False)
check("6a. end leaves the guest feed alone",
      bool(F["feed_kept"]))
check("6b. after end, an utterance is ignored",
      r["F2"] == (1, True))
G = r["G"]
check("6c. end mid-reply silences with call_dropped",
      G["playing"] > 0 and "call_dropped" in G["reasons"] and G["idle"])
H = r["H"]
check("6d. a verify that raises fails closed (guest, never handle)",
      H["handle_calls"] == [] and H["asked"] == ["what's on today"])

I = r["I"]
check("8. end() while on_utterance is inside _cancel_reply: no new guest, "
      "none left running, nothing enqueued after the hang-up",
      I["inside"] and I["guests"] == 1 and I["all_stopped"]
      and I["enqueued_after"] == [] and I["task_idle"])
J = r["J"]
check("9. a new guest utterance cancels the reply in flight: lock "
      "released, mouth carries only the new reply, no stale tail fed",
      J["guests"] == 1 and J["lock_free"] and J["queue"] == ["New answer."]
      and J["feed"] == [("guest", "question one"),
                        ("jarvis", "First part."),
                        ("guest", "question two"),
                        ("jarvis", "New answer.")])
K = r["K"]
check("10. a mute mid-reply cancels the reply; the rest is never fed or "
      "spoken",
      K["cancelled"] and K["idle"]
      and K["feed"] == [("guest", "hi jarvis friend"),
                        ("jarvis", "Hello there.")]
      and K["spoken"] == ["Hello there."])

new_files = ((set(os.listdir(tmp)) - tmp_before)
             | (set(os.listdir(os.getcwd())) - cwd_before))
check("7. nothing in the temp dir or cwd but the named bus files",
      new_files <= {".voice_guest_request", ".voice_guest_feed",
                    ".voice_call"})
if not new_files <= {".voice_guest_request", ".voice_guest_feed",
                     ".voice_call"}:
    print("   new files:", sorted(new_files))

print()
print("FAILED: " + ", ".join(failures) if failures else "ALL PASS")
sys.exit(1 if failures else 0)
