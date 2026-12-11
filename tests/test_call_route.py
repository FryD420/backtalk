# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Routing a call utterance (Task 2.3).

On a phone call every utterance carries a voice-ID verdict. Verified
Joe goes through handle() exactly like a PTT utterance. With kid mode
OFF (Task 2.5, the default) every other voice is ignored, stop phrases
included. With kid mode ON an unverified or unsure voice goes to the
guest, and never gets a console verb, a stop that interrupts, a quit,
or a prompt answer; any voice may MUTE.
A quit phrase on a call ends the CALL, never the voice line. An
approved guest request (RelayedText) skips quit and console routing.

Every signals path is redirected to a temp folder first; the live bus
is never touched. No audio, no model, no SDK.

Run:  .venv/Scripts/python tests/test_call_route.py
"""
import asyncio
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtalk import signals  # noqa: E402

tmp = tempfile.mkdtemp(prefix="backtalk-callroute-")
for name in [n for n in dir(signals)
             if n.startswith("_") and n.endswith("_FILE")]:
    setattr(signals, name, os.path.join(tmp, name.lower()))

from backtalk import main  # noqa: E402
from backtalk.callroute import route  # noqa: E402

failures = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        failures.append(name)


Q = ["goodbye jarvis", "hang up jarvis"]

check("1. verified words go to Joe's path",
      route("what's on today", "match", False, Q) == "joe")
check("2. verified quit ends the call",
      route("goodbye jarvis", "match", False, Q) == "end_call")
check("2b. verified quit phrase INSIDE a sentence is just words",
      route("I'll hang up jarvis later and we'll do it then", "match",
            False, Q) == "joe")
check("2c. verified quit with Whisper punctuation still ends the call",
      route("Goodbye, Jarvis.", "match", False, Q) == "end_call")
check("3. unsure 'stop' mutes",route("stop", "unsure", True, Q) == "mute")
check("4. unsure 'yes' is dropped", route("yes", "unsure", True, Q) == "drop")
check("5. unverified console phrase is dropped",
      route("clear the session", "no_match", True, Q) == "drop")
check("6. unverified text containing a quit phrase is dropped",
      route("tell him goodbye jarvis", "no_match", True, Q) == "drop")
check("7. unverified ordinary words go to the guest",
      route("what's your favourite dinosaur", "unsure", True, Q) == "guest")
# the rest of the blocked set, both unverified verdicts
check("7a. unverified 'confirm' and 'details' are dropped",
      all(route(t, v, True, Q) == "drop"
          for t in ("confirm", "Confirm.", "give me the details",
                    "yes, confirm", "go ahead")
          for v in ("no_match", "unsure")))
check("7b. unverified 'stop' inside a sentence is not a mute",
      route("stop the dinosaur", "no_match", True, Q) == "guest")
check("7c. verified 'stop' and console phrases stay on Joe's path",
      route("stop", "match", False, Q) == "joe"
      and route("clear the session", "match", False, Q) == "joe")
check("7d. an unknown verdict fails closed (never Joe)",
      route("what's on today", "maybe", True, Q) == "guest"
      and route("clear the session", "maybe", True, Q) == "drop")


def _safe_route(text, verdict, kid=True):
    try:
        return route(text, verdict, kid, Q)
    except Exception as e:
        return repr(e)


check("7e. no text at all never raises (verified or not)",
      _safe_route(None, "match") == "joe"
      and _safe_route(None, "unsure") == "guest"
      and _safe_route("", "no_match") == "guest")

# Kid mode (Task 2.5): off, every voice but Joe's verified one is ignored
_ALL = ("what's your favourite dinosaur", "stop", "stop that", "yes",
        "confirm", "clear the session", "goodbye jarvis",
        "kid mode on", "kid mode off", "", None)
check("7f. kid mode off: every unverified text is ignored, stop and quit "
      "included",
      all(_safe_route(t, v, False) == "ignore"
          for t in _ALL for v in ("no_match", "unsure", "maybe")))
check("7g. Joe's verified words act the same in both modes",
      all(route(t, "match", k, Q) == want
          for k in (False, True)
          for t, want in (("what's on today", "joe"), ("stop", "joe"),
                          ("kid mode off", "joe"),
                          ("goodbye jarvis", "end_call"))))
check("7h. kid mode on: never 'ignore' for an unverified voice",
      all(_safe_route(t, "unsure", True) != "ignore" for t in _ALL))
check("7i. a non-bool kid_mode that is truthy is NOT kid mode on "
      "(fail closed)",
      _safe_route("hello there", "unsure", "yes") == "ignore"
      and _safe_route("hello there", "unsure", 1) == "ignore")


class FakeFloor:
    def __init__(self):
        self.shutdowns = 0

    def shutdown(self):
        self.shutdowns += 1

    def active(self):
        return False

    def silence(self, reason):
        pass


class FakeMouth:
    def __init__(self):
        self.said = []

    def say(self, text):
        self.said.append(text)

    def wait_done(self, timeout=None):
        return True


def build(end_call):
    floor, mouth = FakeFloor(), FakeMouth()
    turns = main.Turns(brain=None, floor=floor, mouth=mouth,
                       logf=lambda *_: None)
    sent, consoles = [], []
    turns.ask = lambda t: sent.append(t)

    async def run_console(verb):
        consoles.append(verb)
    h = main.make_handler(turns, floor, mouth, run_console, end_call)
    return h, sent, consoles, floor, mouth


async def scenarios():
    out = {}
    # 8. quit on a call ends the call only
    ended = []
    h, sent, _, floor, mouth = build(lambda: ended.append(1))
    ret = await h("goodbye jarvis", spoke_from=1.0, source="call")
    out[8] = (ret, len(ended), floor.shutdowns, mouth.said)

    # 9. relayed text with a quit phrase and a console phrase inside
    ended = []
    h, sent, consoles, floor, _ = build(lambda: ended.append(1))
    relayed = main.RelayedText(main.RELAY_PREFIX + "say goodbye jarvis")
    ret = await h(relayed)
    out[9] = (ret, sent, relayed, len(ended), floor.shutdowns)
    relayed2 = main.RelayedText("clear the session")
    ret2 = await h(relayed2)
    out["9a"] = (ret2, sent, consoles)
    relayed3 = main.RelayedText("stop")
    ret3 = await h(relayed3)
    out["9b"] = (ret3, sent)

    # 10. local quit unchanged
    ended = []
    h, _, _, floor, mouth = build(lambda: ended.append(1))
    ret = await h("goodbye jarvis")
    out[10] = (ret, len(ended), floor.shutdowns, mouth.said)

    # 10a. a call with no end_call wired still never returns False
    h, _, _, floor, _ = build(None)
    out["10a"] = (await h("goodbye jarvis", source="call"),
                  floor.shutdowns)

    # 10b. an unknown source is refused
    h, sent, _, _, _ = build(None)
    try:
        await h("hello", source="phone")
        out["10b"] = False
    except ValueError:
        out["10b"] = not sent
    return out


main.QUIT_PHRASES = Q
r = asyncio.run(scenarios())

ret, ended, shutdowns, said = r[8]
check("8. handle(source='call') with a quit phrase returns True and "
      "calls end_call",
      ret is True and ended == 1 and shutdowns == 0 and said == [])

ret, sent, relayed, ended, shutdowns = r[9]
check("9. handle on RelayedText containing 'goodbye jarvis' does not quit "
      "and sends a turn",
      ret is True and sent[:1] == [relayed] and ended == 0
      and shutdowns == 0)
ret2, sent, consoles = r["9a"]
check("9a. a relayed console phrase is a turn, never a console verb",
      ret2 is True and consoles == [] and sent[1:2] == ["clear the session"])
ret3, sent = r["9b"]
check("9b. a relayed 'stop' is a turn, never a stop",
      ret3 is True and sent[2:3] == ["stop"])

ret, ended, shutdowns, said = r[10]
check("10. handle(source='local') quit still returns False (desktop "
      "unchanged)",
      ret is False and ended == 0 and shutdowns == 1
      and said == [main.CFG["signoff"]])
check("10a. a call quit with no call wired returns True, voice line up",
      r["10a"] == (True, 0))
check("10b. an unknown source is refused, nothing sent", r["10b"] is True)

print()
print("FAILED: " + ", ".join(failures) if failures else "ALL PASS")
sys.exit(1 if failures else 0)
