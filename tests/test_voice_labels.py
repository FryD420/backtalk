# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Anonymous per-call voice labels (Task 3.2b).

Joe's is the only stored voiceprint. Any other voice on a call gets an
in-memory label, "Voice 1", "Voice 2", in order of first speech, reused
when the same voice speaks again, wiped at hang-up. Nothing about a
guest voice is ever written to disk. Fake embeddings only: no model,
no audio.

Run:  .venv/Scripts/python tests/test_voice_labels.py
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

tmp = tempfile.mkdtemp(prefix="backtalk-labels-")
for name in [n for n in dir(signals)
             if n.startswith("_") and n.endswith("_FILE")]:
    setattr(signals, name,
            os.path.join(tmp, os.path.basename(getattr(signals, name))))

from backtalk import call as call_mod  # noqa: E402
from backtalk import main, voiceid  # noqa: E402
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


def vec(*xs):
    v = np.zeros(8, np.float32)
    v[:len(xs)] = xs
    return v / np.linalg.norm(v)


A = vec(1, 0, 0)
A2 = vec(1, 0.15, 0)          # the same voice, a little different
B = vec(0, 1, 0)
C = vec(0, 0, 1)

cwd_before = set(os.listdir(os.getcwd()))
tmp_before = set(os.listdir(tmp))

# --- CallVoices on its own ---------------------------------------------
v = voiceid.CallVoices()
check("1. two distinct embeddings get Voice 1 and Voice 2",
      v.label(A) == "Voice 1" and v.label(B) == "Voice 2")
check("2. a repeat of the first gets Voice 1 again (and of the second)",
      v.label(A2) == "Voice 1" and v.label(B) == "Voice 2"
      and v.label(A) == "Voice 1")
check("3. a third distinct voice is Voice 3",
      v.label(C) == "Voice 3")
check("4. no embedding (too short, model failed) is Voice ?, no slot used",
      v.label(None) == "Voice ?" and v.count == 3)
v.clear()
check("5. clear() leaves nothing in memory",
      v.count == 0 and not any(
          isinstance(x, np.ndarray) for x in vars(v).values()))
check("6. the next call restarts at Voice 1",
      v.label(B) == "Voice 1" and v.label(A) == "Voice 2")
v.clear()
check("7. a bad vector never raises",
      v.label(np.zeros(8, np.float32)) == "Voice ?"
      and v.label("junk") == "Voice ?" and v.count == 0)

# --- wired into Call ----------------------------------------------------
LOGS = []
call_mod.log = lambda line: LOGS.append(line)
main.log = lambda line: LOGS.append(line)
main.QUIT_PHRASES = ["goodbye jarvis"]


class FakeGuest:
    def __init__(self):
        self.asked = []

    async def ask_stream(self, text):
        self.asked.append(text)
        await asyncio.sleep(0)
        yield "Hi there."

    async def stop(self):
        pass


class FakeTurns:
    async def stop(self):
        return "muted"


def utt(i):
    return Utterance(pcm=np.zeros(160, np.int16), opened_at=float(i),
                     speech_s=1.2)


def build(script, kid=False):
    """script: list of (verdict, embedding) answered in order."""
    mouth = FakeMouth()
    floor = Floor(mouth, unspoken=Unspoken(), heard=lambda *a: None,
                  cfg={"background_speech": "off"}, logf=lambda *_: None)
    calls = []
    embeds = []
    it = iter(script)

    def verify(u):
        calls.append(u)
        r = next(it)
        embeds.append(r[1])
        return r

    async def fake_handle(text, spoke_from=None, source="local"):
        return True
    c = call_mod.Call("S23", mouth, floor, FakeTurns(), fake_handle,
                      FakeGuest, verify, GuestRequests(),
                      send=lambda m: None)
    c.kid_mode = kid
    return c, calls


def feed():
    try:
        with open(signals._GUEST_FEED_FILE, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]
    except FileNotFoundError:
        return []


async def scenarios():
    out = {}
    # kid mode off: ignore log carries the label
    c, calls = build([("no_match", A), ("no_match", B), ("unsure", A2),
                      ("match", A)])
    LOGS.clear()
    for i, w in enumerate(("one", "two", "three")):
        await c.on_utterance(utt(i), w)
    await c.on_utterance(utt(9), "this is joe")
    out["off"] = list(LOGS)
    out["off_count"] = c.voices.count
    out["verify_once_each"] = len(calls) == 4
    await c.end("hangup")
    out["after_end"] = c.voices.count

    # Joe only: no label ever taken
    j, _ = build([("match", A), ("match", A)])
    await j.on_utterance(utt(1), "what's on today")
    await j.on_utterance(utt(2), "and tomorrow")
    out["joe_count"] = j.voices.count
    await j.end("hangup")

    # kid mode on: the guest feed and the log carry the label
    signals.guest_feed_reset()
    g, _ = build([("unsure", B), ("unsure", A)], kid=True)
    LOGS.clear()
    await g.on_utterance(utt(1), "tell me a joke")
    if g.reply_task is not None:
        await g.reply_task
    await g.on_utterance(utt(2), "me too")
    if g.reply_task is not None:
        await g.reply_task
    out["on_logs"] = list(LOGS)
    out["on_feed"] = [(r["who"], r.get("voice"), r["text"])
                      for r in feed() if r["who"] == "guest"]
    await g.end("hangup")
    out["on_after_end"] = g.voices.count

    # an embedding-less verdict (too short) is Voice ?, never a new slot
    h, _ = build([("unsure", None)])
    LOGS.clear()
    await h.on_utterance(utt(1), "hm")
    out["none"] = (list(LOGS), h.voices.count)
    await h.end("hangup")

    # a plain-string verify (no embedding) still works
    s, _ = build([])
    s.verify = lambda u: "no_match"
    LOGS.clear()
    await s.on_utterance(utt(1), "plain")
    out["plain"] = list(LOGS)
    await s.end("hangup")

    # two calls: the second restarts at Voice 1
    c1, _ = build([("no_match", B)])
    await c1.on_utterance(utt(1), "x")
    await c1.end("hangup")
    c2, _ = build([("no_match", C)])
    LOGS.clear()
    await c2.on_utterance(utt(1), "y")
    out["second"] = list(LOGS)
    await c2.end("hangup")
    return out


r = asyncio.run(scenarios())

check("8. kid mode off: ignored voices logged Voice 1, Voice 2, Voice 1",
      [x for x in r["off"] if x.startswith("[call] ignored")] == [
          "[call] ignored (Voice 1): one",
          "[call] ignored (Voice 2): two",
          "[call] ignored (Voice 1): three"])
check("9. Joe's verified utterance got no label and took no slot",
      r["joe_count"] == 0 and r["off_count"] == 2
      and not any("this is joe" in x for x in r["off"]))
check("10. the verifier's embedding is reused: verify ran once per "
      "utterance", r["verify_once_each"])
check("11. Call.end() clears every stored embedding",
      r["after_end"] == 0 and r["on_after_end"] == 0)
check("12. kid mode on: the guest log line carries the label",
      "[guest] Voice 1: tell me a joke" in r["on_logs"]
      and "[guest] Voice 2: me too" in r["on_logs"])
check("13. kid mode on: the guest feed line carries the label",
      r["on_feed"] == [("guest", "Voice 1", "tell me a joke"),
                       ("guest", "Voice 2", "me too")])
check("14. no embedding: Voice ? and no slot taken",
      "[call] ignored (Voice ?): hm" in r["none"][0] and r["none"][1] == 0)
check("15. a plain verdict string (no embedding) still routes",
      "[call] ignored (Voice ?): plain" in r["plain"])
check("16. the next call restarts at Voice 1",
      "[call] ignored (Voice 1): y" in r["second"])

# --- nothing about a guest voice on disk ---------------------------------
src = " ".join(open(voiceid.__file__, encoding="utf-8").read().split())
cv = src[src.index("class CallVoices"):]
cv = cv[:cv.index("class Enrollment")] if "class Enrollment" in cv else cv
check("17. CallVoices never opens a file or touches the voiceprint",
      "open(" not in cv and ".save(" not in cv and "json" not in cv
      and "os." not in cv)
after_tmp = set(os.listdir(tmp)) - tmp_before
leaked = []
for name in after_tmp:
    p = os.path.join(tmp, name)
    if os.path.isfile(p):
        body = open(p, encoding="utf-8", errors="replace").read()
        if "[0." in body or "Voice 2" in body.replace("guest", ""):
            # the feed legitimately holds the label and the words said;
            # a vector would show as floats
            if "[0." in body:
                leaked.append(name)
check("18. temp dir: no embedding or vector in any file written",
      not leaked and not any(n.endswith(".npy") for n in after_tmp))
check("19. the working folder gained nothing",
      set(os.listdir(os.getcwd())) == cwd_before)

print()
print("ALL PASS" if not failures else f"FAILED: {failures}")
sys.exit(0 if not failures else 1)
