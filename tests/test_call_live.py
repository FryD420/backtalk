# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A phone call, wired into the real voice line (Task 3.5).

The REAL amain() runs, with the real PhoneLine on a free loopback port,
the real Floor, Turns, make_handler, Call, Verifier and Enrollment. The
fakes are only at the edges:

  - a fake phone client (a socket speaking the wire format) sends
    scripted PCM; every frame of one utterance carries the same sample
    value K, which keys everything else:
  - fake ears (endpointing by "any nonzero sample"), fake transcribe
    (text keyed by K), fake embedder (K 100-199 is Joe's voice, anything
    else a stranger), a fake guest brain;
  - FakeClient as the live brain's CLI (tests/fakes.py);
  - a playing FakeMouth: chunks finish by themselves (unless paused),
    each recorded with the sink it played on; set_sink is recorded;
  - a fake talk key and record_held.

Every signals path, the brain's session file and the voiceprint file sit
in a temp dir. No audio hardware, no model, no SDK, no audio on disk.

Run:  .venv/Scripts/python tests/test_call_live.py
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

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtalk import signals  # noqa: E402

tmp = tempfile.mkdtemp(prefix="backtalk-calllive-")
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


def full_answer(*sentences):
    def hook(cl, prompt):
        cl.consume(prompt)
        cl.push(message_start(), ftext(" ".join(sentences)), fakes.result())
    return hook

import backtalk.brain as brain_mod  # noqa: E402
import backtalk.call as call_mod  # noqa: E402
import backtalk.guest as guest_mod  # noqa: E402
import backtalk.main as main  # noqa: E402
import backtalk.voiceid as voiceid  # noqa: E402
from backtalk import inbox  # noqa: E402
from backtalk.brain import BgEvent  # noqa: E402
from backtalk.config import CFG  # noqa: E402
from backtalk.ears import Utterance  # noqa: E402
from backtalk.mouth import PcSink, PhoneSink  # noqa: E402
from backtalk.phoneline import Decoder, encode_audio, encode_json  # noqa: E402

failures = []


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


cwd_before = set(os.listdir(os.getcwd()))
tmp_before = set(os.listdir(tmp))

# ---- config for this run: memory only, nothing written back ----------
PORT = free_port()
assert PORT not in (8795, 8797)
CFG.update(phone_line_port=PORT, phone_barge_in=False, inbox_port=0,
           voiceprint_path=os.path.join(tmp, "voiceprint.json"),
           voiceid_accept=0.70, voiceid_reject=0.40,
           voiceid_min_speech_s=1.0, background_speech="idle",
           resume_last_session=False, effort="", mic_mode="ptt",
           permission_mode="ask")
main.QUIT_PHRASES = ["goodbye jarvis"]
brain_mod.SESSION_FILE = os.path.join(tmp, ".backtalk_session")
brain_mod.ClaudeSDKClient = FakeClient
FakeClient.instances.clear()
FakeClient.on_query = full_answer("Ready.")
sys.argv = [sys.argv[0]]

# ---- the edges ---------------------------------------------------------
TEXTS = {
    101: "what's on today",          # Joe
    102: "goodbye jarvis",           # Joe
    103: "tell me a long story",     # Joe
    110: "enroll me please",         # Joe, inside the enrollment window
    201: "hello",                    # a stranger
    202: "stop",                     # a stranger
    204: "desk answer one",          # the desk reply's own sound, echoed
}


TRANSCRIBING = {"n": 0}


def fake_transcribe(pcm):
    # slow, like whisper: the floor sampler sees the "hearing" window
    TRANSCRIBING["n"] += 1
    try:
        time.sleep(0.15)
        return TEXTS.get(int(pcm[0]), "")
    finally:
        TRANSCRIBING["n"] -= 1


class FakeEmbedder:
    model_id = "fake-embedder"
    dim = 4

    def embed(self, pcm):
        k = int(np.asarray(pcm)[0])
        v = [1.0, 0.0, 0.0, 0.0] if 100 <= k < 200 else [0.0, 1.0, 0.0, 0.0]
        return np.array(v, np.float32)


class FakeEars:
    """Endpointing by 'any nonzero sample is speech'; three quiet frames
    close an utterance. Same gate/abort/in_utterance contract as Ears."""
    instances = []

    def __init__(self):
        self.in_utterance = False
        FakeEars.instances.append(self)

    def endpoint(self, source, gate=None, timeout_s=None, abort=None):
        try:
            with source:
                frames, opened, quiet = [], None, 0
                while True:
                    f = source.read()
                    if abort and abort():
                        return None
                    if gate and gate():
                        frames, opened, quiet = [], None, 0
                        self.in_utterance = False
                        continue
                    speech = bool(np.any(f))
                    if opened is None:
                        if speech:
                            opened = time.monotonic()
                            self.in_utterance = True
                            frames = [f]
                        continue
                    frames.append(f)
                    quiet = 0 if speech else quiet + 1
                    if quiet >= 3:
                        return Utterance(np.concatenate(frames), opened, 5.0)
        finally:
            self.in_utterance = False


class FakeGuest:
    instances = []

    def __init__(self, *a, **k):
        self.asked = []
        self.stopped = False
        FakeGuest.instances.append(self)

    async def ask_stream(self, text):
        self.asked.append(text)
        await asyncio.sleep(0)
        yield "Hi there, nice to meet you."

    async def stop(self):
        self.stopped = True


def guest_asked():
    return [t for g in FakeGuest.instances for t in g.asked]


class Ducker:
    def speech_start(self):
        pass

    def speech_end(self, *a):
        pass

    def restore_now(self):
        pass


class PlayingMouth(FakeMouth):
    """FakeMouth that plays by itself (tick() finishes the head chunk)
    unless paused, records the sink every chunk started on, records
    set_sink, and moves the bus state like the real mouth."""

    def __init__(self):
        super().__init__()
        self._sink = PcSink()
        self.sinks_set = []
        self.log = []                 # (text, sink) as each chunk starts
        self.paused = False
        self.ducker = Ducker()

    @property
    def sink(self):
        return self._sink

    def set_sink(self, sink):
        self.sinks_set.append(sink)
        self.shut_up()
        self._sink = sink

    def _start(self):
        if self.queue and not self.queue[0].started:
            self.queue[0].started = True
            self.log.append((self.queue[0].text, self._sink))
            signals.set_state("speaking")

    def tick(self):
        if self.paused or not self.queue:
            return
        self.finish()
        if not self.queue:
            signals.set_state("idle")

    def shutdown(self):
        self.shut_up()

    def wait_done(self, timeout=None):
        while self.queue:
            self.finish()


class FakePTT:
    def __init__(self, key=None):
        self.presses = queue.Queue()

    def wait_press(self):
        return self.presses.get()

    def is_held(self):
        return False


TYPED = {}
PTT = {}


def make_ptt(key):
    PTT["ptt"] = FakePTT(key)
    return PTT["ptt"]


MOUTH = {}


def make_mouth():
    MOUTH["m"] = PlayingMouth()
    return MOUTH["m"]


PTT_TEXT = {"text": "check the desk"}
main.Mouth = make_mouth
main.mouth_mod.start_warming = lambda: None
main.mouth_mod.wait_warm = lambda *a, **k: False
main.warm_ears = lambda: None
main.PTTListener = make_ptt
main.record_held = lambda is_held, **k: PTT_TEXT["text"]
main._typed_reader = lambda q: TYPED.__setitem__("q", q)
call_mod.transcribe = fake_transcribe
call_mod.Ears = FakeEars
guest_mod.GuestBrain = FakeGuest
voiceid.WeSpeakerEmbedder = FakeEmbedder


# ---- the fake phone client ----------------------------------------------
class Phone:
    def __init__(self, device="S23"):
        self.sock = socket.create_connection(("127.0.0.1", PORT), timeout=5)
        self.got = []
        self.closed = False
        self._dec = Decoder()
        self.seq = 0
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
        self.closed = True

    def say(self, k, frames=10):
        pcm = np.full(480, k, np.int16)
        for _ in range(frames):
            self.sock.sendall(encode_audio(self.seq, pcm))
            self.seq += 1

    def json(self, obj):
        self.sock.sendall(encode_json(obj))

    def states(self):
        return [m["state"] for m in self.got if "state" in m]

    def drop(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


async def until(cond, limit=5.0):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if cond():
            return True
        await asyncio.sleep(0.01)
    return bool(cond())


def unspoken_lines():
    try:
        with open(signals._UNSPOKEN_FILE, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]
    except FileNotFoundError:
        return []


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


async def player(m):
    while True:
        await asyncio.sleep(0.01)
        m.tick()


async def quiet(m, floor=None):
    """The mouth has nothing left to say (the ears are gated otherwise)."""
    ok = await until(lambda: not m.queue
                     and (floor is None or not floor.active()))
    await asyncio.sleep(0.05)
    return ok


async def scenario():
    R = {}
    amain_task = asyncio.create_task(main.amain())
    ok = await until(lambda: "m" in MOUTH and "q" in TYPED and "ptt" in PTT
                     and main.ENROLLMENT["obj"] is not None, 10)
    assert ok, "amain never came up"
    m = MOUTH["m"]
    play = asyncio.create_task(player(m))
    # the phone line listens once amain is past boot_controls
    await until(lambda: FakeClient.instances
                and len(FakeClient.instances[-1].sent) >= 1, 10)
    await asyncio.sleep(0.2)
    cl = FakeClient.instances[-1]
    boot_sent = len(cl.sent)

    def brain_sent():
        return cl.sent[boot_sent:]

    R["vp_boot"] = read_json(signals._VOICEPRINT_FILE)
    R["tick"] = signals._hb_tick["fn"] == main.GUEST_REQUESTS.expire

    # ---- call 1 ---------------------------------------------------------
    p = Phone("S23")
    await until(lambda: p.got and main.CURRENT_CALL["call"] is not None)
    await asyncio.sleep(0.05)
    R["call_rec"] = read_json(signals._CALL_FILE) or {}
    # sample "does the floor think the person has it?" all through the
    # call, beside "is the phone hearing something?" and the sink
    SAMPLES = []
    floor0 = main.CURRENT_CALL["call"].floor

    async def sampler():
        while True:
            hearing = (TRANSCRIBING["n"] > 0
                       or any(e.in_utterance for e in FakeEars.instances))
            SAMPLES.append((isinstance(m.sink, PcSink), hearing,
                            bool(floor0._user_active())))
            await asyncio.sleep(0.005)
    samp = asyncio.create_task(sampler())
    R["got0"] = p.got[0] if p.got else None
    R["sink_on_start"] = m.sink
    phone_sink = m.sink

    # CALL_SAY is set for the call and never blocks its caller (a
    # worker thread); the line lands on the loop, on the phone sink
    say = main.CALL_SAY["fn"]
    n = len(m.enqueued)
    t0 = time.monotonic()
    th = threading.Thread(target=say, args=("Okay, I passed that along.",))
    th.start()
    th.join(2)
    R["say_s"] = time.monotonic() - t0
    await until(lambda: len(m.enqueued) > n)
    R["say_sink"] = [s_ for t, s_ in m.log
                     if t == "Okay, I passed that along."]
    await quiet(m)

    # 4. not enrolled: Joe's own voice is unverified (kid mode ON so it
    # would reach the guest)
    await main.apply_control(inbox.Control("kid_mode", "on"), None)
    p.say(101)
    await until(lambda: guest_asked() == ["what's on today"])
    await quiet(m)
    R["t4"] = dict(sent=brain_sent(), asked=guest_asked())

    # 3. a stranger: the guest answers, never the live brain
    p.say(201)
    await until(lambda: guest_asked()[-1:] == ["hello"])
    await quiet(m)
    R["t3"] = dict(sent=brain_sent(), asked=guest_asked())

    # 10. desk enrollment window (Settings) takes the next utterances
    asked_before = list(guest_asked())
    await main.apply_control(inbox.Control("enroll_open", "e-0123456789ab"),
                             None)
    R["vp_window"] = read_json(signals._VOICEPRINT_FILE)
    for _ in range(voiceid.DESK_UTTERANCES):
        n = len(m.enqueued)
        p.say(110)
        await until(lambda: len(m.enqueued) > n)
        await quiet(m)
    R["t10"] = dict(sent=brain_sent(), asked=guest_asked()[len(asked_before):],
                    enrolled=main.ENROLLMENT["obj"].verifier.enrolled,
                    lines=list(m.enqueued[-3:]),
                    vp=read_json(signals._VOICEPRINT_FILE))

    # 2 + 9. now verified: Joe reaches the live brain as a turn
    FakeClient.on_query = full_answer("Nothing much on today.")
    n_states = len(p.states())
    p.say(101)
    await until(lambda: brain_sent() == ["what's on today"])
    await until(lambda: "Nothing much on today." in m.enqueued)
    await quiet(m)
    R["t2"] = dict(sent=brain_sent(),
                   sink=[s for t, s in m.log
                         if t == "Nothing much on today."])
    R["states"] = p.states()[n_states:]

    # 12. a PTT press at the desk mid-call: handled as today, reply on PC
    FakeClient.on_query = full_answer("The desk is fine.")
    PTT["ptt"].presses.put(True)
    await until(lambda: "The desk is fine." in m.enqueued)
    await quiet(m)
    call = main.CURRENT_CALL["call"]
    R["t12"] = dict(sent=brain_sent()[-1:],
                    sink=[s for t, s in m.log if t == "The desk is fine."],
                    live=call is not None and call.live
                    and os.path.exists(signals._CALL_FILE))

    # 18-20. a desk reply on the PC is never cut by the caller's non-Joe
    # lines: a guest "stop" mutes only the call, the guest's answer and a
    # CALL_SAY line wait for the desk reply, then play on the phone
    un_before = len(unspoken_lines())
    cut_before = len(m.cut)
    m.paused = True
    FakeClient.on_query = full_answer("Desk answer one. Desk answer two.")
    PTT["ptt"].presses.put(True)
    await until(lambda: any(t.startswith("Desk answer") for t in m.enqueued))
    await asyncio.sleep(0.1)
    desk_q = [r.text for r in m.queue]
    asked_n = len(guest_asked())
    n_log = len(m.log)
    p.say(202)
    await asyncio.sleep(0.4)
    # the desk reply's own sound reaches the phone mic (kid mode on): an
    # unverified voice, so at most a guest answer that waits; the newer
    # "hello" below replaces it, so it is never even asked
    p.say(204)
    await asyncio.sleep(0.4)
    p.say(201)
    await asyncio.sleep(0.4)
    main.CALL_SAY["fn"]("The boss said yes.")
    await asyncio.sleep(0.3)
    R["busy"] = dict(desk_q=desk_q,
                     queue=[r.text for r in m.queue],
                     cut=m.cut[cut_before:],
                     asked=guest_asked()[asked_n:],
                     unspoken=unspoken_lines()[un_before:],
                     pc=isinstance(m.sink, PcSink))
    m.paused = False
    await until(lambda: any(t == "The boss said yes." for t, _ in m.log[n_log:])
                and any(t == "Hi there, nice to meet you."
                        for t, _ in m.log[n_log:]))
    await quiet(m)
    R["busy_after"] = dict(log=[(t, type(s_).__name__)
                                for t, s_ in m.log[n_log:]],
                           asked=guest_asked()[asked_n:])

    samp.cancel()
    R["samples"] = list(SAMPLES)

    # 5. verified quit ends the CALL, never the voice line
    p.say(102)
    await until(lambda: p.got and p.got[-1].get("call") == "ended")
    await until(lambda: main.CURRENT_CALL["call"] is None)
    await asyncio.sleep(0.1)
    R["t5"] = dict(last=p.got[-1] if p.got else None,
                   alive=not amain_task.done(),
                   call_file=os.path.exists(signals._CALL_FILE),
                   sink_pc=isinstance(m.sink, PcSink))
    p.drop()

    # ---- call 2: the line drops mid-reply ------------------------------
    p2 = Phone("S23")
    await until(lambda: main.CURRENT_CALL["call"] is not None
                and main.CURRENT_CALL["call"] is not call)
    await asyncio.sleep(0.05)
    floor = main.CURRENT_CALL["call"].floor
    # 8. background news arrives during the call: it waits
    ev = main.CURRENT_CALL["call"].turns.brain.events
    ev.put_nowait(BgEvent(BgEvent.TURN_OPEN, "bg1", info=None))
    ev.put_nowait(BgEvent(BgEvent.SENTENCE, "bg1", text="The build is green."))
    ev.put_nowait(BgEvent(BgEvent.TURN_CLOSE, "bg1", reason="result"))
    await asyncio.sleep(0.3)
    R["news_during"] = [t for t in m.enqueued if t.startswith("Heads up")
                        or "build is green" in t]

    # 6 + 7. a reply in flight, then the socket goes
    story = ["Once upon a time there was a fox.", "The fox was clever.",
             "It ran very far away."]

    def open_story(c, prompt):
        c.consume(prompt)
        c.push(message_start(), ftext(" ".join(story)))
    FakeClient.on_query = open_story
    p2.say(103)
    await until(lambda: story[0] in m.enqueued)
    m.paused = True
    await asyncio.sleep(0.1)
    playing_on_phone = [s for t, s in m.log if t == story[0]]
    n_log = len(m.log)
    p2.drop()
    await until(lambda: main.CURRENT_CALL["call"] is None)
    # the CLI turn keeps talking after the drop: filed, never spoken
    cl.push(ftext("And that was the whole story."), fakes.result())
    await asyncio.sleep(0.3)
    m.paused = False
    await asyncio.sleep(0.6)
    await quiet(m)
    after = m.log[n_log:]
    R["t6"] = unspoken_lines()
    R["t7"] = dict(sink=m.sink, playing_on_phone=playing_on_phone,
                   pc_chunks=[t for t, s in after
                              if any(x in t for x in story + ["whole story"])])
    R["news_after"] = [t for t, s in after if t.startswith("Heads up")]
    R["news_sink"] = [s for t, s in after if t.startswith("Heads up")]
    R["loop_alive"] = not amain_task.done()

    # ---- the voice line closes from the desk ---------------------------
    TYPED["q"].put("goodbye jarvis")
    try:
        await asyncio.wait_for(amain_task, 10)
        R["amain_exit"] = True
    except Exception as e:
        R["amain_exit"] = repr(e)
    PTT["ptt"].presses.put(True)          # release the key waiter thread
    try:
        socket.create_connection(("127.0.0.1", PORT), timeout=1).close()
        R["listener_stopped"] = False
    except OSError:
        R["listener_stopped"] = True
    play.cancel()
    R["phone_sink_type"] = type(phone_sink)
    return R


def _watchdog():
    # a wiring bug must fail the suite, never hang it
    time.sleep(120)
    print("FAIL watchdog: the scenario hung for 120 s", flush=True)
    os._exit(2)


threading.Thread(target=_watchdog, daemon=True).start()
try:
    R = asyncio.run(scenario())
except BaseException:
    import traceback
    traceback.print_exc()
    print("FAILED: the scenario raised", flush=True)
    os._exit(1)

call_rec = R["call_rec"]
check("0. boot publishes .voice_voiceprint (not enrolled, no window)",
      isinstance(R["vp_boot"], dict) and R["vp_boot"]["enrolled"] is False
      and R["vp_boot"]["window"] is None)
check("1. call start writes .voice_call with the gui's device name and "
      "replies started",
      call_rec.get("device") == "S23" and R["got0"] == {"call": "started"})
check("1a. the call's sink is a PhoneSink",
      R["phone_sink_type"] is PhoneSink)
check("2. verified utterance reaches the live brain as a turn, its reply "
      "on the phone sink",
      R["t2"]["sent"] == ["what's on today"]
      and R["t2"]["sink"] and all(isinstance(s, PhoneSink)
                                  for s in R["t2"]["sink"]))
check("3. unverified utterance never reaches the live brain; the guest "
      "answers",
      R["t3"]["sent"] == [] and R["t3"]["asked"][-1:] == ["hello"])
check("4. not enrolled = fail closed: Joe's own voice goes to the guest",
      R["t4"]["sent"] == [] and R["t4"]["asked"] == ["what's on today"])
check("5. verified 'goodbye jarvis' ends the call; amain keeps running",
      R["t5"]["last"] == {"call": "ended", "reason": "quit"}
      and R["t5"]["alive"] and not R["t5"]["call_file"]
      and R["t5"]["sink_pc"])
un = R["t6"]
check("6. socket loss mid-reply: unplayed text to .voice_unspoken as "
      "call_dropped",
      bool(un) and un[-1]["reason"] == "call_dropped"
      and any("whole story" in u["text"] for u in un
              if u["reason"] == "call_dropped")
      and any("fox" in u["text"] for u in un
              if u["reason"] == "call_dropped"))
t7 = R["t7"]
check("7. after the call the sink is PcSink and nothing from the cut reply "
      "plays on it",
      isinstance(t7["sink"], PcSink) and t7["pc_chunks"] == []
      and t7["playing_on_phone"]
      and isinstance(t7["playing_on_phone"][0], PhoneSink))
check("8. background news waits during the call and plays after (on the PC)",
      R["news_during"] == [] and len(R["news_after"]) == 1
      and R["news_after"][0].startswith("Heads up")
      and isinstance(R["news_sink"][0], PcSink))
check("9. state frames reach the phone: thinking then speaking",
      R["states"][:2] == ["thinking", "speaking"])
t10 = R["t10"]
check("10. an enroll_open window takes the next call utterances and never "
      "routes them",
      t10["sent"] == [] and t10["asked"] == [] and t10["enrolled"]
      and "Voiceprint saved." in t10["lines"]
      and R["vp_window"]["window"]["stage"] == "desk"
      and t10["vp"]["enrolled"] is True and t10["vp"]["window"] is None)
t12 = R["t12"]
check("12. PTT press during a call is handled as today and its reply plays "
      "on the PC sink, then the call carries on",
      t12["sent"] == ["check the desk"] and t12["sink"]
      and all(isinstance(s, PcSink) for s in t12["sink"]) and t12["live"])
check("13. the voice line keeps running after a drop and closes cleanly",
      R["loop_alive"] and R["amain_exit"] is True)

B = R["busy"]
check("18. a guest 'stop' and a guest utterance during a desk reply cut "
      "nothing of it",
      B["desk_q"] and B["queue"] == B["desk_q"] and B["cut"] == []
      and B["pc"]
      and not any("Desk answer" in u["text"] for u in B["unspoken"]))
_S = R["samples"]
_pc_hear = [ua for pc, hear, ua in _S if pc and hear]
_ph_hear = [ua for pc, hear, ua in _S if not pc and hear]
check("18a. while a desk reply plays on the PC, the phone hearing "
      "something (the caller, noise, the reply's own echo) never pauses it",
      len(_pc_hear) > 5 and not any(_pc_hear))
check("18b. on the call's own playback, phone hearing still holds the "
      "floor (news and the call's reply wait)",
      any(_ph_hear))
check("18c. the desk reply's echo on the phone never starts a guest "
      "reply while the desk reply plays, and is never asked at all",
      B["asked"] == [] and "desk answer one" not in guest_asked())
check("19. the guest's answer and a CALL_SAY line wait while the desk "
      "reply plays (the guest is not even asked yet)",
      B["asked"] == [] and "The boss said yes." not in B["queue"])
BA = R["busy_after"]
_desk = [k for t, k in BA["log"] if t.startswith("Desk answer")]
_call = [k for t, k in BA["log"]
         if t in ("The boss said yes.", "Hi there, nice to meet you.")]
_order = [t for t, _ in BA["log"]]
check("20. then the desk reply finishes on the PC and both caller lines "
      "play on the phone, after it",
      _desk and all(k == "PcSink" for k in _desk)
      and len(_call) == 2 and all(k == "PhoneSink" for k in _call)
      and BA["asked"] == ["hello"]
      and max(i for i, t in enumerate(_order) if t.startswith("Desk"))
      < min(i for i, t in enumerate(_order)
            if t in ("The boss said yes.", "Hi there, nice to meet you.")))
check("21. shutdown stops the phone line listener",
      R["listener_stopped"] is True)
check("14. GUEST_REQUESTS.expire rides the heartbeat tick",
      R["tick"] is True)
check("15. CALL_SAY never blocks and speaks on the phone sink",
      R["say_s"] < 0.5 and R["say_sink"]
      and isinstance(R["say_sink"][0], PhoneSink))
_sent = []
_ps = PhoneSink(lambda seq, pcm: _sent.append(pcm.size),
                lambda obj: True, sleep=lambda s_: None)
_ps.open(24000)
_ps.write(np.ones(100, np.int16))       # under one frame: carried
_had = _ps._carry.size
_ps.open(24000)
check("16. PhoneSink.open drops a stale half frame from the last reply",
      _had > 0 and _ps._carry.size == 0)

import inspect  # noqa: E402
_src = inspect.getsource(main.amain)
check("17. boot republishes .voice_voiceprint before the heartbeat starts",
      0 <= _src.find("enrollment.publish()")
      < _src.find("signals.heartbeat_start("))

DOCUMENTED = {".voice_state", ".voice_heartbeat", ".voice_call",
              ".voice_unspoken", ".voice_guest_feed", ".voice_kid_mode",
              ".voice_voiceprint", ".voice_activity", ".voice_reply_done",
              ".voice_guest_request", ".voice_permission", ".voice_heard",
              ".voice_waveform", ".voice_direction", "voiceprint.json",
              ".backtalk_session"}
new_files = ((set(os.listdir(tmp)) - tmp_before)
             | (set(os.listdir(os.getcwd())) - cwd_before))
check("11. no audio on disk: temp dir and cwd gain only the documented "
      "JSON files", new_files <= DOCUMENTED)
if not new_files <= DOCUMENTED:
    print("   new files:", sorted(new_files))
vp_file = read_json(CFG["voiceprint_path"]) or {}
check("11a. the voiceprint file holds numbers only (no pcm key)",
      set(vp_file) == voiceid.VoicePrint.KEYS)

print()
print("FAILED: " + ", ".join(failures) if failures else "ALL PASS",
      flush=True)
# os._exit: the fake key/stdin waiters are executor threads; never let
# interpreter shutdown wait on one
os._exit(1 if failures else 0)
