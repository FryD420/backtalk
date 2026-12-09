# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The phone sink: the mouth's audio down the phone line at 16 kHz, in
20 ms frames, paced in real time, flushed on barge-in.

Checks 1 to 5 drive PhoneSink alone with a fake clock and sleep (sleep
advances the clock), so pacing is exact and the run is instant. Checks 6
and 7 put a real Mouth on a PhoneSink with a fake synth and the real
clock, as test_mouth_sink.py does. The "line" is two in-memory callables:
no socket, no speakers, and no audio is written anywhere.

Run:  .venv/Scripts/python tests/test_phone_sink.py
"""
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import backtalk  # noqa: E402

# Stub the signal bus and the ducker: no bus file is ever written.
reply_done_times: list = []
_sig = types.SimpleNamespace(static_stop=lambda: None,
                             set_state=lambda s: None,
                             feed_waveform=lambda p: None,
                             reply_done=lambda: reply_done_times.append(
                                 time.monotonic()),
                             direction=lambda d: None)
sys.modules["backtalk.signals"] = _sig
backtalk.signals = _sig


class _Ducker:
    def speech_start(self): pass
    def speech_end(self): pass
    def restore_now(self): pass


_duck = types.SimpleNamespace(Ducker=_Ducker)
sys.modules["backtalk.ducking"] = _duck
backtalk.ducking = _duck

import backtalk.mouth as mouth  # noqa: E402

logged: list = []
mouth.log = logged.append

failures: list = []


def check(name, ok):
    print(("  ok   " if ok else "  FAIL ") + name)
    if not ok:
        failures.append(name)


class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.slept = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        if s > 0:
            self.t += s
            self.slept += s


class FakeLine:
    """Records what the sink sends, with the fake clock's time."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.frames: list = []        # (t, seq, pcm)
        self.json: list = []          # (t, obj)
        self.lock = threading.Lock()

    def send_audio(self, seq, pcm):
        with self.lock:
            self.frames.append((self.clock(), seq, np.array(pcm)))
        return True

    def send_json(self, obj):
        with self.lock:
            self.json.append((self.clock(), obj))
        return True


def tone(freq, rate, secs, amp=10000.0):
    n = int(rate * secs)
    return (amp * np.sin(2 * np.pi * freq * np.arange(n) / rate)).astype(
        np.int16)


def db(x):
    x = np.asarray(x, dtype=np.float64)
    return 20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-12)


def feed(sink, pcm, block=2205):
    for i in range(0, len(pcm), block):
        sink.write(pcm[i:i + block])


def through(rate, pcm):
    """pcm at `rate` through a fresh sink; returns the 16 kHz output."""
    clk = FakeClock()
    line = FakeLine(clk)
    s = mouth.PhoneSink(line.send_audio, line.send_json, clock=clk,
                        sleep=clk.sleep)
    s.open(rate)
    feed(s, pcm)
    return np.concatenate([f for _, _, f in line.frames])


def snapshot():
    out = set()
    for root in (tempfile.gettempdir(), os.getcwd()):
        try:
            out |= {os.path.join(root, n) for n in os.listdir(root)}
        except OSError:
            pass
    return out


def main():
    before = snapshot()

    # 1 + 2: one second at 24 kHz, fake clock
    clk = FakeClock()
    line = FakeLine(clk)
    s = mouth.PhoneSink(line.send_audio, line.send_json, clock=clk,
                        sleep=clk.sleep, lead_s=0.2)
    s.open(24000)
    t_start = clk()
    feed(s, tone(440, 24000, 1.0))
    frames = [f for _, _, f in line.frames]
    sent_samples = sum(len(f) for f in frames)
    check("1. one second of 24 kHz audio becomes 16000 samples in 50 "
          "frames of 320",
          sent_samples == 16000 and len(frames) == 50
          and all(len(f) == 320 and f.dtype == np.int16 for f in frames)
          and [q for _, q, _ in line.frames] == list(range(50)))
    max_lead = max((i + 1) * 0.02 - (t - t_start)
                   for i, (t, _, _) in enumerate(line.frames))
    check("2. pacing: never more than 0.2 s ahead of the clock",
          max_lead <= 0.2 + 1e-6 and clk.t - t_start >= 0.8 - 1e-6)

    # 3 + 4: what the filter keeps and what it kills (skip the edges)
    def mid(x):
        q = len(x) // 8
        return x[q:-q]
    t_in = tone(1000, 24000, 1.0)
    db_in, db_out = db(mid(t_in)), db(mid(through(24000, t_in)))
    check("3. a 1 kHz tone survives (energy within 1 dB)",
          abs(db_in - db_out) < 1.0)
    t11 = tone(11000, 24000, 1.0)
    atten = db(mid(t11)) - db(mid(through(24000, t11)))
    check("4. an 11 kHz tone is attenuated by at least 30 dB (no aliasing "
          "into the band)", atten >= 30)

    # 5: cut flushes and the next write paces from scratch
    clk = FakeClock()
    line = FakeLine(clk)
    s = mouth.PhoneSink(line.send_audio, line.send_json, clock=clk,
                        sleep=clk.sleep)
    s.open(24000)
    feed(s, tone(440, 24000, 0.5))
    lead_before = s.ahead()
    s.cut()
    flushed = [o for _, o in line.json] == [{"flush": True}]
    lead_after = s.ahead()
    slept0, n0 = clk.slept, len(line.frames)
    feed(s, tone(440, 24000, 0.2))       # 0.2 s: fits the lead, no sleep
    fresh = clk.slept == slept0 and len(line.frames) - n0 == 10
    seqs = [q for _, q, _ in line.frames]
    check("5. cut() sends flush and the next write starts a fresh pace",
          flushed and lead_after == 0 and lead_before > 0.15 and fresh
          and seqs == list(range(len(seqs))))

    # 8: 44.1 kHz (ElevenLabs) to 16 kHz
    t44 = tone(1000, 44100, 1.0)
    o44 = through(44100, t44)
    check("8. 44.1 kHz: one second becomes 16000 samples (+-1 frame) and "
          "a 1 kHz tone survives",
          abs(len(o44) - 16000) <= 320
          and abs(db(mid(t44)) - db(mid(o44))) < 1.0)
    a44 = db(mid(tone(11000, 44100, 1.0))) - db(mid(through(
        44100, tone(11000, 44100, 1.0))))
    check("9. 44.1 kHz: an 11 kHz tone is attenuated by at least 30 dB",
          a44 >= 30)

    # 10: a closed line is tolerated quietly
    logged.clear()
    clk = FakeClock()
    calls = {"a": 0, "j": 0}

    def dead_audio(seq, pcm):
        calls["a"] += 1
        return False

    def raising_json(obj):
        calls["j"] += 1
        raise OSError("line gone")
    s = mouth.PhoneSink(dead_audio, raising_json, clock=clk,
                        sleep=clk.sleep)
    raised = False
    try:
        s.open(24000)
        feed(s, tone(440, 24000, 0.5))
        s.cut()
        feed(s, tone(440, 24000, 0.5))
        s.cut()
        s.drop()

        def raising_audio(seq, pcm):
            raise OSError("gone")
        s2 = mouth.PhoneSink(raising_audio, raising_json, clock=clk,
                             sleep=clk.sleep)
        s2.open(24000)
        feed(s2, tone(440, 24000, 0.2))
        s2.cut()
    except Exception as e:
        raised = True
        print(f"    raised {e!r}")
    check("10. a closed line: write/cut never raise, at most one log line "
          "per sink", not raised and calls["a"] > 0 and len(logged) <= 2)

    # 11: open refuses an unknown rate
    try:
        mouth.PhoneSink(lambda *a: True, lambda o: True).open(22050)
        bad = False
    except ValueError:
        bad = True
    check("11. open() refuses a rate it cannot resample", bad)

    # 6 + 7: a real Mouth on a PhoneSink, real clock
    SCRIPT = {"Long phone.": [(0, 4410)] * 12,        # 2.2 s
              "Short phone.": [(0, 4410)] * 6}        # 1.1 s

    def fake_synth(text, timeout=30.0):
        for _, n in SCRIPT[text]:
            time.sleep(0.01)
            yield 24000, tone(300, 24000, n / 24000)

    mouth.synth_stream = fake_synth
    mouth.sd = types.SimpleNamespace(OutputStream=None)  # PC never opened
    m = mouth.Mouth()
    line = FakeLine()
    ps = mouth.PhoneSink(line.send_audio, line.send_json)
    m.set_sink(ps)

    m.say("Long phone.")
    time.sleep(1.2)
    m.shut_up()
    t_stop = time.monotonic()
    time.sleep(0.6)
    frames_after_stop = sum(1 for t, _, _ in line.frames if t > t_stop)
    check("6. Mouth on a PhoneSink: shut_up mid-reply stops sending within "
          "one 2205-sample block",
          frames_after_stop <= 7 and len(line.frames) > 10
          and any(o == {"flush": True} for _, o in line.json))

    reply_done_times.clear()
    audio_s = 1.1
    t_say = time.monotonic()
    m.say("Short phone.")
    m.wait_done(timeout=10)
    time.sleep(0.1)
    reply_done_t = (reply_done_times[0] - t_say) if reply_done_times else -1
    check("7. reply_done fires when the paced audio has been sent, not "
          "before", reply_done_t >= audio_s - 0.2)

    # 12: Mouth.sink returns a parked sink even when it is falsy
    class Falsy(mouth.PcSink):
        def __bool__(self):
            return False
    f = Falsy()
    with m._lock:
        m._next_sink = f
    got = m.sink
    with m._lock:
        m._next_sink = None
    check("12. Mouth.sink returns the parked sink even if it is falsy",
          got is f)

    # cwd: anything new counts. Temp dir: other programs write there all
    # the time, so only an audio-looking or backtalk-named entry counts.
    tmp = tempfile.gettempdir()
    new = {p for p in snapshot() - before
           if not os.path.basename(p).startswith("__pycache__")
           and (os.path.dirname(p) != tmp
                or p.lower().endswith((".wav", ".pcm", ".raw", ".mp3",
                                       ".flac", ".ogg", ".npy"))
                or "backtalk" in p.lower())}
    check("13. no audio on disk: nothing new in the temp dir or cwd",
          not new)

    print("FAILED: " + ", ".join(failures) if failures else "ALL OK")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
