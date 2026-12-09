# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The mouth's sink seam: playback goes to a Sink (the PC device today, a
phone line later), and the PC path behaves exactly as it did before.

No speakers needed: a fake synth (deterministic blocks per sentence) and a
fake OutputStream (sleeps in real time, records every write) stand in for
Kokoro and sounddevice, as in test_mouth_lookahead.py. The fake sink for
the swap checks is in memory too. No audio is written anywhere.

Checks 1 to 3 pin today's behaviour and pass on the code before the seam.

Run:  .venv/Scripts/python tests/test_mouth_sink.py
"""
import sys
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import backtalk  # noqa: E402

# Stub the signal bus and the ducker: no bus file is ever written.
reply_done_calls: list = []
_sig = types.SimpleNamespace(static_stop=lambda: None,
                             set_state=lambda s: None,
                             feed_waveform=lambda p: None,
                             reply_done=lambda: reply_done_calls.append(1),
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

RATE = 24000
BLOCK = 2205
failures: list = []


def check(name, ok):
    print(("  ok   " if ok else "  FAIL ") + name)
    if not ok:
        failures.append(name)


opens: list = []           # one entry per OutputStream constructed
pc_writes: list = []       # (t_start, value, length) on the PC stream


class FakeOut:
    def __init__(self, samplerate, channels, dtype):
        opens.append(samplerate)
        self.rate = samplerate
        self.active = False

    def start(self):
        self.active = True

    def close(self, ignore_errors=False):
        self.active = False

    def write(self, pcm):
        pc_writes.append((time.perf_counter(),
                          int(pcm[0]) if len(pcm) else 0,
                          int(np.count_nonzero(pcm)), len(pcm)))
        time.sleep(len(pcm) / self.rate)


class FakeSink:
    """A sink that is not the PC: records, paces in real time."""

    def __init__(self):
        self.opens: list = []
        self.writes: list = []
        self.cuts = 0
        self.drops = 0
        self.rate = None

    def open(self, rate):
        self.opens.append(rate)
        self.rate = rate

    def write(self, pcm):
        self.writes.append((time.perf_counter(), int(pcm[0]), len(pcm)))
        time.sleep(len(pcm) / self.rate)

    def cut(self):
        self.cuts += 1

    def drop(self):
        self.drops += 1


# Each sentence's audio, by text: distinct constant values per chunk so
# the write log names the chunk, sizes chosen so blocks split unevenly.
SCRIPT = {
    "Alpha one.": [(11, 5000), (12, 3000), (13, 9000)],
    "Bravo two.": [(21, 2205), (22, 7000)],
    "Charlie three.": [(31, 4410), (32, 100), (33, 6000)],
    "Long one.": [(77, 4410)] * 12,                 # 2.2 s
    "Long two.": [(88, 4410)] * 12,
    "After swap.": [(41, 6000)],
    "Fake reply.": [(51, 6000)],
    "PC reply.": [(61, 6000)],
}


def fake_synth(text, timeout=30.0):
    for v, n in SCRIPT[text]:
        time.sleep(0.02)
        yield RATE, np.full(n, v, dtype=np.int16)


mouth.sd = types.SimpleNamespace(OutputStream=FakeOut)
mouth.synth_stream = fake_synth


def expected_blocks(*texts):
    out = []
    for t in texts:
        for v, n in SCRIPT[t]:
            for i in range(0, n, BLOCK):
                out.append((v, min(BLOCK, n - i)))
    return out


def main():
    m = mouth.Mouth()

    # 1 + 2: three sentences through the PC stream
    m.say("Alpha one. Bravo two. Charlie three.")
    m.wait_done(timeout=30)
    blocks = [(v, n) for _, v, _, n in pc_writes]
    check("1. PcSink writes the same blocks, in the same order, as before",
          blocks == expected_blocks("Alpha one.", "Bravo two.",
                                    "Charlie three."))
    check("2. one OutputStream for three sentences (audio law #1)",
          len(opens) == 1)

    # 3: barge-in mid-sentence
    pc_writes.clear()
    m.say("Long one.")
    time.sleep(1.2)
    m.shut_up()
    time.sleep(1.0)
    last_audio = max(i for i, w in enumerate(pc_writes) if w[2])
    tail = [("zeros", n) if nz == 0 else ("audio", n)
            for _, _, nz, n in pc_writes[last_audio + 1:]]
    audio_blocks = sum(1 for w in pc_writes if w[2])
    check("3. shut_up mid-sentence writes the 3 x 2205 zero pad and no "
          "more audio",
          tail == [("zeros", BLOCK)] * 3
          and audio_blocks < len(expected_blocks("Long one.")))

    # 4 + 5: swap to a fake sink mid-reply
    fake = FakeSink()
    pc_writes.clear()
    reply_done_calls.clear()
    try:
        pc = m.sink
        m.say("Long two.")
        time.sleep(1.2)
        gen_before = m._gen
        m.set_sink(fake)
        t_swap = time.perf_counter()
        m.say("After swap.")
        m.wait_done(timeout=10)
        time.sleep(0.3)
        pc_writes_after_swap = sum(1 for t, _, nz, _ in pc_writes
                                   if nz and t > t_swap + 0.05)
        check("4. set_sink(fake) mid-reply: nothing after the swap reaches "
              "the PC stream",
              pc_writes_after_swap == 0
              and [v for _, v, _ in fake.writes] == [41, 41, 41]
              and m.sink is fake)
        check("5. set_sink calls shut_up (the generation moved)",
              m._gen == gen_before + 1)

        # 6: one reply on each sink, swapped between replies
        reply_done_calls.clear()
        m.say("Fake reply.")
        m.wait_done(timeout=10)
        m.set_sink(pc)
        m.say("PC reply.")
        m.wait_done(timeout=10)
        time.sleep(0.2)
        check("6. reply_done fires once per reply on either sink",
              len(reply_done_calls) == 2)
        check("7. back on the PC sink, the same stream is reused "
              "(audio law #1 survives a swap)",
              len(opens) == 1 and any(v == 61 for _, v, _, _ in pc_writes)
              and m.sink is pc)
    except AttributeError as e:
        for n in ("4. set_sink mid-reply", "5. set_sink calls shut_up",
                  "6. reply_done once per reply", "7. same stream reused"):
            check(f"{n} ({e})", False)

    print("FAILED: " + ", ".join(failures) if failures else "ALL OK")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
