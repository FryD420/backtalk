# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ears take a frame source. No audio hardware, no model, no disk.

Why this exists. The phone line needs the same VAD endpointing as the
desk mic, fed from frames that arrive over a socket instead. The loop
in Ears._listen_once is moved behind a FrameSource seam, and the desk
path must come out of that move byte-for-byte unchanged. Checks 1 to 5
pin today's behaviour and were run green against the code BEFORE the
seam existed; 6 to 8 are the new API.

The mic is a fake sd.InputStream that hands out scripted 480-sample
frames; the VAD is a fake that calls a frame speech when its first
sample is non-zero; transcribe is a recorder. Every frame carries
distinct sample values, so an array comparison proves exactly which
frames (and in which order) reached transcribe.

Asserts:
  1. listen_once hands transcribe exactly the 8-frame pre-roll ring plus
     the utterance frames, closing after 16 frames of trailing quiet
  2. a 7-speech-frame blip is noise: no transcribe, the ring restarts
     empty, and the next real utterance is the one transcribed
  3. record_held reads while held plus the 6-frame tail (3b: a tap
     under min_s is None and never transcribed)
  4. abort closes the stream promptly and returns None
  5. in_utterance is False after every return (5b: it is True while
     transcribe runs, which the floor relies on)
  6. endpoint over a fake (non-mic) source returns the same pcm
  7. opened_at is time.monotonic() at the 4th speech frame
  8. a source raising mid-read propagates out of endpoint (main.py's
     mic_fails path still sees it)

Run:  .venv/Scripts/python tests/test_ears_source.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from backtalk import ears  # noqa: E402
from backtalk.config import CFG  # noqa: E402

failures: list = []


def check(name, ok):
    print(("  ok   " if ok else "  FAIL ") + name)
    if not ok:
        failures.append(name)


# No device lookup at all: mic_device empty means _mic_index never asks
# the audio system for its device list.
CFG["mic_device"] = ""

FRAME = ears.FRAME_LEN


class ScriptDone(Exception):
    pass


_serial = [0]


def frame(speech: bool) -> np.ndarray:
    """A distinct 480-sample frame. Speech: first sample non-zero."""
    _serial[0] += 1
    n = _serial[0]
    f = np.full(FRAME, 1000 + n, dtype=np.int16)
    f[0] = n if speech else 0
    return f


def script(*parts):
    """parts: (count, speech) pairs -> list of frames."""
    out = []
    for count, speech in parts:
        out.extend(frame(speech) for _ in range(count))
    return out


class FakeStream:
    """Stands in for sd.InputStream: scripted frames, shape (n, 1)."""
    script: list = []
    last = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.frames = list(FakeStream.script)
        self.reads = 0
        self.entered = self.closed = False
        FakeStream.last = self

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *exc):
        self.closed = True
        return False

    def read(self, n):
        assert n == FRAME, n
        if self.reads >= len(self.frames):
            raise ScriptDone("script exhausted")
        f = self.frames[self.reads]
        self.reads += 1
        return f.reshape(-1, 1).copy(), False


class FakeVad:
    def __init__(self, aggressiveness=2):
        self.aggressiveness = aggressiveness

    def is_speech(self, buf, rate):
        assert rate == ears.RATE
        return int(np.frombuffer(buf, dtype=np.int16)[0]) != 0


seen: list = []
in_utt_during: list = []
ears_obj = None


def fake_transcribe(pcm):
    seen.append(pcm.copy())
    in_utt_during.append(ears_obj.in_utterance if ears_obj else None)
    return f"text{len(seen)}"


ears.sd.InputStream = FakeStream
ears.webrtcvad.Vad = FakeVad
ears.transcribe = fake_transcribe

in_utt_after: list = []

# ---- 1. one utterance: 10 silence, 12 speech, 20 silence.
# Opens on the 4th speech frame (index 13); the ring is then the last 8
# frames (6..13). 8 more speech frames make speech_total 8 (the noise
# floor exactly), then 16 silent frames close it at index 37.
# (12, not 10: today's noise rule counts only speech AFTER the open, so
# 10 speech frames would be 6 and be thrown away as a blip.)
FakeStream.script = script((10, False), (12, True), (20, False))
expected_pcm = np.concatenate(FakeStream.script[6:38])
ears_obj = ears.Ears()
text = ears_obj.listen_once()
in_utt_after.append(ears_obj.in_utterance)
check("1. listen_once hands transcribe exactly ring + utterance frames",
      len(seen) == 1 and np.array_equal(seen[0], expected_pcm)
      and text == "text1" and FakeStream.last.reads == 38
      and FakeStream.last.closed)
check("5b. in_utterance is True while transcribe runs",
      in_utt_during == [True])

# ---- 2. a blip, then a real utterance.
# 3 silence (0-2), 7 speech (3-9): opens at 6 with speech_total 3, then
# silence 10..25 closes it as noise and empties the ring. The ring then
# refills from 26; speech 30..41 opens at 33 with ring 26..33, and the
# utterance closes after silence 42..57.
seen.clear()
in_utt_during.clear()
FakeStream.script = script((3, False), (7, True), (20, False),
                           (12, True), (20, False))
expected_after_blip = np.concatenate(FakeStream.script[26:58])
ears_obj = ears.Ears()
text = ears_obj.listen_once()
in_utt_after.append(ears_obj.in_utterance)
calls_after_blip = 0 if len(seen) == 1 and \
    np.array_equal(seen[0], expected_after_blip) else len(seen) or -1
check("2. a 7-frame blip is noise and keeps listening",
      calls_after_blip == 0 and FakeStream.last.reads == 58)

# ---- 3. record_held: held for 10 reads, then the 6-frame tail.
seen.clear()
FakeStream.script = script((20, True))

def is_held():
    s = FakeStream.last
    return s.reads < 10


text = ears.record_held(is_held)
expected_held = np.concatenate(FakeStream.script[:16])
held_pcm = seen[0] if len(seen) == 1 else None
check("3. record_held reads while held plus the 6-frame tail",
      held_pcm is not None and np.array_equal(held_pcm, expected_held)
      and text == "text1" and FakeStream.last.closed)

# 3b. a tap: released at once -> 6 tail frames = 0.18 s < 0.25 s
seen.clear()
FakeStream.script = script((20, True))
text = ears.record_held(lambda: False)
check("3b. a tap under min_s is None and never transcribed",
      text is None and seen == [] and FakeStream.last.reads == 6)

# ---- 4. abort closes promptly
seen.clear()
FakeStream.script = script((40, True))
ears_obj = ears.Ears()
result = ears_obj.listen_once(abort=lambda: True)
frames_read = FakeStream.last.reads
in_utt_after.append(ears_obj.in_utterance)
check("4. abort closes promptly and returns None",
      result is None and frames_read <= 2 and FakeStream.last.closed
      and seen == [])

# ---- 5c. a stream failing mid-utterance still leaves in_utterance False
FakeStream.script = script((10, True))          # opens, then runs dry
ears_obj = ears.Ears()
try:
    ears_obj.listen_once()
    raised_old = False
except ScriptDone:
    raised_old = True
in_utt_after.append(ears_obj.in_utterance)
check("5c. a mic failure mid-utterance propagates out of listen_once",
      raised_old and FakeStream.last.closed)

check("5. in_utterance is False after every return",
      len(in_utt_after) == 4 and not any(in_utt_after))

# ---- new API: endpoint over a FrameSource that is not the mic ----


class ListSource:
    """A FrameSource fed from a list, timestamping every read."""

    def __init__(self, frames, fail_at=None):
        self.frames = list(frames)
        self.fail_at = fail_at
        self.times: list = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        return False

    def read(self):
        if self.fail_at is not None and len(self.times) == self.fail_at:
            raise OSError("line dropped")
        time.sleep(0.002)
        f = self.frames[len(self.times)]
        self.times.append(time.monotonic())
        return f


src_frames = script((10, False), (12, True), (20, False))
expected_pcm = np.concatenate(src_frames[6:38])
seen.clear()
ears_obj = ears.Ears()
src = ListSource(src_frames)
u = ears_obj.endpoint(src)
t_open = src.times[13] if len(src.times) > 13 else -1
check("6. endpoint over a fake source returns the same pcm as the mic path",
      u is not None and np.array_equal(u.pcm, expected_pcm)
      and len(src.times) == 38 and src.closed)
check("6b. endpoint never transcribes; speech_s is 12 frames x 0.03",
      seen == [] and u is not None and abs(u.speech_s - 0.36) < 1e-9)
check("7. opened_at is the monotonic time the 4th speech frame arrived",
      u is not None and abs(u.opened_at - t_open) < 0.05
      and src.times[12] <= u.opened_at <= src.times[14])
check("7b. endpoint leaves in_utterance False on return",
      ears_obj.in_utterance is False)

# the same pcm through listen_once with an explicit source
seen.clear()
ears_obj = ears.Ears()
text = ears_obj.listen_once(source=ListSource(src_frames))
check("6c. listen_once(source=...) transcribes the endpoint pcm",
      text == "text1" and len(seen) == 1
      and np.array_equal(seen[0], expected_pcm))

# record_held over an explicit source
seen.clear()
hsrc = ListSource(script((20, True)))
text = ears.record_held(lambda: len(hsrc.times) < 10, source=hsrc)
check("6d. record_held(source=...) reads held + tail from that source",
      text == "text1" and len(hsrc.times) == 16 and hsrc.closed
      and np.array_equal(seen[0], np.concatenate(hsrc.frames[:16])))

# 8. a source raising mid-utterance
ears_obj = ears.Ears()
bad = ListSource(script((10, False), (12, True), (20, False)), fail_at=20)
try:
    ears_obj.endpoint(bad)
    raised = False
except OSError:
    raised = True
check("8. a source raising mid-read propagates (main.py's mic_fails path "
      "still sees it)", raised and bad.closed
      and ears_obj.in_utterance is False)

# 8b. MicSource: opens the mic on enter, reads one 1-D frame, closes
FakeStream.script = script((2, True))
FakeStream.last = None
mic = ears.MicSource()
opened_early = FakeStream.last is not None
with mic as m:
    got = m.read()
    stream = FakeStream.last
check("8b. MicSource opens on enter, reads exactly today's frame, closes",
      not opened_early and got.shape == (FRAME,) and got.dtype == np.int16
      and np.array_equal(got, FakeStream.script[0])
      and stream.kwargs.get("blocksize") == FRAME
      and stream.kwargs.get("samplerate") == ears.RATE and stream.closed)

print()
if failures:
    print(f"FAILED: {len(failures)}")
    for f in failures:
        print(f"  - {f}")
    sys.exit(1)
print("all checks passed")
