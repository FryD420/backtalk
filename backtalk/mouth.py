# backtalk: talk to your Claude Code agent out loud.
# Copyright (C) 2026 Jared Rhodenizer
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The mouth — streaming sentence-chunked TTS, played through one
long-lived output stream.

Default engine: Kokoro, in-process. Local, free, no server, no API key,
~0.2s to first audio once warm. Optional premium engine: ElevenLabs on
YOUR key — read from the system keychain, never from a file (see
_get_elevenlabs_key) — with Kokoro as the automatic fallback: the voice
degrades instead of going mute if the cloud fails.

Sentences are synthesized one at a time and queued for playback, so the
first sentence is audible while later ones are still rendering. Playback
is cancellable mid-word: set the stop event and the speaker goes silent
within one audio block plus the device buffer (~0.15s).

Two threads, not one: a synth thread renders chunks AHEAD of the one
playing (LOOKAHEAD deep), so when a chunk ends the next one's audio is
already sitting there finished and plays with no gap. One thread doing
render-then-play-then-render put a synth-latency-plus-prebuffer pause
(~1s) at every chunk boundary, while the text had long since reached the
screen. A generation counter ties the two threads together for barge-in:
shut_up() bumps it, and every chunk rendered or queued under the old
generation is dropped instead of played.

HARD-WON AUDIO LAW #1 — ONE long-lived OutputStream, reused for every
sentence for the life of the process. A fresh stream per sentence gives
an audible onset blip or a beat of dead air on plenty of audio setups
(USB interfaces, Bluetooth, streaming mixers that latch onto each new
stream late). Proven by A/B test; do not "simplify" this away.

HARD-WON AUDIO LAW #2 — buffer ~0.75s of synthesized audio before a
sentence starts playing, so a slower machine never underruns into
slow-motion garble.
"""
import os
import queue
import re
import shutil
import sys
import tempfile
import threading
import time
from typing import Callable, Protocol

import numpy as np
import sounddevice as sd

from backtalk.config import CFG
from backtalk.vlog import log

KOKORO_RATE = 24000
EL_RATE = 44100
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

_pipe = None
_pipe_lock = threading.Lock()


def _ensure_espeak():
    """kokoro phonemizes through system espeak-ng (its bundled loader
    ships a broken build path — found the hard way; upstream's own docs
    say install the system package). Help phonemizer find it in the
    usual homes when the env isn't already set."""
    if os.environ.get("PHONEMIZER_ESPEAK_LIBRARY"):
        return
    candidates = (
        "/opt/homebrew/lib/libespeak-ng.dylib",       # macOS arm64 (brew)
        "/usr/local/lib/libespeak-ng.dylib",          # macOS intel (brew)
        "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1",  # debian/ubuntu
        "/usr/lib/libespeak-ng.so.1",                 # other linux
        "C:\\Program Files\\eSpeak NG\\libespeak-ng.dll",       # windows
        "C:\\Program Files (x86)\\eSpeak NG\\libespeak-ng.dll",
    )
    for lib in candidates:
        if os.path.exists(lib):
            os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = lib
            break


# Set the moment the TTS pipeline can actually render a word. Anything
# queued before this fires waits ~30 s in silence, and on this machine a
# talk-key press in that window flushes the queue — so the greeting and
# the resume recap were silently destroyed before they ever played
# (2026-08-26). Callers use wait_warm() to hold speech until it is real.
_warm_event = threading.Event()


def is_warm() -> bool:
    """True once the voice can actually speak."""
    return _warm_event.is_set()


def wait_warm(timeout: float | None = None) -> bool:
    """Block until the voice is loaded. False on timeout."""
    return _warm_event.wait(timeout)


def start_warming():
    """Begin loading the voice NOW, in the background, without needing
    something queued first. Cheap to call twice — warm() is idempotent
    under its lock."""
    threading.Thread(target=warm, daemon=True, name="mouth-warm").start()


# Every espeak library filename phonemizer might copy, on any platform. A
# directory holding exactly one of these and nothing else is a phonemizer
# scratch dir and is not plausibly anything else.
_ESPEAK_LIB_NAMES = (
    "espeak-ng.dll",
    "libespeak-ng.dll",
    "libespeak-ng.so",
    "libespeak-ng.so.1",
    "libespeak-ng.dylib",
)


def _is_orphan_espeak_tempdir(path: str) -> bool:
    """True only for a directory whose ENTIRE contents are one espeak
    library. That signature is what makes it safe to point a delete at a
    shared temp folder: one file, and its name is one of five."""
    try:
        entries = os.listdir(path)
    except OSError:
        return False
    return len(entries) == 1 and entries[0] in _ESPEAK_LIB_NAMES


def _sweep_orphan_espeak_tempdirs():
    """Delete espeak scratch dirs left behind by previous runs.

    phonemizer copies the espeak shared library into a fresh temp dir for
    every backend it builds, because espeak-ng keeps its state in globals
    and the loader refuses the same file twice. Kokoro builds several
    backends, so ONE start leaves several behind.

    On POSIX that cleanup rides a finalizer and usually happens. On
    Windows phonemizer can only register it with atexit, and atexit does
    not run when a process is KILLED rather than exited -- so anything
    stopping the voice line by terminating it, which is most launchers and
    every supervisor, leaks every directory it ever made. Sixty had piled
    up on the machine where this was found, and fifteen were sitting on
    the author's own Mac when it was reviewed: the POSIX path is not as
    reliable as it looks either. The count only ever grows.

    Patching phonemizer where it is installed is not a fix, because the
    launcher runs a dependency sync that would overwrite it. Sweeping at
    our own startup bounds the total at one run's worth instead.

    Two things make deleting from a shared temp folder safe, and only the
    first is ours: the signature above is narrow enough that nothing else
    matches it, and anything we are not permitted to remove raises and is
    skipped. On Windows a loaded library cannot be deleted at all, so a
    live instance is protected by the OS rather than by us noticing it.
    POSIX does not work that way, but a process that has already mapped
    the library keeps it after the unlink, so a running instance is
    unharmed either way.
    """
    root = tempfile.gettempdir()
    swept = 0
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        path = os.path.join(root, name)
        if not os.path.isdir(path) or not _is_orphan_espeak_tempdir(path):
            continue
        try:
            shutil.rmtree(path)
            swept += 1
        except OSError:
            pass          # in use, or not ours. Leaving it is correct.
    if swept:
        log(f"[mouth] swept {swept} orphaned espeak temp dir(s)")


def warm():
    """Load the Kokoro pipeline (first call downloads the model to the
    HF cache). Called at startup while the greeting text is composed."""
    global _pipe
    with _pipe_lock:
        if _pipe is None:
            _ensure_espeak()
            # Before kokoro makes this run's scratch dirs, clear the ones
            # earlier runs could not clean up on their way out.
            _sweep_orphan_espeak_tempdirs()
            from kokoro import KPipeline
            # The voice name's first letter IS the language pipeline:
            # a=American English, b=British English, e/f/h/i/j/p/z = the
            # other shipped languages. bm_lewis -> 'b'.
            lang = (CFG["voice"] or "bm_lewis")[0]
            log(f"[mouth] loading kokoro (lang '{lang}', "
                f"voice {CFG['voice']})...")
            _pipe = KPipeline(lang_code=lang)
            log("[mouth] voice ready")
        _warm_event.set()
    return _pipe


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_RE.split(text.strip()) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _stream_kokoro(text: str):
    """One sentence -> int16 PCM chunks at 24kHz, in-process."""
    pipe = warm()
    try:
        speed = float(CFG.get("speed") or 1.0)
    except (TypeError, ValueError):
        speed = 1.0
    for _, _, audio in pipe(text, voice=CFG["voice"], speed=speed):
        a = np.asarray(audio, dtype=np.float32)
        if a.size:
            yield (np.clip(a, -1.0, 1.0) * 32767).astype(np.int16)


def _stream_elevenlabs(text: str, timeout: float):
    """ElevenLabs -> ffmpeg streaming decode -> int16 PCM at 44.1kHz.

    THE ELEVENLABS DOCTRINE, learned the expensive way:
    - fetch mp3_44100_128 and decode locally (raw 44.1k PCM needs their
      Pro tier; the mp3 decode hides inside network wait anyway)
    - turbo model, stability 0.5, similarity 0.75
    - never the multilingual model for English, never style above 0 —
      both make delivery slow and dull
    - their site previews are MASTERED demo clips; raw API output never
      matches them, so master locally (the ffmpeg chain in config)
    ffmpeg reads stdin as we feed it, so playback still starts before
    synthesis finishes."""
    import subprocess

    import httpx

    el = CFG["elevenlabs"]
    key = _get_elevenlabs_key()
    url = (f"https://api.elevenlabs.io/v1/text-to-speech/"
           f"{el['voice_id']}/stream?output_format=mp3_44100_128")
    proc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "quiet", "-i", "pipe:0",
         "-af", el["master"],
         "-f", "s16le", "-ar", str(EL_RATE), "-ac", "1", "pipe:1"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    feed_error: list = []

    def _feed():
        try:
            with httpx.stream("POST", url, headers={"xi-api-key": key},
                              json={"text": text, "model_id": el["model"],
                                    "voice_settings": {
                                        "stability": 0.5,
                                        "similarity_boost": 0.75}},
                              timeout=timeout) as r:
                r.raise_for_status()
                for chunk in r.iter_bytes(chunk_size=4096):
                    proc.stdin.write(chunk)
        except Exception as e:
            feed_error.append(e)
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass

    t = threading.Thread(target=_feed, daemon=True)
    t.start()
    carry = b""
    got_audio = False
    while True:
        data = proc.stdout.read(8820)
        if not data:
            break
        data = carry + data
        usable = len(data) - (len(data) % 2)
        carry = data[usable:]
        if usable:
            got_audio = True
            yield np.frombuffer(data[:usable], dtype=np.int16)
    proc.wait(timeout=10)
    if feed_error and not got_audio:
        raise feed_error[0]


_el_key_cache: str | None = None


def _key_slot() -> str:
    """The credential-store entry name, so someone who already keeps a key
    under their own name points at it instead of storing a second copy."""
    return str(CFG["elevenlabs"].get("key_slot") or "backtalk-elevenlabs")


def _get_elevenlabs_key() -> str:
    """The API key, from the most secure store available — NEVER from a
    file in this repo. Lookup order:
      1. macOS Keychain, item `backtalk-elevenlabs` by default (change it
         with elevenlabs.key_slot) — seed it once with:
         security add-generic-password -a "$USER" -s backtalk-elevenlabs -T /usr/bin/security -w
         (it prompts for the secret; -T lets this code read it without a
         GUI prompt every launch)
      2. Linux secret-tool (libsecret):
         secret-tool store --label backtalk service backtalk-elevenlabs
      3. the ELEVENLABS_API_KEY environment variable — the last-resort
         fallback, and the only option on Windows for now. Know the
         tradeoff: an export line in a shell profile is a plaintext key
         on disk, which is exactly what the keychain path avoids."""
    global _el_key_cache
    if _el_key_cache is not None:
        return _el_key_cache
    import subprocess
    key = ""
    try:
        if sys.platform == "darwin":
            r = subprocess.run(["security", "find-generic-password",
                                "-s", _key_slot(), "-w"],
                               capture_output=True, text=True, timeout=5)
            if r.returncode == 0:
                key = r.stdout.strip()
        elif sys.platform.startswith("linux"):
            from shutil import which
            if which("secret-tool"):
                r = subprocess.run(["secret-tool", "lookup", "service",
                                    _key_slot()],
                                   capture_output=True, text=True, timeout=5)
                if r.returncode == 0:
                    key = r.stdout.strip()
    except Exception:
        pass
    _el_key_cache = key or os.environ.get("ELEVENLABS_API_KEY", "")
    return _el_key_cache


def _elevenlabs_ready() -> bool:
    el = CFG["elevenlabs"]
    return bool(el.get("enabled") and el.get("voice_id")
                and _get_elevenlabs_key())


def synth_stream(text: str, timeout: float = 30.0):
    """One sentence -> yields (sample_rate, pcm_chunk) as the TTS
    renders. ElevenLabs when configured, Kokoro otherwise — and Kokoro
    as the fallback on ANY ElevenLabs failure. Degrade, never mute."""
    if _elevenlabs_ready():
        try:
            for pcm in _stream_elevenlabs(text, timeout):
                yield EL_RATE, pcm
            return
        except Exception as e:
            log(f"[mouth] elevenlabs failed ({str(e)[:60]}) — "
                f"falling back to {CFG['voice']}")
    for pcm in _stream_kokoro(text):
        yield KOKORO_RATE, pcm


LOOKAHEAD = 2      # chunks rendered ahead of the one playing
_DONE = object()   # end-of-render marker on a _Render's pcm queue


class _Render:
    """One chunk's audio in flight from the synth thread to the player.
    PCM blocks stream through `pcm` as they render (rate is set before
    the first one lands), _DONE closes it. `gen` is the barge-in
    generation the chunk was ordered under; stale means shut_up() has
    happened since and the chunk must never play.

    Created at ENQUEUE time, not render time, and handed back to the
    caller: the floor (floor.py) keeps the record so it can tell which of
    the chunks it fed are still waiting, which one is playing, and which
    were pulled back. `started`/`finished` are set by the player,
    `dropped` by yield_floor() or shut_up(), all under Mouth._lock. A
    dropped render is never played, and the synth thread stops making
    audio for it the moment it notices."""
    __slots__ = ("text", "gen", "pcm", "rate", "directions",
                 "started", "finished", "dropped")

    def __init__(self, text: str, gen: int, directions=None):
        self.text = text
        self.gen = gen
        # the chunk's stage directions, published when its audio starts
        self.directions = directions
        self.pcm: queue.Queue = queue.Queue()
        self.rate: int | None = None
        self.started = False
        self.finished = False
        self.dropped = False


class Sink(Protocol):
    """Where the mouth's audio goes. The PC device today (PcSink), a phone
    line later. Driven by the player thread only, one render at a time.

    open(rate)  ready to take int16 mono PCM at this rate; called before
                every render, so it must be cheap when nothing changed
    write(pcm)  blocking and paced in real time, like a device write: the
                barge-in checks around it rely on it returning per block
    cut()       barge-in: end what is playing cleanly, keep the line open
    drop()      the self-heal path after an error: forget the line, the
                next open() rebuilds it"""

    def open(self, rate: int) -> None: ...
    def write(self, pcm: np.ndarray) -> None: ...
    def cut(self) -> None: ...
    def drop(self) -> None: ...


class PcSink:
    """The PC output device, through ONE long-lived sounddevice stream
    (audio law #1). Moved out of Mouth unchanged; sd.OutputStream is still
    looked up through the module name, so a test's fake replaces it."""

    def __init__(self):
        # The one persistent output stream (audio law #1).
        # Player-thread-only — never touch from other threads.
        self._out: sd.OutputStream | None = None
        self._out_rate: int | None = None

    def open(self, rate: int) -> None:
        self._get_out(rate)

    def write(self, pcm: np.ndarray) -> None:
        self._out.write(pcm)

    def cut(self) -> None:
        self._cut()

    def drop(self) -> None:
        self._drop_out()

    def _get_out(self, rate: int) -> sd.OutputStream:
        """The long-lived stream (audio law #1). Reopened only when the
        sample rate changes (ElevenLabs 44.1k <-> Kokoro 24k fallback:
        rare, costs at most one blip on the switch)."""
        if self._out is not None and self._out_rate == rate:
            # Guarded, because the stream can die UNDER us: the ears
            # rebuild the whole audio system to recover from a device
            # change (see ears._reopen_after_device_change), and that
            # closes every open stream including this one. Touching a
            # dead stream raises rather than returning False, so the
            # check has to be the try, not an `if`. Falling through
            # rebuilds it, which is what the rest of this method does.
            try:
                if not self._out.active:
                    self._out.start()
                return self._out
            except Exception:
                log("[mouth] the output stream went away, reopening")
        self._drop_out()
        self._out = sd.OutputStream(samplerate=rate, channels=1, dtype="int16")
        self._out_rate = rate
        self._out.start()
        return self._out

    def _cut(self):
        """Barge-in cut: stop feeding audio and pad the line with a beat
        of silence — the stream itself NEVER stops (an abort+restart here
        re-triggers the onset blip on latch-happy audio setups). Cost:
        the device buffer (~0.1s) plays out after the kill order — half a
        syllable of tail."""
        try:
            zeros = np.zeros(2205, dtype=np.int16)
            for _ in range(3):
                self._out.write(zeros)
        except Exception:
            self._drop_out()

    def _drop_out(self):
        """Close and forget the stream — the next sentence reopens
        fresh. The self-heal path for device errors (interface
        unplugged, audio mixer restarted)."""
        if self._out is not None:
            try:
                self._out.close(ignore_errors=True)
            except Exception:
                pass
        self._out = None
        self._out_rate = None


PHONE_RATE = 16000
PHONE_FRAME = 320                 # 20 ms downlink frames (wire format)
_LP_TAPS = 64
_LP_CUTOFF = 7600.0


def _lowpass(fs: float) -> np.ndarray:
    """64-tap windowed-sinc (Hann) low-pass at 7.6 kHz for a signal at
    `fs`, unity gain at DC."""
    n = np.arange(_LP_TAPS) - (_LP_TAPS - 1) / 2
    h = np.sinc(2 * _LP_CUTOFF / fs * n) * np.hanning(_LP_TAPS)
    return h / h.sum()


class _Resampler:
    """24 kHz or 44.1 kHz int16 -> 16 kHz float, numpy only, state carried
    across blocks so a sentence split into blocks resamples as one signal.

    24k: upsample x2 (zero-stuff), low-pass at 7.6 kHz, decimate x3.
    44.1k: low-pass at 7.6 kHz, then linear interpolation (np.interp)."""

    def __init__(self, rate: int):
        if rate not in (KOKORO_RATE, EL_RATE):
            raise ValueError(f"phone sink cannot resample {rate} Hz")
        self.rate = rate
        if rate == KOKORO_RATE:
            self._h = _lowpass(2 * rate) * 2      # x2 restores zero-stuff gain
        else:
            self._h = _lowpass(rate)
        self._hist = np.zeros(_LP_TAPS - 1)       # filter input history
        self._phase = 0                           # 24k: next pick in block
        self._n_in = 0                            # 44.1k: filtered so far
        self._n_out = 0                           # 44.1k: emitted so far
        self._prev = 0.0                          # 44.1k: last filtered

    def _filter(self, x: np.ndarray) -> np.ndarray:
        buf = np.concatenate((self._hist, x))
        self._hist = buf[-(_LP_TAPS - 1):]
        return np.convolve(buf, self._h, mode="valid")

    def process(self, pcm: np.ndarray) -> np.ndarray:
        x = np.asarray(pcm, dtype=np.float64)
        if not x.size:
            return np.zeros(0)
        if self.rate == KOKORO_RATE:
            up = np.zeros(2 * x.size)
            up[::2] = x
            y = self._filter(up)
            out = y[self._phase::3]
            self._phase = (self._phase - y.size) % 3
            return out
        y = self._filter(x)
        step = self.rate / PHONE_RATE
        # absolute input index of y[0] is _n_in; _prev sits at _n_in - 1
        last = self._n_in + y.size - 1
        k_end = int(np.floor(last / step))
        out = np.zeros(0)
        if k_end >= self._n_out:
            pos = np.arange(self._n_out, k_end + 1) * step
            idx = np.arange(self._n_in - 1, last + 1)
            out = np.interp(pos, idx, np.concatenate(([self._prev], y)))
            self._n_out = k_end + 1
        self._prev = float(y[-1])
        self._n_in += y.size
        return out


class PhoneSink:
    """The mouth's audio down the phone line: resampled to 16 kHz, cut
    into 20 ms frames (320 samples), each sent with an increasing `seq`.

    PACED IN REAL TIME, never more than `lead_s` of audio ahead of the
    wall clock. The floor, Mouth.outstanding and reply_done all assume a
    write takes as long as its audio, as the PC device does; a sink that
    returned at network speed would make a 10 s reply look finished in
    50 ms. The lead is the phone's jitter cushion, and also the most a
    barge-in can leave queued at the far end, which is why cut() tells
    the phone to drop its queue ({"flush": true}).

    The pace runs from the first frame after a cut (or the first ever)
    and carries across sentences, so the lead never stacks up between
    them. A stall (synth slower than real time, the gap between replies)
    re-anchors it: the line is never handed a burst to "catch up".

    The line can end under us (hang-up, socket loss), and after
    Mouth.set_sink() swaps back to the PC this sink can still get a write
    and a cut for a moment. Neither ever raises: a refused or failing
    send is logged once per sink and the audio is dropped, still paced,
    so the mouth's timing does not lurch on the way out."""

    def __init__(self, send_audio: Callable[[int, np.ndarray], None],
                 send_json: Callable[[dict], None],
                 clock=time.monotonic, sleep=time.sleep, lead_s=0.2):
        self._send_audio = send_audio
        self._send_json = send_json
        self._clock = clock
        self._sleep = sleep
        self._lead = float(lead_s)
        self._rs: _Resampler | None = None
        self._carry = np.zeros(0, dtype=np.int16)    # < one frame, 16 kHz
        self._seq = 0                                # per call, wraps 2^32
        self._t0: float | None = None                # pace origin
        self._sent = 0.0                             # audio s since _t0
        self._line_down = False

    # -- Sink ---------------------------------------------------------

    def open(self, rate: int) -> None:
        """Ready for `rate` (24000 Kokoro, 44100 ElevenLabs); a fresh
        resampler every render, and no half frame carried over from the
        last one (a stale tail would open the next reply). ValueError for
        any other rate."""
        self._rs = _Resampler(rate)
        self._carry = np.zeros(0, dtype=np.int16)

    def write(self, pcm: np.ndarray) -> None:
        if self._rs is None:
            return
        y = self._rs.process(pcm)
        y = np.clip(np.rint(y), -32768, 32767).astype(np.int16)
        buf = np.concatenate((self._carry, y)) if self._carry.size else y
        n = (buf.size // PHONE_FRAME) * PHONE_FRAME
        self._carry = buf[n:].copy()
        for i in range(0, n, PHONE_FRAME):
            self._pace()
            self._send(buf[i:i + PHONE_FRAME])

    def cut(self) -> None:
        """Barge-in: the phone drops its queued audio, the pace and any
        half frame are forgotten, the line stays open."""
        self._flush()

    def drop(self) -> None:
        """Self-heal: as cut(), and forget the rate (next open rebuilds)."""
        self._flush()
        self._rs = None

    # -- inside -------------------------------------------------------

    def ahead(self) -> float:
        """Seconds of audio sent beyond the wall clock since the pace
        began; 0 when no pace is running."""
        if self._t0 is None:
            return 0.0
        return max(0.0, self._sent - (self._clock() - self._t0))

    def _pace(self):
        frame_s = PHONE_FRAME / PHONE_RATE
        now = self._clock()
        if self._t0 is None:
            self._t0 = now                       # fresh pace
        elif now - self._t0 > self._sent:
            self._t0 = now - self._sent          # a stall: no catch-up burst
        over = self._sent + frame_s - (now - self._t0) - self._lead
        if over > 0:
            self._sleep(over)

    def _send(self, frame: np.ndarray):
        ok = False
        try:
            ok = self._send_audio(self._seq, frame) is not False
        except Exception as e:
            self._down(e)
        else:
            if not ok:
                self._down(None)
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        self._sent += PHONE_FRAME / PHONE_RATE

    def _flush(self):
        self._t0 = None
        self._sent = 0.0
        self._carry = np.zeros(0, dtype=np.int16)
        if self._rs is not None:
            self._rs = _Resampler(self._rs.rate)
        try:
            if self._send_json({"flush": True}) is False:
                self._down(None)
        except Exception as e:
            self._down(e)

    def _down(self, err):
        if not self._line_down:
            self._line_down = True
            why = f" ({str(err)[:60]})" if err is not None else ""
            log(f"[mouth] phone line is not taking audio{why}; "
                f"dropping the downlink quietly")


class Mouth:
    def __init__(self):
        from backtalk.ducking import Ducker
        self._q: queue.Queue = queue.Queue()            # (gen, text) in
        self._ready: queue.Queue = queue.Queue(maxsize=LOOKAHEAD)
        self._stop = threading.Event()
        self._speaking = threading.Event()
        # Barge-in generation: shut_up() bumps it, and anything ordered
        # under an older one is dropped wherever it's found. _pending
        # counts current-generation chunks not yet played — "queue
        # empty" stopped meaning "nothing left" once rendering ran ahead
        # of playback, so the speaking flag and wait_done key off this.
        self._gen = 0
        self._pending = 0
        # Every current-generation render not yet finished, in order: what
        # yield_floor() walks to find the chunks that have not started.
        self._order: list[_Render] = []
        self._lock = threading.Lock()
        # Where playback goes (PcSink: the one persistent output stream,
        # audio law #1). Player-thread-only — set_sink() parks a new one
        # in _next_sink and the player swaps it in between renders.
        self._sink: Sink = PcSink()
        self._next_sink: Sink | None = None
        self.ducker = Ducker()  # public: PTT ducks for the USER's voice too
        self._synth = threading.Thread(target=self._render_loop, daemon=True)
        self._synth.start()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    @property
    def speaking(self) -> bool:
        return self._speaking.is_set()

    @property
    def outstanding(self) -> int:
        """Chunks queued, rendering or playing in the current generation.
        The floor paces itself on this (one playing, one rendered ahead)
        instead of handing a whole reply over at once."""
        with self._lock:
            return max(0, self._pending)

    @property
    def sink(self) -> Sink:
        """The sink playback goes to: the one waiting to be swapped in, if
        set_sink() has been called and the player has not reached a render
        boundary yet, else the one in use."""
        with self._lock:
            return (self._next_sink if self._next_sink is not None
                    else self._sink)

    def set_sink(self, sink: Sink) -> None:
        """Send playback somewhere else (the PC device, a phone line).

        Thread-safe. A shut_up() first, so nothing half-played crosses
        sinks: the render that was playing is cut on the OLD sink, and the
        player swaps the new one in before the next render, never in the
        middle of one. The old sink is not dropped: the PC stream stays
        open for the life of the process (audio law #1) and is reused when
        playback comes back to it; a phone sink is closed by its call.

        The OLD sink can still get a write() and a cut() for a moment
        after this returns (up to ~0.4 s: the block in flight, then the
        cut), because the player only notices the stop between blocks. A
        sink must take that quietly even if its line has already ended
        (PhoneSink does)."""
        self._shut_up(next_sink=sink)

    def say(self, text: str):
        """Queue text (split to sentences) for speech."""
        for s in split_sentences(text):
            self._enqueue(s)

    def say_chunk(self, text: str, directions=None):
        """Queue text as ONE TTS request, no sentence splitting — fuller
        chunks get livelier prosody (single short sentences come out
        dull).

        `directions` are the stage directions this chunk carried. They are
        published on the signal bus when this chunk's audio STARTS, which
        is why they travel with it instead of firing at parse time."""
        text = text.strip()
        if text:
            return self._enqueue(text, directions)
        return None

    def _enqueue(self, text: str, directions=None):
        """MERGED 2026-09-02. Two designs met on this one queue: ours
        carries the barge-in GENERATION and counts what is outstanding so
        the render thread can run ahead of the player; theirs carries the
        chunk's stage DIRECTIONS so they can be published the instant the
        audio starts. Neither is optional, so the item carries all three
        and nothing was dropped."""
        with self._lock:
            r = _Render(text, self._gen, directions or None)
            self._pending += 1
            self._order.append(r)
            self._q.put(r)
        return r

    def yield_floor(self) -> list:
        """Pull back every chunk that has not started playing and return
        them, in order, as (text, directions). The chunk that IS playing
        always finishes: this is the floor making room for news at the
        next chunk boundary, not a barge-in.

        LAND MINE: this must NEVER touch _gen. Bumping the generation is
        shut_up()'s job, and it would cut the playing chunk mid-word (see
        TROUBLESHOOTING point 6). Instead each pulled render is flagged
        `dropped`: the player skips it, the synth thread stops rendering
        it, and _pending is corrected here so the reply never looks
        finished in between (no reply_done, no idle flicker)."""
        out = []
        with self._lock:
            keep = []
            for r in self._order:
                if r.gen == self._gen and not r.started and not r.dropped:
                    r.dropped = True
                    self._pending -= 1
                    out.append((r.text, r.directions))
                elif not r.dropped:
                    keep.append(r)
            self._order = keep
        # Take the dropped renders out of both queues: that frees the
        # lookahead slots for whatever the floor queues next. Anything NOT
        # dropped goes back in order -- another thread (the greeting, a
        # console line) may have enqueued between the lock and here, and
        # discarding it would leave _pending counting a chunk that never
        # plays, i.e. a mouth stuck "speaking" forever.
        for q_ in (self._q, self._ready):
            kept = []
            try:
                while True:
                    item = q_.get_nowait()
                    if not item.dropped:
                        kept.append(item)
            except queue.Empty:
                pass
            for item in kept:
                try:
                    q_.put_nowait(item)   # never block the caller's loop
                except queue.Full:
                    log("[mouth] yield_floor: lookahead full, a chunk "
                        "was lost re-queueing")
                    with self._lock:
                        item.dropped = True
                        self._pending -= 1
        return out

    def shut_up(self):
        """Barge-in: stop current playback and flush everything queued
        or rendering. Bump the generation FIRST, then raise stop: the
        player clears stop and then checks the generation, and that
        order pair is what leaves no window for a dead chunk to play."""
        self._shut_up()

    def _shut_up(self, next_sink: "Sink | None" = None):
        """shut_up(), optionally parking a new sink in the SAME locked
        step as the generation bump, so no render of the new generation
        can start on the old sink in between (set_sink)."""
        with self._lock:
            if next_sink is not None:
                self._next_sink = next_sink
            self._gen += 1
            self._pending = 0
            for r in self._order:
                if not r.finished:
                    r.dropped = True
            self._order = []
        self._stop.set()
        for q_ in (self._q, self._ready):
            try:
                while True:
                    q_.get_nowait()
            except queue.Empty:
                pass

    def shutdown(self):
        """Exit path: stop playback and restore the music SYNCHRONOUSLY
        (the debounced restore timer dies with the process otherwise)."""
        self.shut_up()
        self.ducker.restore_now()

    def wait_done(self, timeout: float | None = None):
        """Block until everything queued has played."""
        import time
        deadline = None if timeout is None else time.time() + timeout
        while self._pending > 0 or self._speaking.is_set():
            time.sleep(0.05)
            if deadline and time.time() > deadline:
                return

    def _render_loop(self):
        """Synth thread: render chunks in order, LOOKAHEAD ahead of the
        player. A render is handed over BEFORE it's filled, so the first
        chunk still starts after the prebuffer rather than after the
        whole render; _ready's bound is what throttles the lookahead."""
        while True:
            r = self._q.get()
            gen = r.gen
            if gen != self._gen or r.dropped:
                continue
            self._ready.put(r)
            if r.dropped:
                # pulled back while waiting for a lookahead slot: the
                # player skips it, so do not render a word of it
                r.pcm.put(_DONE)
                continue
            try:
                for rate, pcm in synth_stream(r.text):
                    if gen != self._gen or r.dropped:
                        break     # barged in / pulled back: stop rendering
                    r.rate = rate
                    r.pcm.put(pcm)
            except Exception as e:
                log(f"[mouth] synth error: {e}")
            finally:
                r.pcm.put(_DONE)

    def _run(self):
        from backtalk import signals
        while True:
            r = self._ready.get()
            self._stop.clear()
            with self._lock:
                if self._next_sink is not None:
                    # between renders: the only place the sink changes
                    self._sink, self._next_sink = self._next_sink, None
                if r.gen != self._gen or r.dropped:
                    # stale, or pulled back by yield_floor(): its _pending
                    # was already settled by whoever dropped it
                    continue
                r.started = True
            self._speaking.set()
            self.ducker.speech_start()
            signals.static_stop()     # thinking sound dies when speech starts
            signals.set_state("speaking")
            try:
                self._play_render(r)
            except Exception as e:
                log(f"[mouth] synth/play error: {e}")
            finally:
                with self._lock:
                    r.finished = True
                    if r.gen == self._gen:
                        self._pending -= 1
                        try:
                            self._order.remove(r)
                        except ValueError:
                            pass
                    done = self._pending <= 0
                if done:
                    self._speaking.clear()
                    # The reply has genuinely stopped talking, as opposed to
                    # the gap between two sentences of the same reply.
                    signals.reply_done()
                    self.ducker.speech_end()
                    signals.set_state("idle")

    def _play_render(self, r: _Render, block: int = 2205,
                     prebuffer_s: float = 0.75):
        """Play one render as it fills, with the head-start buffer (audio
        law #2) — already satisfied instantly for any chunk that finished
        rendering while the previous one played. stop() reacts ~50ms.
        The sample rate comes from whichever engine actually answered."""
        from backtalk import signals
        head: list = []
        banked = 0
        finished = False
        while True:
            pcm = r.pcm.get()
            if pcm is _DONE:
                finished = True
                break
            head.append(pcm)
            banked += len(pcm)
            if banked >= int(r.rate * prebuffer_s):
                break
        if not head:
            return
        try:
            self._sink.open(r.rate)
            # AUDIO STARTS HERE: the head buffer is full and the first write
            # is next. Publishing now is what puts a screen cue on the spoken
            # word rather than seconds ahead of it. THEIRS, kept whole - only
            # the source of the directions changed, because on this branch a
            # chunk reaches the player as a _Render rather than as a bare
            # sentence, so they travel on the render itself.
            if r.directions:
                from backtalk import signals as _sig
                _sig.direction(r.directions)

            def _write(pcm):
                for i in range(0, len(pcm), block):
                    if self._stop.is_set():
                        return False
                    self._sink.write(pcm[i:i + block])
                    # Re-check after the blocking write: a barge-in
                    # landing mid-block must not let feed_waveform
                    # re-assert "speaking" over a fresh "listening".
                    if self._stop.is_set():
                        return False
                    signals.feed_waveform(pcm[i:i + block])
                return True
            for pcm in head:
                if not _write(pcm):
                    self._sink.cut()
                    return
            while not finished:
                pcm = r.pcm.get()
                if pcm is _DONE:
                    break
                if not _write(pcm):
                    self._sink.cut()
                    return
        except Exception:
            self._sink.drop()
            raise


if __name__ == "__main__":
    m = Mouth()
    m.say(sys.argv[1] if len(sys.argv) > 1 else
          "Voice check. The mouth is alive, and it is very good to be heard.")
    m.wait_done(timeout=60)
