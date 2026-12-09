# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The loopback phone line (Task 3.3): framing, one call at a time,
refusals, the re-chunking frame source and signals.on_state.

Real loopback sockets on free ports only (never 8797), a fake client
that speaks the framing, no audio hardware, nothing written to disk.

Run:  .venv/Scripts/python tests/test_phoneline.py
"""
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtalk import signals  # noqa: E402
from backtalk.phoneline import (  # noqa: E402
    Decoder, PhoneLine, PhoneSource, WireError, encode, encode_audio,
    encode_json, parse_control)

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def free_port():
    """Ask the OS for a currently-unused loopback port, then let it go."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_for(pred, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


class Client:
    """A fake jarvis-gui relay: raw socket, frames in, frames out."""

    def __init__(self, port):
        self.s = socket.create_connection(("127.0.0.1", port), timeout=5)

    def send(self, data):
        self.s.sendall(data)

    def drain(self, timeout=3.0):
        """Read until the server closes (or timeout). Returns
        (json messages, audio frames, closed)."""
        self.s.settimeout(timeout)
        dec = Decoder()
        msgs, audio, closed = [], [], False
        try:
            while True:
                chunk = self.s.recv(65536)
                if not chunk:
                    closed = True
                    break
                for kind, payload in dec.feed(chunk):
                    if kind == 1:
                        msgs.append(json.loads(payload))
                    else:
                        audio.append(payload)
        except (socket.timeout, TimeoutError):
            pass
        except OSError:
            closed = True
        return msgs, audio, closed

    def close(self):
        try:
            self.s.close()
        except OSError:
            pass


class Rec:
    """Records every PhoneLine callback."""

    def __init__(self, source=None):
        self.starts, self.closes, self.controls, self.audio = [], [], [], []
        self.logs = []
        self.source = source

    def on_start(self, device, token=None):
        self.starts.append(device)

    def on_audio(self, seq, pcm):
        self.audio.append((seq, pcm))
        if self.source is not None:
            self.source.push(pcm)

    def on_control(self, msg, token=None):
        self.controls.append(msg)

    def on_close(self, reason, token=None):
        self.closes.append(reason)

    def log(self, line):
        self.logs.append(line)

    def line(self, port):
        return PhoneLine(port, self.on_start, self.on_audio, self.on_control,
                         self.on_close, self.log)


START = encode_json({"call": "start", "device": "S23"})

# nothing written to disk by anything below
_tmp_before = set(os.listdir(tempfile.gettempdir()))
_cwd_before = set(os.listdir(os.getcwd()))

# 1-2. golden bytes, typed from the plan's wire format
check("1. golden bytes: {'call':'end'}",
      encode_json({"call": "end"}).hex() == "010000000e7b2263616c6c223a22656e64227d")
check("2. golden bytes: audio seq 1 [1, -1]",
      encode_audio(1, np.array([1, -1], np.int16)).hex() == "020000000800000001" + "0100ffff")
check("2. encode is type, uint32 big-endian length, payload",
      encode(1, b"x") == b"\x01\x00\x00\x00\x01x")

# 3. a frame split across reads decodes once
d = Decoder()
raw = encode_json({"call": "end"})
decoded = []
for i in range(len(raw)):
    decoded += d.feed(raw[i:i + 1])
check("3. a frame split across reads decodes once", decoded == [(1, b'{"call":"end"}')])
d = Decoder()
two = d.feed(raw + encode_audio(7, np.array([5, 6], np.int16)))
check("3. two frames in one read decode as two",
      two == [(1, b'{"call":"end"}'), (2, b"\x00\x00\x00\x07\x05\x00\x06\x00")])


def raises_wire(data):
    try:
        Decoder().feed(data)
    except WireError:
        return True
    return False


check("8. decoder: unknown type", raises_wire(b"\x03\x00\x00\x00\x01x"))
check("8. decoder: zero length", raises_wire(b"\x01\x00\x00\x00\x00"))
check("8. decoder: length over 65536 refused on the header alone",
      raises_wire(b"\x02\x00\x01\x00\x01"))
check("8. decoder: JSON over 4096 bytes", raises_wire(encode(1, b"{" + b" " * 4095 + b"}")))
check("8. decoder: odd PCM byte count", raises_wire(encode(2, b"\x00\x00\x00\x01\x01\x02\x03")))
check("8. decoder: audio with no samples", raises_wire(encode(2, b"\x00\x00\x00\x01")))
check("8. decoder: PCM over 19200 bytes", raises_wire(encode(2, b"\x00" * (4 + 19202))))
check("8. decoder: 19200 bytes of PCM is fine",
      not raises_wire(encode(2, b"\x00" * (4 + 19200))))

# parse_control: only the gui-to-backtalk table
pc = lambda o: parse_control(json.dumps(o).encode())
check("parse_control: call/start with device",
      pc({"call": "start", "device": "S23"}) == {"call": "start", "device": "S23"})
check("parse_control: call/end", pc({"call": "end"}) == {"call": "end"})
check("parse_control: enroll/car", pc({"enroll": "car"}) == {"enroll": "car"})
check("parse_control: everything else is None",
      all(pc(o) is None for o in (
          {"call": "start"}, {"call": "start", "device": 5}, {"call": "start", "device": ""},
          {"call": "start", "device": "S23", "x": 1}, {"call": "end", "reason": "x"},
          {"call": "started"}, {"enroll": "desk"}, {"state": "idle"}, ["call"], "end")))
check("parse_control: junk bytes are None",
      parse_control(b"\xff\xfe") is None and parse_control(b"{nope") is None)

# 9-10. binding
r = Rec()
off = r.line(0)
r_off = off.start()
check("10. port 0 means off: start returns None and binds nothing",
      r_off is None and off.address is None)

port = free_port()
r = Rec()
line = r.line(port)
got_port = line.start()
bound_host = line.address[0] if line.address else None
check("9. the listener binds 127.0.0.1 only", got_port == port and bound_host == "127.0.0.1")
check("9. start logs the listening line", any("listening on 127.0.0.1:" in s for s in r.logs))
r2 = Rec()
check("9. a second bind on a taken port returns None, never raises",
      r2.line(port).start() is None)

# 4. one call at a time
c1 = Client(port)
c1.send(START)
check("4. call start reaches on_start with the gui's device name",
      wait_for(lambda: r.starts == ["S23"]))
check("4. send_json reaches the current call", line.send_json({"call": "started"}) is True)
c2 = Client(port)
c2.send(encode_json({"call": "start", "device": "S23b"}))
msgs1, _, closed1 = c1.drain()
old_got = msgs1[-1] if msgs1 else None
check("4. a second connection replaces the first, which gets ended/replaced",
      old_got == {"call": "ended", "reason": "replaced"} and closed1
      and msgs1[0] == {"call": "started"})
check("4. on_close('replaced') fires for the old call, then on_start for the new",
      wait_for(lambda: r.starts == ["S23", "S23b"]) and r.closes == ["replaced"])

# 6. close_current('shutdown')
line.send_json({"call": "started"})
line.close_current("shutdown")
msgs2, _, closed2 = c2.drain()
got = msgs2[-1] if msgs2 else None
check("6. close_current('shutdown') tells the client and closes",
      got == {"call": "ended", "reason": "shutdown"} and closed2)
check("6. on_close fires once for it", wait_for(lambda: r.closes == ["replaced", "shutdown"]))
check("6. with no call live, send_json is a quiet no-op",
      line.send_json({"state": "idle"}) is False and line.send_audio(0, np.zeros(320, np.int16)) is False)
line.close_current("shutdown")
check("6. close_current with no call is a no-op", r.closes == ["replaced", "shutdown"])
c1.close()
c2.close()

# 5. a first message other than call/start is refused and closed
for first in (encode_json({"call": "end"}), encode_audio(0, np.zeros(480, np.int16)),
              encode_json({"call": "start"})):
    c = Client(port)
    c.send(first)
    msgs, _, closed = c.drain()
    refused = msgs == [{"call": "ended", "reason": "refused"}]
    c.close()
    check("5. a first message other than call/start is refused and closed", refused and closed)
check("5. a refused connection never starts or ends a call",
      r.starts == ["S23", "S23b"] and r.closes == ["replaced", "shutdown"])

# hang-up from the gui, then a dropped socket
c = Client(port)
c.send(START)
wait_for(lambda: len(r.starts) == 3)
c.send(encode_json({"call": "end"}))
msgs, _, closed = c.drain()
check("hangup: {'call':'end'} ends with reason hangup and closes",
      msgs == [{"call": "ended", "reason": "hangup"}] and closed
      and wait_for(lambda: r.closes[-1:] == ["hangup"]))
c.close()

c = Client(port)
c.send(START)
wait_for(lambda: len(r.starts) == 4)
c.send(encode_json({"enroll": "car"}) + encode_json({"state": "idle"}))
check("controls after start go to on_control; anything else is logged, not fatal",
      wait_for(lambda: r.controls == [{"enroll": "car"}])
      and wait_for(lambda: any("refused" in s and "control" in s for s in r.logs)))
check("downlink audio reaches the client",
      line.send_audio(0, np.array([1, -1], np.int16)) is True)
c.close()
check("a lost socket ends the call as dropped",
      wait_for(lambda: r.closes[-1:] == ["dropped"]) and line.send_json({"x": 1}) is False)

# 8. an oversize length or unknown type closes the connection
results = []
for bad in (b"\x02\x00\x01\x00\x01", b"\x09\x00\x00\x00\x01x"):
    n = len(r.starts)
    c = Client(port)
    c.send(START)
    wait_for(lambda: len(r.starts) == n + 1)
    c.send(bad)
    _, _, closed = c.drain()
    results.append(closed)
    c.close()
closed_on_bad = all(results)
check("8. an oversize length or unknown type closes the connection", closed_on_bad)
check("8. a bad frame ends the call (on_close)",
      wait_for(lambda: r.closes[-2:] == ["refused", "refused"]))
n = len(r.starts)
c = Client(port)
c.send(START + bytes([9, 0, 0, 0, 1]) + b"x")      # a good start and junk in one read
_, _, closed = c.drain()
c.close()
check("8. a start and a bad frame in one read: the start counts, then it closes",
      closed and len(r.starts) == n + 1 and wait_for(lambda: r.closes[-1:] == ["refused"]))

# 7. 1 KB of uplink in odd sizes comes out as 480-sample frames, nothing lost
src = PhoneSource()
r.source = src
c = Client(port)
c.send(START)
rng = np.random.default_rng(3)
sent = rng.integers(-30000, 30000, 960, dtype=np.int16)    # 1920 bytes, two frames
sizes = [1, 7, 101, 333, 50, 13, 455]
assert sum(sizes) == 960
off_ = 0
blob = b""
for seq, n in enumerate(sizes):
    blob += encode_audio(seq, sent[off_:off_ + n])
    off_ += n
for i in range(0, len(blob), 97):              # and the TCP reads split too
    c.send(blob[i:i + 97])
    time.sleep(0.001)
with src:
    frames = [src.read(), src.read()]
    t0 = time.monotonic()
    quiet = src.read()
    waited = time.monotonic() - t0
check("7. 1 KB of uplink in odd sizes comes out as 480-sample frames, nothing lost",
      all(f.shape == (480,) and f.dtype == np.int16 for f in frames)
      and np.array_equal(np.concatenate(frames), sent))
check("7. a quiet line reads a silence frame after about 30 ms",
      quiet.shape == (480,) and not quiet.any() and 0.02 <= waited < 0.5)
check("7. uplink seq arrives in order, no gap logged",
      [s for s, _ in r.audio] == list(range(len(sizes)))
      and not any("gap" in s for s in r.logs))
c.send(encode_audio(9, np.zeros(2, np.int16)))   # 7 -> 9: a gap
c.send(encode_json({"call": "end"}))
c.drain()
c.close()
check("7. a seq gap is logged as a count, never fatal",
      wait_for(lambda: any("gap" in s for s in r.logs))
      and r.closes[-1] == "hangup")
r.source = None
src.push(np.ones(480, np.int16))
check("7. a closed source drops what is pushed", (src.close() or True) and not src.read().any())

# a callback that raises never takes the line down
boom = Rec()
boom.on_start = lambda d, t=None: (_ for _ in ()).throw(RuntimeError("x"))
p2 = free_port()
bl = boom.line(p2)
bl.start()
c = Client(p2)
c.send(START)
time.sleep(0.2)
c.close()
c = Client(p2)
c.send(START + encode_json({"call": "end"}))
msgs, _, closed = c.drain()
check("a raising callback is logged, never fatal", closed and any("failed" in s for s in boom.logs))
c.close()

# review fixes: deep nesting, a whole-handshake deadline, close reasons, NaN
deep = b"[" * 4000
check("parse_control: a deeply nested payload is None, never raises",
      parse_control(deep) is None)
n_starts, n_closes = len(r.starts), len(r.closes)
c = Client(port)
c.send(START)
wait_for(lambda: len(r.starts) == n_starts + 1)
c.send(encode(1, deep))
time.sleep(0.3)
check("a deeply nested control after start is refused and logged, the call carries on",
      len(r.closes) == n_closes and line.send_json({"state": "idle"}) is True
      and not any("Traceback" in s for s in r.logs))
check("NaN is never put on the wire", line.send_json({"x": float("nan")}) is False)
line.close_current("bogus")
msgs, _, closed = c.drain()
check("close_current with an unknown reason falls back to shutdown",
      msgs[-1:] == [{"call": "ended", "reason": "shutdown"}] and closed
      and wait_for(lambda: r.closes[-1:] == ["shutdown"]))
c.close()

hs = Rec()
p3 = free_port()
hl = PhoneLine(p3, hs.on_start, hs.on_audio, hs.on_control, hs.on_close, hs.log,
               handshake_s=0.5)
hl.start()
c = Client(p3)
t0 = time.monotonic()
trickled_closed = False
part = START[:-1]
for i in range(len(part)):          # one byte every 0.15 s, never finishing
    try:
        c.send(part[i:i + 1])
    except OSError:
        trickled_closed = True
        break
    time.sleep(0.15)
    if time.monotonic() - t0 > 3:
        break
if not trickled_closed:
    _, _, trickled_closed = c.drain(timeout=2)
took = time.monotonic() - t0
c.close()
check("a trickling client is closed at the whole-handshake deadline",
      trickled_closed and took < 2.5 and hs.starts == [])

# signals.on_state
seen = []
signals._STATE_FILE = os.path.join(tempfile.mkdtemp(prefix="backtalk-state-"), ".voice_state")
signals._BH_STATE = ""
remove = signals.on_state(seen.append)
bad_calls = []


def bad(s):
    bad_calls.append(s)
    raise RuntimeError("listener broke")


signals.on_state(bad)
signals.set_state("thinking")
signals.set_state("speaking")
check("on_state: a listener sees every state", seen == ["thinking", "speaking"])
check("on_state: a listener that raises is dropped, never fatal", bad_calls == ["thinking"])
remove()
signals.set_state("idle")
check("on_state: the remover unhooks it", seen == ["thinking", "speaking"])
remove()   # twice is harmless

line.close_current("shutdown")
time.sleep(0.1)
new_tmp = set(os.listdir(tempfile.gettempdir())) - _tmp_before
new_cwd = set(os.listdir(os.getcwd())) - _cwd_before
check("nothing on disk but the state temp dir",
      all(n.startswith("backtalk-state-") for n in new_tmp) and not new_cwd)

if failures:
    print(f"{len(failures)} check(s) FAILED: {failures}")
    sys.exit(1)
print("all checks passed")
