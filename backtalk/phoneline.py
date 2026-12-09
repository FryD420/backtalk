# backtalk: talk to your Claude Code agent out loud.
# Copyright (C) 2026 Jared Rhodenizer
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The phone line: a loopback socket that carries one phone call.

jarvis-gui authenticates the phone on its /voice socket and relays the
bytes here without decoding them. backtalk listens on 127.0.0.1 only
(config phone_line_port, 0 = off), closes any non-127 peer unread (the
inbox rule) and holds SO_EXCLUSIVEADDRUSE on Windows.

Wire format (fixed by the plan; jarvis-gui implements it from text):
every message is  type (1 byte) | length (uint32 big-endian) | payload,
length 1 to 65536; anything else closes the connection.
  0x01  UTF-8 JSON object, at most 4096 bytes
  0x02  seq (uint32 big-endian) then mono int16 little-endian PCM,
        an even number of bytes, 2 to 19200
16000 Hz both ways. Uplink arrives in any size; PhoneSource re-chunks it
into the ears' 480-sample frames. Downlink goes out in 20 ms frames (320
samples), paced in real time. seq counts from 0 per direction per call
and wraps at 2^32; an uplink gap is logged as a count, never fatal. A
frame that breaks the format (type, length, odd or out-of-range PCM,
JSON over 4096 bytes) ends the call "refused" and closes the socket.

JSON control messages, every one; exact keys, nothing extra (README.md,
"The phone line", carries this same list).

relay -> backtalk:
  {"call": "start", "device": "<name>"}
        the first message, within HANDSHAKE_S (10 s) of connecting.
        device: a printable string, 1 to 128 chars. Anything else first,
        or nothing in time: {"call": "ended", "reason": "refused"}, the
        socket closes. A valid start ends a live call on another
        connection with "replaced" (the newer call wins). At most
        MAX_PENDING (4) connections wait to start at once.
  {"call": "end"}
        hang-up: {"call": "ended", "reason": "hangup"}, closed.
  {"enroll": "car"}
        open the car enrollment stage on the live call (goes to
        on_control). Refused with a log line, nothing on the wire, when
        voice ID is off, there is no desk voiceprint yet or a window is
        already open; the window shows in .voice_voiceprint and what it
        says goes down the call as speech.
  anything else after the start (a second start, an unknown key)
        refused and logged; the call carries on.

backtalk -> relay:
  {"call": "started"}
        once, right after a valid start.
  {"call": "ended", "reason": R}
        the call is over; the socket closes after it. R is one of
        END_REASONS: "hangup" (the relay's {"call": "end"}), "quit" (the
        owner, verified, said the quit phrase), "replaced" (a newer
        connection started a call), "shutdown" (the voice line is
        closing), "refused" (bad first message, no start in time, a bad
        frame). Nothing is sent when the socket itself is lost.
  {"state": S}
        S in "idle", "listening", "thinking", "speaking": the voice
        line's state, only while the speaker is on the call (the call's
        own turns). A desk turn is not forwarded; when one takes the
        speaker back to the PC the phone gets {"state": "idle"}.
  {"flush": true}
        drop every queued downlink frame now: playback on the call
        stopped mid-reply (barge-in, a mute, a cut reply, the speaker
        moving off the phone, a playback error).
  {"guest_request": true}
        a guest request card waits for the owner's tap; content-free.

Kid mode, guest card answers and the desk enrollment window are inbox
controls, never on this socket.

Callbacks (all from the line's threads, or from close_current's caller;
one that raises is logged and never takes the line down). `token` is
the connection's own call token (an int, new for every started call):
it is how the receiver tells an old connection's late close or control
from the newer call's, whatever order the threads deliver them in.
  on_start(device, token)   a call is now current; send_json reaches it
  on_audio(seq, pcm)        uplink PCM (int16, 16 kHz) of the current call
  on_control(msg, token)    a parsed control other than start/end
  on_close(reason, token)   that call is over, exactly once per started
                            call: "hangup", "replaced", "refused",
                            "dropped" (socket lost) or close_current's
                            reason

send_json / send_audio never block: they queue onto the call's writer
thread. A peer that stops reading until the queue fills is dropped.

No audio is ever written anywhere: PCM lives in memory and is dropped.
"""
import json
import os
import queue
import socket
import struct
import threading
import time

import numpy as np

TYPE_JSON = 0x01
TYPE_AUDIO = 0x02
MAX_LEN = 65536
MAX_JSON = 4096
MAX_PCM = 19200
FRAME_LEN = 480              # the ears' 30 ms at 16 kHz
SEQ_MOD = 1 << 32
END_REASONS = ("hangup", "quit", "replaced", "shutdown", "refused")
HANDSHAKE_S = 10             # a connection has this long to say call/start
MAX_PENDING = 4              # connections not yet started, at once
OUT_QUEUE = 1024             # ~20 s of 20 ms downlink frames
SOURCE_MAX = 16000 * 10      # uplink backlog cap: 10 s, oldest dropped
_HDR = struct.Struct(">BI")
_SEQ = struct.Struct(">I")


class WireError(ValueError):
    """A frame that breaks the wire format; the connection closes.
    .frames holds the whole frames decoded before the bad one in the
    same feed(), so a good start followed by junk still counts."""
    frames = ()


def encode(kind: int, payload: bytes) -> bytes:
    if kind not in (TYPE_JSON, TYPE_AUDIO):
        raise WireError(f"unknown type {kind}")
    if not 1 <= len(payload) <= MAX_LEN:
        raise WireError(f"bad length {len(payload)}")
    return _HDR.pack(kind, len(payload)) + payload


def encode_json(obj: dict) -> bytes:
    payload = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(payload) > MAX_JSON:
        raise WireError("JSON over 4096 bytes")
    return encode(TYPE_JSON, payload)


def encode_audio(seq: int, pcm: np.ndarray) -> bytes:
    data = np.asarray(pcm).astype("<i2", copy=False).tobytes()
    if not 2 <= len(data) <= MAX_PCM:
        raise WireError(f"bad PCM length {len(data)}")
    return encode(TYPE_AUDIO, _SEQ.pack(int(seq) % SEQ_MOD) + data)


class Decoder:
    """Bytes in, whole frames out. A bad header raises WireError as soon
    as it is seen, before any payload is waited for."""

    def __init__(self):
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[tuple[int, bytes]]:
        self._buf += data
        out = []
        try:
            self._parse(out)
        except WireError as e:
            e.frames = out
            raise
        return out

    def _parse(self, out):
        while len(self._buf) >= _HDR.size:
            kind, n = _HDR.unpack_from(self._buf)
            if kind not in (TYPE_JSON, TYPE_AUDIO):
                raise WireError(f"unknown type {kind}")
            if not 1 <= n <= MAX_LEN:
                raise WireError(f"bad length {n}")
            if kind == TYPE_JSON and n > MAX_JSON:
                raise WireError("JSON over 4096 bytes")
            if kind == TYPE_AUDIO:
                pcm = n - _SEQ.size
                if pcm < 2 or pcm > MAX_PCM or pcm % 2:
                    raise WireError(f"bad PCM length {pcm}")
            if len(self._buf) < _HDR.size + n:
                break
            out.append((kind, bytes(self._buf[_HDR.size:_HDR.size + n])))
            del self._buf[:_HDR.size + n]


def decode_audio(payload: bytes) -> tuple[int, np.ndarray]:
    seq = _SEQ.unpack_from(payload)[0]
    return seq, np.frombuffer(payload[_SEQ.size:], dtype="<i2").astype(np.int16)


def parse_control(payload: bytes) -> dict | None:
    """Only the gui-to-backtalk messages, exact keys: call/start with a
    non-empty string device, call/end, enroll/car. None otherwise."""
    try:
        obj = json.loads(payload.decode("utf-8"))
    except Exception:       # bad UTF-8/JSON, and RecursionError on deep nesting
        return None
    if not isinstance(obj, dict):
        return None
    if obj == {"call": "end"} or obj == {"enroll": "car"}:
        return dict(obj)
    if set(obj) == {"call", "device"} and obj["call"] == "start":
        dev = obj["device"]
        if isinstance(dev, str) and 1 <= len(dev) <= 128 and dev.isprintable():
            return {"call": "start", "device": dev}
    return None


class PhoneSource:
    """The call's uplink as a FrameSource. push() takes PCM of any size
    from the line's thread; read() hands the ears one 480-sample frame,
    waiting up to 30 ms, else a silence frame so endpointing keeps time
    on a quiet line (a partial frame waits for the rest). close() drops
    everything buffered and every later push. Memory only."""

    def __init__(self, wait_s: float = FRAME_LEN / 16000):
        self._cv = threading.Condition()
        self._buf = np.zeros(0, np.int16)
        self._wait = wait_s
        self._closed = False

    def __enter__(self) -> "PhoneSource":
        return self

    def __exit__(self, *exc):
        return None

    def push(self, pcm: np.ndarray):
        pcm = np.asarray(pcm, dtype=np.int16).reshape(-1)
        with self._cv:
            if self._closed or not pcm.size:
                return
            buf = np.concatenate((self._buf, pcm))
            if buf.size > SOURCE_MAX:
                buf = buf[-SOURCE_MAX:]
            self._buf = buf
            if buf.size >= FRAME_LEN:
                self._cv.notify_all()

    def read(self) -> np.ndarray:
        with self._cv:
            self._cv.wait_for(lambda: self._buf.size >= FRAME_LEN, self._wait)
            if self._buf.size < FRAME_LEN:
                return np.zeros(FRAME_LEN, np.int16)
            frame, self._buf = self._buf[:FRAME_LEN].copy(), self._buf[FRAME_LEN:]
            return frame

    def close(self):
        with self._cv:
            self._closed = True
            self._buf = np.zeros(0, np.int16)
            self._cv.notify_all()


_CLOSE = object()     # writer sentinel: shut the socket after the queue


class _Conn:
    def __init__(self, sock):
        self.sock = sock
        self.out = queue.Queue(OUT_QUEUE)
        self.started = False
        self.ended = False
        self.device = None
        self.token = None            # set when the call starts
        self.next_seq = None
        self.gaps = 0

    def put(self, item) -> bool:
        try:
            self.out.put_nowait(item)
            return True
        except queue.Full:
            self.kill()
            return False

    def finish(self, msg=None):
        """Queue a last message then the close; a full queue just closes."""
        if msg is not None:
            self.put(msg)
        try:
            self.out.put_nowait(_CLOSE)
        except queue.Full:
            self.kill()

    def kill(self):
        for fn in (lambda: self.sock.shutdown(socket.SHUT_RDWR), self.sock.close):
            try:
                fn()
            except OSError:
                pass

    def write_loop(self):
        try:
            while True:
                item = self.out.get()
                if item is _CLOSE:
                    break
                self.sock.sendall(item)
        except OSError:
            pass
        finally:
            self.kill()


class PhoneLine:
    def __init__(self, port, on_start, on_audio, on_control, on_close, log=print,
                 handshake_s=HANDSHAKE_S):
        self.port = port
        self._handshake_s = handshake_s
        self._on_start = on_start
        self._on_audio = on_audio
        self._on_control = on_control
        self._on_close = on_close
        self._log = log
        self._lock = threading.Lock()        # _current and every conn's ended flag
        self._deliver = threading.Lock()     # held while handing over the current call
        self._current = None
        self._pending = threading.Semaphore(MAX_PENDING)
        self._srv = None
        self.address = None
        self._starting = threading.local()   # the conn on_start is for
        self._tokens = 0                     # the last call token given

    # ---- listening ---------------------------------------------------

    def start(self) -> int | None:
        """Bind 127.0.0.1:port and accept on a daemon thread. Returns the
        bound port, or None when off (port 0) or unavailable. Never raises."""
        try:
            port = int(self.port)
        except (TypeError, ValueError):
            return None
        if port <= 0:
            return None
        try:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            # see inbox.start: SO_REUSEADDR on Windows lets another
            # process steal the port; SO_EXCLUSIVEADDRUSE forbids it
            if os.name == "nt":
                excl = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
                if excl is not None:
                    srv.setsockopt(socket.SOL_SOCKET, excl, 1)
            else:
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", port))
            srv.listen(MAX_PENDING)
        except OSError as e:
            try:
                srv.close()
            except Exception:
                pass
            self._log(f"[phoneline] could not listen on 127.0.0.1:{port} ({e}) — "
                      f"phone calls are off this session")
            return None
        try:
            threading.Thread(target=self._accept_loop, args=(srv,), daemon=True,
                             name="phoneline-accept").start()
        except Exception as e:
            try:
                srv.close()
            except OSError:
                pass
            self._log(f"[phoneline] failed to start listener thread ({e}) — "
                      f"phone calls are off this session")
            return None
        self._srv = srv
        self.address = srv.getsockname()
        self._log(f"[phoneline] listening on 127.0.0.1:{port}")
        return port

    def _accept_loop(self, srv):
        while True:
            try:
                sock, addr = srv.accept()
            except OSError:
                return
            if not str(addr[0]).startswith("127."):
                try:
                    sock.close()
                except OSError:
                    pass
                continue
            if not self._pending.acquire(blocking=False):
                self._log("[phoneline] too many unstarted connections, rejecting")
                try:
                    sock.close()
                except OSError:
                    pass
                continue
            conn = _Conn(sock)
            try:
                threading.Thread(target=conn.write_loop, daemon=True,
                                 name="phoneline-write").start()
                threading.Thread(target=self._serve, args=(conn,), daemon=True,
                                 name="phoneline-read").start()
            except Exception as e:
                self._pending.release()
                conn.kill()
                self._log(f"[phoneline] failed to start connection threads ({e})")

    # ---- one connection ----------------------------------------------

    def _call(self, name, fn, *args):
        try:
            fn(*args)
        except Exception as e:
            self._log(f"[phoneline] {name} failed ({type(e).__name__})")

    def _serve(self, conn):
        released = False
        reason = "dropped"
        try:
            # one deadline for the whole handshake, not per recv: a peer
            # trickling a byte at a time must not hold a pending slot
            deadline = time.monotonic() + self._handshake_s
            dec = Decoder()
            while True:
                if not conn.started:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        self._log("[phoneline] no call/start before the deadline, refused")
                        reason = "refused"
                        break
                    conn.sock.settimeout(left)
                try:
                    data = conn.sock.recv(65536)
                except OSError:
                    break
                if not data:
                    break
                bad = None
                try:
                    frames = dec.feed(data)
                except WireError as e:
                    frames, bad = e.frames, e
                stop = False
                for kind, payload in frames:
                    if not conn.started:
                        msg = parse_control(payload) if kind == TYPE_JSON else None
                        if msg is None or msg.get("call") != "start":
                            self._log("[phoneline] first message was not call/start, refused")
                            reason = "refused"
                            stop = True
                            break
                        conn.sock.settimeout(None)
                        self._pending.release()
                        released = True
                        self._begin(conn, msg["device"])
                        continue
                    if conn.ended:
                        stop = True
                        break
                    if kind == TYPE_AUDIO:
                        self._audio(conn, payload)
                        continue
                    msg = parse_control(payload)
                    if msg == {"call": "end"}:
                        reason = "hangup"
                        stop = True
                        break
                    if msg is None or "call" in msg:
                        self._log("[phoneline] refused control (not in the table)")
                        continue
                    self._call("on_control", self._on_control, msg,
                               conn.token)
                if stop:
                    break
                if bad is not None:
                    self._log(f"[phoneline] bad frame ({bad}), closing")
                    reason = "refused"
                    break
        finally:
            if not released:
                self._pending.release()
            if conn.started:
                self._end(conn, reason)
            else:
                conn.finish(encode_json({"call": "ended", "reason": "refused"}))

    def _begin(self, conn, device):
        with self._deliver:
            with self._lock:
                old, self._current = self._current, conn
                conn.started = True
                conn.device = device
                self._tokens += 1
                conn.token = self._tokens
        if old is not None:
            self._end(old, "replaced")
        self._log(f"[phoneline] call started ({device})")
        self._starting.conn = conn
        try:
            self._call("on_start", self._on_start, device, conn.token)
        finally:
            self._starting.conn = None

    def _audio(self, conn, payload):
        seq, pcm = decode_audio(payload)
        if conn.next_seq is not None and seq != conn.next_seq:
            conn.gaps += 1
        conn.next_seq = (seq + 1) % SEQ_MOD
        with self._deliver:
            if self._current is not conn:
                return
            self._call("on_audio", self._on_audio, seq, pcm)

    def _end(self, conn, reason):
        """End a started call exactly once: tell the peer (unless the
        socket is gone), close, fire on_close."""
        with self._lock:
            if conn.ended:
                return
            conn.ended = True
            if self._current is conn:
                self._current = None
        if reason == "dropped":
            conn.finish()
        else:
            try:
                conn.finish(encode_json({"call": "ended", "reason": reason}))
            except WireError:
                conn.finish()
        if conn.gaps:
            self._log(f"[phoneline] uplink seq gap count {conn.gaps}")
        self._log(f"[phoneline] call ended ({reason})")
        self._call("on_close", self._on_close, reason, conn.token)

    # ---- the live call -----------------------------------------------

    def _send(self, data) -> bool:
        with self._lock:
            conn = self._current
        if conn is None or conn.ended:
            return False
        return conn.put(data)

    def send_json(self, obj) -> bool:
        """Queue a JSON frame to the current call. Never blocks or raises;
        False when no call is live or the frame could not be queued."""
        try:
            return self._send(encode_json(obj))
        except (WireError, TypeError, ValueError) as e:
            self._log(f"[phoneline] send_json refused ({e})")
            return False

    def send_audio(self, seq, pcm) -> bool:
        """Queue one downlink audio frame. Never blocks or raises."""
        try:
            return self._send(encode_audio(seq, pcm))
        except (WireError, TypeError, ValueError) as e:
            self._log(f"[phoneline] send_audio refused ({e})")
            return False

    def bind_current(self):
        """(send_json, send_audio) bound to ONE call: called inside
        on_start they reach exactly the connection that started, and
        after that call has ended (replaced, hung up) they return False
        and send nothing, so an old call's frames never reach a newer
        connection. Outside on_start they bind the current call (None
        bound: always False). Never block or raise."""
        conn = getattr(self._starting, "conn", None)
        if conn is None:
            with self._lock:
                conn = self._current

        def send(data):
            if conn is None or conn.ended:
                return False
            return conn.put(data)

        def send_json(obj):
            try:
                return send(encode_json(obj))
            except (WireError, TypeError, ValueError) as e:
                self._log(f"[phoneline] send_json refused ({e})")
                return False

        def send_audio(seq, pcm):
            try:
                return send(encode_audio(seq, pcm))
            except (WireError, TypeError, ValueError) as e:
                self._log(f"[phoneline] send_audio refused ({e})")
                return False
        return send_json, send_audio

    def stop(self, reason="shutdown"):
        """Stop listening (the accept thread ends) and end the live call,
        whichever it is. Never raises; calling it twice is harmless."""
        srv, self._srv = self._srv, None
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass
        self.close_current(reason)

    def close_current(self, reason, token=None):
        """End the live call: {"call": "ended", "reason": reason}, then
        close. A reason outside END_REASONS goes out as "shutdown".
        With a token, only the call that token names is closed: a newer
        call that replaced it in the meantime is left alone. No call
        live (or a different one): nothing happens."""
        if reason not in END_REASONS:
            self._log(f"[phoneline] unknown end reason {reason!r}, sending shutdown")
            reason = "shutdown"
        with self._lock:
            conn = self._current
            if conn is not None and token is not None and conn.token != token:
                conn = None
        if conn is not None:
            self._end(conn, reason)
