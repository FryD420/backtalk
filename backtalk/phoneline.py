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
into the ears' 480-sample frames. seq counts from 0 per direction per
call and wraps at 2^32; an uplink gap is logged as a count, never fatal.

One call at a time. A connection's first message must be
{"call": "start", "device": "<name>"}; anything else gets
{"call": "ended", "reason": "refused"} and the socket closes. A valid
start on a second connection ends the live one with reason "replaced"
(the newer call wins). After the start:
  {"call": "end"}   hang-up: ended/hangup, closed
  {"enroll": "car"} goes to on_control
  anything else     refused and logged, the call carries on
  a bad frame       ended/refused, closed

Callbacks (all from the line's threads, or from close_current's caller;
one that raises is logged and never takes the line down):
  on_start(device)      a call is now current; send_json reaches it
  on_audio(seq, pcm)    uplink PCM (int16, 16 kHz) of the current call
  on_control(msg)       a parsed control other than start/end
  on_close(reason)      the current call is over, exactly once per
                        started call: "hangup", "replaced", "refused",
                        "dropped" (socket lost) or close_current's reason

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
                    self._call("on_control", self._on_control, msg)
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
        if old is not None:
            self._end(old, "replaced")
        self._log(f"[phoneline] call started ({device})")
        self._starting.conn = conn
        try:
            self._call("on_start", self._on_start, device)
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
        self._call("on_close", self._on_close, reason)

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
        """Stop listening (the accept thread ends) and end the live call.
        Never raises; calling it twice is harmless."""
        srv, self._srv = self._srv, None
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass
        self.close_current(reason)

    def close_current(self, reason):
        """End the live call: {"call": "ended", "reason": reason}, then
        close. A reason outside END_REASONS goes out as "shutdown".
        No call live: nothing happens."""
        if reason not in END_REASONS:
            self._log(f"[phoneline] unknown end reason {reason!r}, sending shutdown")
            reason = "shutdown"
        with self._lock:
            conn = self._current
        if conn is not None:
            self._end(conn, reason)
