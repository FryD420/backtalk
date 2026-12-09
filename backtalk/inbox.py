# backtalk: talk to your Claude Code agent out loud.
# Copyright (C) 2026 Jared Rhodenizer
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The inbox — a typed message from any local program becomes a turn.

backtalk's main loop already treats a typed line as a first-class turn:
the stdin reader puts strings on typed_q and the loop hands each one to
handle(), the same path a spoken utterance takes. This module is simply
a SECOND producer for that queue, reachable over loopback, so a GUI can
type into the live voice conversation instead of starting a sibling one.

Serialization is inherited, not implemented: the loop dequeues one item
at a time and awaits handle() before taking the next. NOTHING here may
touch the brain directly — a parallel path re-triggers the off-by-one
desync documented in brain.WarmBrain._read_pipe().

Protocol: JSON Lines over TCP, one object per line, UTF-8.
  ->  {"text": "what's the status?"}
  <-  {"ok": true}                      or  {"ok": false, "error": "..."}
  ->  {"control": {"action": "allow", "prompt_id": "p-1a2b3c4d5e6f"}}
  ->  {"control": {"action": "deny",  "prompt_id": "p-1a2b3c4d5e6f"}}
  ->  {"control": {"action": "stop",  "task_id": "a7f3c2"}}
  ->  {"control": {"action": "kid_mode", "on": true}}
Multi-line text collapses into one message, so a pasted block is one turn.
A line carries text OR control, never both, and a control never touches
the chat queue: it goes to the on_control handler, which applies it.
ok on a control line means applied; ok on a text line still means queued.
Inbox text never answers a waiting permission prompt (a typed "yes" is
talking over the question); answer one with an allow/deny control line.
Kid mode on a phone call is a TAP only: the kid_mode control ("on" a
real JSON bool) is the one way to switch it. No text, typed or spoken,
ever does.

Loopback only, by construction, and off unless inbox_port is set.
"""
import os
import re
import json
import queue
import socket
import threading
from dataclasses import dataclass

from backtalk.typed import clean_typed, join_paste

MAX_LINE = 256 * 1024        # a generous paste; anything bigger is junk
MAX_CONNS = 8                # one local GUI, not a web server; 8 is plenty

_ID_RE = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
# action -> the one id field it carries
_CONTROL_FIELDS = {"allow": "prompt_id", "deny": "prompt_id", "stop": "task_id",
                   "approve_guest": "request_id", "reject_guest": "request_id",
                   "enroll_open": "window_id"}


class InboxText(str):
    """Text that came in over the inbox, not the terminal. A str, so
    every typed_q consumer works unchanged; main.py checks the type so a
    typed "yes" from a GUI can never answer a permission prompt."""
    __slots__ = ()


@dataclass(frozen=True)
class Control:
    action: str      # "allow" | "deny" | "stop" | "approve_guest" | "reject_guest" | "enroll_open" | "kid_mode"
    id: str          # prompt id (allow/deny), task id (stop), request id (*_guest), window id (enroll_open), "on"/"off" (kid_mode)


def _parse_control(ctl):
    """Validate a "control" value. Returns (Control, None) or (None, error)."""
    if not isinstance(ctl, dict):
        return None, "bad control fields"
    action = ctl.get("action")
    if not isinstance(action, str):
        return None, "bad control fields"
    if action == "kid_mode":
        # a switch, not an id: "on" must be a real JSON bool (1, "true"
        # and friends are refused, never guessed)
        if set(ctl) != {"action", "on"} or not isinstance(ctl["on"], bool):
            return None, "bad control fields"
        return Control(action, "on" if ctl["on"] else "off"), None
    field = _CONTROL_FIELDS.get(action)
    if field is None:
        return None, "unknown control action"
    if set(ctl) != {"action", field}:
        return None, "bad control fields"
    cid = ctl[field]
    # fullmatch, not $: a trailing newline must not slip through
    if not isinstance(cid, str) or not _ID_RE.fullmatch(cid):
        return None, "bad id"
    return Control(action, cid), None


def handle_payload(raw: str):
    """Parse one request line. Returns (text, None), (Control, None) or
    (None, error). Pure — no sockets, no queue — so the protocol is
    testable alone."""
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return None, "not valid JSON"
    if not isinstance(obj, dict):
        return None, "expected a JSON object"
    if "control" in obj:
        if "text" in obj:
            return None, "a line carries text or control, never both"
        return _parse_control(obj["control"])
    text = obj.get("text")
    if not isinstance(text, str):
        return None, 'missing string field "text"'
    # main.py uses NUL-prefixed words as internal permission-gate
    # sentinels; chat text must never be able to forge one.
    if "\x00" in text:
        return None, "text may not contain NUL"
    text = join_paste(text) if "\n" in text else clean_typed(text)
    if not text:
        return None, "empty message"
    return text, None


def _serve_conn(conn, q, log, sem, on_control=None):
    """One connection: read request lines until the peer goes away."""
    try:
        conn.settimeout(60)
        with conn, conn.makefile("rwb") as f:
            while True:
                line = f.readline(MAX_LINE)
                if not line:
                    return
                raw = line.decode("utf-8", "replace").strip()
                if not raw:
                    continue
                text, err = handle_payload(raw)
                if err:
                    reply = {"ok": False, "error": err}
                elif isinstance(text, Control):
                    # never onto q: a control is applied, not chatted
                    if on_control is None:
                        reply = {"ok": False, "error": "controls are not enabled"}
                    else:
                        try:
                            applied, cerr = on_control(text)
                            reply = ({"ok": True} if applied
                                     else {"ok": False, "error": cerr})
                            log(f"[inbox] control {text.action} {text.id}")
                        except Exception:
                            reply = {"ok": False, "error": "control failed"}
                            log(f"[inbox] control {text.action} {text.id} failed")
                else:
                    q.put(InboxText(text))   # already cleaned above
                    log(f"[inbox] {text[:120]}")
                    reply = {"ok": True}
                f.write((json.dumps(reply) + "\n").encode("utf-8"))
                f.flush()
    except Exception:
        return          # a broken client must never reach the voice line
    finally:
        sem.release()


def _accept_loop(srv, q, log, sem, on_control=None):
    while True:
        try:
            conn, addr = srv.accept()
        except OSError:
            return
        # Defence in depth: we bound loopback, but never read a peer
        # that somehow is not one.
        if not str(addr[0]).startswith("127."):
            try:
                conn.close()
            except OSError:
                pass
            continue
        if not sem.acquire(blocking=False):
            log("[inbox] connection limit reached, rejecting")
            try:
                reply = {"ok": False, "error": "connection limit reached"}
                conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
            continue
        try:
            threading.Thread(target=_serve_conn, args=(conn, q, log, sem, on_control),
                             daemon=True).start()
        except Exception as e:
            # The thread never got a chance to run, so nobody else will
            # release this permit or close this socket — do it here, or
            # both leak and the accept loop dies silently besides.
            sem.release()
            try:
                conn.close()
            except OSError:
                pass
            log(f"[inbox] failed to start connection thread ({e})")


def start(q: "queue.Queue[str]", port: int, log=print, max_conns=MAX_CONNS,
          on_control=None):
    """Bind 127.0.0.1:port and serve on a daemon thread. Returns the
    bound port, or None when disabled or unavailable. Never raises.
    on_control(Control) -> (applied: bool, error: str | None) handles
    control lines; without it they are refused."""
    try:
        port = int(port)
    except (TypeError, ValueError):
        return None
    if port <= 0:
        return None
    sem = threading.Semaphore(max_conns)
    try:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # SO_REUSEADDR and Windows do not mix: on Windows it lets an
        # unrelated process bind a port we are already listening on and
        # steal every connection meant for us, instead of merely easing
        # TIME_WAIT reuse like it does on POSIX. SO_EXCLUSIVEADDRUSE is
        # the Windows opposite number — it makes a bind-to-our-port
        # attempt from another process fail, which is what we want here.
        if os.name == "nt":
            excl = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
            if excl is not None:
                srv.setsockopt(socket.SOL_SOCKET, excl, 1)
        else:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(max_conns)
    except OSError as e:
        log(f"[inbox] could not listen on 127.0.0.1:{port} ({e}) — "
            f"typed input from other programs is off this session")
        return None
    try:
        threading.Thread(target=_accept_loop, args=(srv, q, log, sem, on_control),
                         daemon=True).start()
        log(f"[inbox] listening on 127.0.0.1:{port}")
    except Exception as e:
        try:
            srv.close()
        except OSError:
            pass
        log(f"[inbox] failed to start listener thread ({e}) — "
            f"typed input from other programs is off this session")
        return None
    return port
