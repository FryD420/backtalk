# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The one waiting guest request, and its approve/reject rules.

A guest on the phone call asked for an action; Joe taps approve or
reject on a card. Exactly one request waits at a time (a newer one
replaces the older), the first answer wins, and a request nobody
answers expires after ttl_s. The transcript an approval forwards is
the one stored here, so what Joe saw is exactly what is sent.
"""
import secrets
import threading
import time

from backtalk import signals

NONE_WAITING = "no guest request is waiting"
STALE_ID = "stale or unknown request id"


class GuestRequests:
    def __init__(self, clock=time.time, ttl_s=900):
        self._clock = clock
        self._ttl = ttl_s
        self._req = None          # (id, transcript, created) or None
        # new() (the guest brain), expire() and answer() (the event loop)
        # may run on different threads: every touch of _req holds this.
        self._lock = threading.Lock()

    def new(self, transcript):
        """Publish a request, replacing any waiting one. Returns its id."""
        req_id = "g-" + secrets.token_hex(6)
        with self._lock:
            self._req = (req_id, str(transcript), self._clock())
            signals.guest_request_waiting(req_id, str(transcript))
        return req_id

    def _expire_locked(self):
        req = self._req
        if req and self._clock() - req[2] > self._ttl:
            self._req = None
            signals.guest_request_cleared(req[0])

    def expire(self):
        """Drop the waiting request once it is older than ttl_s."""
        with self._lock:
            self._expire_locked()

    def answer(self, action, req_id):
        """Apply approve_guest / reject_guest. Returns
        (applied, error, transcript_to_forward)."""
        with self._lock:
            self._expire_locked()
            if action not in ("approve_guest", "reject_guest"):
                return False, "unknown control action", None
            req = self._req          # one snapshot; only it is used below
            if req is None:
                return False, NONE_WAITING, None
            if req[0] != req_id:
                return False, STALE_ID, None
            self._req = None
            signals.guest_request_cleared(req_id)
            if action == "approve_guest":
                return True, None, req[1]
            return True, None, None
