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
import time

from backtalk import signals

NONE_WAITING = "no guest request is waiting"
STALE_ID = "stale or unknown request id"


class GuestRequests:
    def __init__(self, clock=time.time, ttl_s=900):
        self._clock = clock
        self._ttl = ttl_s
        self._req = None          # (id, transcript, created) or None

    def new(self, transcript):
        """Publish a request, replacing any waiting one. Returns its id."""
        req_id = "g-" + secrets.token_hex(6)
        self._req = (req_id, str(transcript), self._clock())
        signals.guest_request_waiting(req_id, str(transcript))
        return req_id

    def expire(self):
        """Drop the waiting request once it is older than ttl_s."""
        if self._req and self._clock() - self._req[2] > self._ttl:
            req_id = self._req[0]
            self._req = None
            signals.guest_request_cleared(req_id)

    def answer(self, action, req_id):
        """Apply approve_guest / reject_guest. Returns
        (applied, error, transcript_to_forward)."""
        self.expire()
        if action not in ("approve_guest", "reject_guest"):
            return False, "unknown control action", None
        if self._req is None:
            return False, NONE_WAITING, None
        if self._req[0] != req_id:
            return False, STALE_ID, None
        _, transcript, _ = self._req
        self._req = None
        signals.guest_request_cleared(req_id)
        if action == "approve_guest":
            return True, None, transcript
        return True, None, None
