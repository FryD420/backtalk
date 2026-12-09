# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where one phone-call utterance goes, decided by its voice-ID verdict.

Verified Joe ("match") is routed exactly like a PTT utterance, except
that a quit phrase on a call ends the CALL, never the voice line.
Anything else (no match, unsure, or a verdict this module does not
know) is NOT verified: it may mute playback with a lone stop phrase
(any voice may mute; only Joe may interrupt a turn), it is dropped if
it is anything the console, a prompt or a quit would act on, and
otherwise it goes to the guest brain. Unverified words never reach
the live session.
"""
from typing import Literal

from backtalk import main

Verdict = Literal["match", "no_match", "unsure"]
Route = Literal["joe", "end_call", "mute", "drop", "guest"]

# The pending auto-approve confirm's words (handle()'s confirm branch).
_CONFIRM_WORDS = frozenset({"confirm", "confirmed", "yes confirm",
                            "yes confirmed"})


def _has_quit(text, quit_phrases):
    """Same substring rule as handle()'s quit check."""
    low = (text or "").lower()
    return any(q in low for q in quit_phrases)


def route(text: str, verdict: Verdict, quit_phrases) -> Route:
    text = text or ""            # no transcript is empty text, never a crash
    if verdict == "match":
        return "end_call" if _has_quit(text, quit_phrases) else "joe"
    # Unsure counts as NOT verified, and so does any verdict we do not
    # recognise: fail closed, never onto Joe's path.
    if main.is_stop_phrase(text):
        return "mute"
    norm = main._norm_speech(text)
    if (_has_quit(text, quit_phrases)
            or main.console_match(text)
            or norm in main._YES
            or norm in _CONFIRM_WORDS
            or norm in main._DETAILS):
        return "drop"
    return "guest"
