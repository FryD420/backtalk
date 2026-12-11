# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where one phone-call utterance goes, decided by its voice-ID verdict.

Verified Joe ("match") is routed exactly like a PTT utterance, in
either kid mode, except that a quit phrase on a call ends the CALL,
never the voice line. Anything else (no match, unsure, or a verdict
this module does not know) is NOT verified, and what happens to it
depends on kid mode, a switch set only by a tap (never by voice):

  kid mode OFF (the default at every call start): "ignore", for every
      text, stop phrases included. No reply, no mute: a stranger's
      "stop" can never cut Joe off.
  kid mode ON: it may mute playback with a lone stop phrase (any voice
      may mute; only Joe may interrupt a turn), it is dropped if it is
      anything the console, a prompt or a quit would act on, and
      otherwise it goes to the guest brain.

Unverified words never reach the live session.
"""
from typing import Literal

from backtalk import main

Verdict = Literal["match", "no_match", "unsure"]
Route = Literal["joe", "end_call", "ignore", "mute", "drop", "guest"]

# The pending auto-approve confirm's words (handle()'s confirm branch).
_CONFIRM_WORDS = frozenset({"confirm", "confirmed", "yes confirm",
                            "yes confirmed"})


def _has_quit(text, quit_phrases):
    """Same whole-utterance rule as handle()'s quit check."""
    norm = main._norm_speech(text or "")
    return norm in {main._norm_speech(q) for q in quit_phrases}


def _mentions_quit(text, quit_phrases):
    """Stricter, for unverified voices: a quit phrase ANYWHERE drops it."""
    low = (text or "").lower()
    return any(q in low for q in quit_phrases)


def route(text: str, verdict: Verdict, kid_mode: bool,
          quit_phrases) -> Route:
    text = text or ""            # no transcript is empty text, never a crash
    if verdict == "match":
        return "end_call" if _has_quit(text, quit_phrases) else "joe"
    # Unsure counts as NOT verified, and so does any verdict we do not
    # recognise: fail closed, never onto Joe's path.
    if kid_mode is not True:     # off, or anything but a real True
        return "ignore"
    if main.is_stop_phrase(text):
        return "mute"
    norm = main._norm_speech(text)
    if (_mentions_quit(text, quit_phrases)
            or main.console_match(text)
            or norm in main._YES
            or norm in _CONFIRM_WORDS
            or norm in main._DETAILS):
        return "drop"
    return "guest"
