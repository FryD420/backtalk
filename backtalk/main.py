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
"""backtalk — talk to your Claude Code agent out loud.

Flow: hold the key and speak -> local transcription -> your agent's warm
Claude session streams the reply -> sentences go to the mouth the moment
they complete (~1-2s to first audio on warm turns). The greeting plays
over a hidden warmup query so the first real turn is already hot.

Typing in this terminal is a first-class turn too: same conversation,
spoken reply, and typing while it talks cuts the speech off and folds
your words into the turn it is working on.

TALKING OVER IT NEVER KILLS BACKGROUND WORK: the key, a typed or inbox
line, or a barge-in mutes the speaker and sends your words into the
open turn. The one real interrupt is "stop" (or "stop that", "cancel
that", "never mind") said alone, and with background agents running it
asks you to say stop again first (see Turns).

THE VOICE CONSOLE: exact phrases, spoken (or typed) alone, control the
session itself so you never go back to the keyboard: "clear the
session" / "compact the session" / "switch to the deep model" / "back
to the fast model" / "set effort to low" (or medium, high, max) /
"usage report" / "go hands free" and "push to talk mode" (the MIC) /
"stop asking for permission" and "start asking again" (permissions,
called auto-approve, a different axis than the microphone on purpose).
And with permission_mode "ask" (the default), gated tool calls ASK OUT
LOUD and your spoken yes or no decides them; any other answer is
passed back to the agent as the reason.

Flags:
  --open-mic   start in hands-free listening for this session (the
               config key mic_mode makes it the standing default, and
               the voice can switch live either way: "go hands free" /
               "push to talk mode"). Know the tradeoff: room audio (a
               video, music, another voice assistant) can trigger
               replies to speech never meant for the agent. The talk
               key keeps working: it cuts the speech off, and holding
               it always gets you heard.
  --barge-in   with --open-mic: keep listening WHILE speaking.
               HEADPHONES REQUIRED — with open speakers the mic hears
               the reply and the agent talks over itself.
  --model X    override the model for this session (full id).

Say "goodbye <name>" / "end voice mode" to hang up. Ctrl-C works.
"""
import asyncio
import json
import os
import queue
import secrets
import socket
import sys
import threading
import time

from backtalk import inbox
from backtalk import signals
from backtalk.brain import (WarmBrain, clear_declined, load_declined,
                            park_declined, resume_decision, warmup_or_fresh)
from backtalk.config import CFG
from backtalk.ears import (Ears, explain_audio_failure, record_held,
                           warm as warm_ears)
# The chunking helpers moved to floor.py (one shared chunker for answers
# and background news); imported back so existing references keep working.
from backtalk.floor import _DIRECTION_TAG, Chunker, Floor, _defence  # noqa: F401
from backtalk.guestreq import GuestRequests
from backtalk import mouth as mouth_mod
from backtalk.mouth import Mouth
from backtalk.ptt import PTTListener
from backtalk.typed import clean_typed as _clean_typed
from backtalk.typed import join_paste as _join_paste
from backtalk.vlog import log

NAME = CFG["name"]
QUIT_PHRASES = CFG["quit_phrases"]

# ---- THE SPOKEN PERMISSION GATE (permission_mode "ask", the default).
# When the agent wants a gated tool, the SDK routes the decision here:
# the ask is spoken, the turn pauses (the SDK waits indefinitely; the
# timeout below is ours), and the NEXT utterance or terminal line is the
# answer. "yes" approves; anything else denies, with the user's own
# words passed back as the reason. Silence means no.
PERM_TIMEOUT_S = 75
_PERM = {"fut": None, "asked_at": 0.0,   # pending ask + when it was posed
         "hinted": False,                # escape-hatch hint said yet?
         "id": None}                     # the waiting prompt's id
_CONFIRM = {"verb": None, "at": 0.0}     # pending "say confirm" + when
_INTERRUPT_ANSWER = "\x00interrupt"      # sentinel: spoken over, or stopped
_CONTROL_ALLOW = "\x00allow"             # sentinel: the Allow button
_CONTROL_DENY = "\x00deny"               # sentinel: the Deny button
# Live AUTO-APPROVE is OUR flag, not an SDK mode flip: the CLI refuses
# a live switch INTO bypassPermissions unless it was launched with the
# danger flag, so instead the gate below auto-approves silently while
# this is on. Same behavior, no reconnect, conversation intact. A
# session that BOOTS in bypassPermissions never consults the gate at
# all; saying "start asking again" flips the SDK side live (that
# direction is allowed) and turns this off. ONLY the explicit
# bypassPermissions value arms this: any other mode (acceptEdits, plan)
# passes through to the SDK and keeps the spoken gate for whatever the
# SDK routes here. (Auto-approve is about PERMISSIONS; hands-free
# LISTENING is about the microphone: see _MIC below. Two different
# axes, deliberately never sharing a name.)
_AUTOAPPROVE = {"on": False}
# The microphone mode, switchable live by voice. "ptt" = mic closed
# except while the key is held. "open" = hands-free listening (VAD).
# The key keeps working in open mode: it cuts the speech off, and
# holding it always gets you heard. gen bumps on every switch so an in-flight
# open-mic capture from before the switch gets discarded, never
# processed.
_MIC = {"mode": "ptt", "gen": 0, "btn": False}

# Approvals are EXACT matches after normalization, never prefixes:
# "yesterday", "yes or no", and "yes, but do not overwrite" must all
# fail. Anything that is not an exact yes DENIES, with the words passed
# back to the agent as the reason. Deny is always the default.
# Exact matches only, and the reason is in the comment on _norm_speech:
# prefix matching turns "yesterday" and "yes or no" into consent. So the
# set has to actually CONTAIN what people say -- and the phrase somebody
# reaches for is the one the prompt just put in their head. Asking for
# PERMISSION and then denying "permission granted" is the system tripping
# a user with its own vocabulary, and it quotes their words back as the
# reason for the refusal.
_YES = {"yes", "yeah", "yep", "yup", "sure", "approve", "approved",
        "go ahead", "do it", "yes please", "yes sir", "yes boss",
        "yes go ahead", "go for it", "green light", "okay", "ok", "y",
        "permission granted", "granted", "you have permission",
        "you may", "allowed", "allow it", "confirmed", "affirmative"}
_CHAIN_MARKS = ("&&", "||", ";", "|", "$(", "`", "\n")


def _norm_speech(text):
    """Lowercase, every non-letter to space, collapse. Whisper loves
    interior commas ("yes, confirm"); end-stripping alone misses them."""
    out = []
    for ch in text.lower():
        out.append(ch if "a" <= ch <= "z" else " ")
    return " ".join("".join(out).split())


def _is_quit(text):
    """A quit phrase counts only as the WHOLE utterance. A substring test
    hung up the line on "I'll hang up the call and we'll do it later"."""
    return _norm_speech(text) in {_norm_speech(q) for q in QUIT_PHRASES}


def _deny_pending(reason=_INTERRUPT_ANSWER):
    """Resolve a pending spoken ask as a deny. Called whenever the
    person talks over the reply that posed it (or stops it), so the ask
    can never outlive its reply and hijack a later utterance (or stall
    reset_turn waiting on its turn)."""
    f = _PERM["fut"]
    if f is not None and not f.done():
        f.set_result(reason)


def _route_pending_answer(text, spoke_from=None):
    """Offer one utterance or typed line to a pending spoken ask.
    Returns True when it was consumed as the answer; False means it
    goes on down the normal path (a turn, or quit).

    A pending ask owns the next utterance IF that utterance started
    after the ask was posed. Speech that began earlier is the user
    interrupting the turn, not answering a question they never heard:
    the ask resolves as a silent deny and the utterance falls through
    as a normal interrupt. Inbox text (a GUI's chat box) is never an
    answer either: it is treated exactly like talking over the
    question, and only a control line (the Allow/Deny buttons) or the
    voice/terminal answers. Quit wins either way, but only as an EXACT
    phrase here ("No! Don't hang up, skip it" must stay a deny reason,
    not kill the session)."""
    f = _PERM["fut"]
    if f is None or f.done():
        return False
    started_after = (spoke_from is None
                     or spoke_from >= _PERM["asked_at"])
    if _is_quit(text):
        f.set_result("no")
        return False                 # falls through to the quit body
    if started_after and not isinstance(text, inbox.InboxText):
        f.set_result(text)
        return True
    _deny_pending()
    return False


def new_prompt_id():
    """A fresh id for one permission prompt. It is published with the
    prompt, and a control answer has to quote it back, so a button
    pressed for an old prompt can never answer a newer one."""
    return "p-" + secrets.token_hex(6)


def apply_permission_control(action, prompt_id):
    """Answer the waiting prompt with a button ("allow" or "deny"), by
    its id. Runs on the event-loop thread. Returns (applied, error)."""
    f = _PERM["fut"]
    if f is None or f.done():
        return False, "no permission prompt is waiting"
    if prompt_id != _PERM["id"]:
        return False, "stale or unknown prompt id"
    f.set_result(_CONTROL_ALLOW if action == "allow" else _CONTROL_DENY)
    return True, None


def _human_what(tool, tool_input, ctx):
    """The SHORT spoken form, built for a person who has never seen a
    terminal: plain words, no paths, no syntax. Built by code, never by
    the model, so it cannot understate; and every ask offers "details",
    which reads the full literal form below. (Field case: the gate read
    whole file paths and command syntax at a brand-new user.)"""
    d = tool_input or {}
    if tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        path = str(d.get("file_path") or d.get("notebook_path")
                   or "a file").replace("\\", "/")
        name = path.rsplit("/", 1)[-1]
        import os as _os
        homes = [CFG.get("agent_dir", "")] + list(CFG.get("extra_dirs")
                                                  or [])
        in_vault = any(h and path.startswith(str(h).rstrip("/") + "/")
                       for h in (CFG.get("extra_dirs") or []))
        verb = "edit" if "Edit" in tool else "create or change"
        if in_vault and name.endswith(".md"):
            return f"{verb} a note in your vault called {name[:-3]}"
        return f"{verb} a file called {name}"
    if tool == "Bash":
        cmd = " ".join(str(d.get("command", "")).split())
        first = (cmd.split() or ["a"])[0].rsplit("/", 1)[-1]
        chained = any(m in cmd for m in _CHAIN_MARKS)
        return (f"run a {first} command in the terminal"
                + (", with several chained parts" if chained else ""))
    if tool == "WebFetch":
        url = str(d.get("url", ""))
        host = url.split("//", 1)[-1].split("/", 1)[0] or "a site"
        return f"read a web page at {host}"
    name = getattr(ctx, "display_name", None) or tool
    return f"use the {name} tool"


_DETAILS = {"details", "the details", "give me details",
            "give me the details", "what command", "what is it",
            "say more", "more", "what exactly", "the exact command"}


def _full_detail(tool, tool_input, ctx):
    """The full literal form, spoken only when the person asks for
    "details". Never lets a long command hide its tail: truncation is
    DISCLOSED and shell chaining is called out (the agent composes
    tool_input itself, so this line must not be steerable into
    understatement)."""
    d = tool_input or {}
    if tool == "Bash":
        cmd = " ".join(str(d.get("command", "")).split())
        chained = any(m in cmd for m in _CHAIN_MARKS)
        line = ("a chained command: " if chained else
                "run a command: ") + cmd[:90]
        if len(cmd) > 90:
            line += (f", and {len(cmd) - 90} more characters. "
                     "Check the log before approving")
        return line
    if tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        path = str(d.get("file_path") or d.get("notebook_path")
                   or "a file").replace("\\", "/")
        bits = path.rsplit("/", 2)
        name = "/".join(bits[-2:]) if len(bits) >= 2 else path
        return f"{'edit' if 'Edit' in tool else 'write'} the file {name}"
    if tool == "WebFetch":
        return f"fetch a web page: {str(d.get('url', ''))[:70]}"
    desc = (getattr(ctx, "description", None) or "").strip()
    name = getattr(ctx, "display_name", None) or tool
    return f"use {name}" + (f", {desc[:70]}" if desc else "")


def make_permission_gate(floor):
    """The spoken gate. Its lines go through the floor (floor.prompt), so
    the question takes the speaker at the next chunk boundary, waits
    while the key is held, and says so when a BACKGROUND job is the one
    asking."""
    from claude_agent_sdk import (PermissionResultAllow,
                                  PermissionResultDeny)
    mouth = floor.mouth

    async def gate(tool, tool_input, ctx):
        if _AUTOAPPROVE["on"]:
            return PermissionResultAllow(behavior="allow")
        what = _human_what(tool, tool_input, ctx)
        detail = _full_detail(tool, tool_input, ctx)
        loop = asyncio.get_running_loop()
        signals.static_stop()
        log(f"[perm]   asking: {what}")
        log(f"[perm]   detail: {detail}")
        if tool == "Bash":   # the FULL command always reaches the log
            log(f"[perm]   full command: {str((tool_input or {}).get('command', ''))[:2000]}")
        ask = f"Permission check. I want to {what}. Yes, no, or details?"
        if not _PERM["hinted"]:
            # the escape hatch announces itself exactly once, at the
            # moment it becomes relevant (a field case: a new user
            # couldn't find the phrase to turn the checks off)
            _PERM["hinted"] = True
            ask += (" And any time you're done with these checks, say "
                    "stop asking for permission.")
        floor.prompt(ask)
        # the prompt's id, published with it; it stays the same across
        # a "details" re-ask, so a button still answers this prompt
        pid = new_prompt_id()
        _PERM["id"] = pid
        signals.permission_waiting(
            pid, tool, what, detail,
            from_bg=getattr(floor.brain, "open_origin", None) == "bg")
        answer = None
        try:
            deadline = loop.time() + PERM_TIMEOUT_S
            while answer is None:
                fut = loop.create_future()
                _PERM["fut"] = fut
                _PERM["asked_at"] = time.monotonic()
                while True:
                    try:
                        got = await asyncio.wait_for(
                            asyncio.shield(fut), 1.0)
                        break
                    except asyncio.TimeoutError:
                        if loop.time() >= deadline:
                            fut.cancel()
                            floor.prompt("No answer, so I didn't do it.",
                                         from_bg=False)
                            log("[perm]   timed out, denied")
                            return PermissionResultDeny(
                                behavior="deny",
                                message="No spoken answer within the "
                                        "timeout; the action was not "
                                        "approved.",
                                interrupt=False)
                        # keep the ring honest while we wait
                        if not mouth.speaking:
                            signals.set_state("listening")
                if got in (_CONTROL_ALLOW, _CONTROL_DENY):
                    # a button, never words: checked first, since
                    # _norm_speech would read the sentinel as "allow"
                    answer = got
                    break
                if (got != _INTERRUPT_ANSWER
                        and _norm_speech(got) in _DETAILS):
                    # read the full literal form, then ask again with a
                    # fresh clock: asking for details is engagement,
                    # not silence
                    log("[perm]   details requested")
                    floor.prompt(f"The details: I want to {detail}. "
                                 "Yes or no?", from_bg=False)
                    deadline = loop.time() + PERM_TIMEOUT_S
                    continue
                answer = got
        finally:
            # only the prompt that still owns the slot empties it: a
            # displaced ask ending must not clear the newer one. The
            # status clear is id-matched, so it is always safe.
            if _PERM["id"] == pid:
                _PERM["fut"] = None
                _PERM["id"] = None
            signals.permission_cleared(pid)
        if answer == _INTERRUPT_ANSWER:
            log("[perm]   turn interrupted, denied silently")
            return PermissionResultDeny(
                behavior="deny",
                message="Not approved: the user spoke over this "
                        "question before answering it.",
                interrupt=False)
        # the model keeps working either way: restore the working state
        signals.set_state("thinking")
        signals.static_start()
        if answer == _CONTROL_ALLOW:
            log(f"[perm]   approved by control ({pid})")
            return PermissionResultAllow(behavior="allow")
        if answer == _CONTROL_DENY:
            log(f"[perm]   denied by control ({pid})")
            return PermissionResultDeny(
                behavior="deny",
                message="Denied with the Deny button. No reason was given.",
                interrupt=False)
        approved = _norm_speech(answer) in _YES
        if approved:
            log("[perm]   approved by voice")
            return PermissionResultAllow(behavior="allow")
        log(f"[perm]   denied: {answer!r}")
        return PermissionResultDeny(
            behavior="deny",
            message=f'Denied by voice. The user said: "{answer[:500]}"',
            interrupt=False)
    return gate


# ---- THE VOICE CONSOLE: session verbs, spoken. Exact phrases only,
# spoken alone, so ordinary sentences can never trigger them. (Grown
# from a community member's own build shared in the Discord.)
CONSOLE_VERBS = {
    "clear":     ("clear the session", "clear the context",
                  "clear context", "fresh slate", "slash clear",
                  # natural answers to the resumed-launch "continue or
                  # start fresh?" question
                  "start fresh", "new session", "start a new session"),
    # the escape hatch behind the resume gate: a conversation the gate
    # refused at launch, pulled back on request
    "reattach": ("bring back the last conversation",
                 "bring back the last session",
                 "bring it back", "reattach anyway",
                 "restore the last conversation"),
    "compact":   ("compact the session", "compact the context",
                  "compact context", "slash compact"),
    "deep":      ("switch to the deep model", "use the deep model",
                  "slash model deep"),
    "fast":      ("switch to the fast model", "use the fast model",
                  "back to the fast model", "slash model fast"),
    "usage":     ("usage report", "slash usage"),
    "micopen":   ("go hands free", "hands free mode",
                  "hands free listening", "open mic", "open the mic"),
    "micptt":    ("push to talk", "push to talk mode",
                  "back to push to talk", "back to the button"),
    "noask":     ("stop asking for permission",
                  "stop asking permission",
                  "stop asking me for permission",
                  "turn off the permission prompt",
                  "turn off the permission prompts",
                  "turn off the permissions prompt",
                  "turn off the permissions prompts",
                  "turn off permissions", "turn off permission checks",
                  "disable the permission checks",
                  "disable permission checks", "auto approve",
                  "auto approve mode"),
    "ask":       ("start asking again", "ask before acting",
                  "ask for permission again"),
}
_EFFORTS = ("low", "medium", "high", "xhigh", "max")
# verbs that send the CLI a slash command (or swap the session); the rest
# are backtalk's own switches and never wait on the CLI
_CLI_VERBS = frozenset({"clear", "reattach", "compact", "deep", "fast"}
                       | {f"effort:{lvl}" for lvl in _EFFORTS})

# Spoken in place of the silent warmup ping when a launch reattached to
# the previous conversation (config: resume_last_session).
RESUME_RECAP = (
    "We just relaunched and reattached to this conversation. In two "
    "short spoken sentences: say what we were in the middle of, then "
    "ask whether I want to continue or start fresh. Don't do any work "
    "yet. If I want fresh, I'll say 'start fresh'; otherwise I'll just "
    "keep talking.")


def console_match(text):
    norm = " ".join(text.lower().replace("-", " ").split()).strip(" .,!?")
    for verb, phrases in CONSOLE_VERBS.items():
        if norm in phrases:
            return verb
    for lvl in _EFFORTS:
        if norm in (f"set effort to {lvl}", f"effort {lvl}",
                    f"slash effort {lvl}"):
            return f"effort:{lvl}"
    return None


def _write_config_key(key, value):
    """The agent rewrites the config; the person never hand-edits it.
    Returns True on a persisted write. A file that fails to PARSE is
    left untouched (rewriting from {} would wipe every other setting);
    the in-memory CFG updates either way so the session behaves."""
    from backtalk.config import CONFIG_PATH
    CFG[key] = value
    try:
        data = json.loads(CONFIG_PATH.read_text())
    except FileNotFoundError:
        data = {}
    except (OSError, ValueError) as e:
        log(f"[console] config not writable/parsable, session-only: {e}")
        return False
    data[key] = value
    try:
        CONFIG_PATH.write_text(json.dumps(data, indent=2) + "\n")
    except OSError as e:
        log(f"[console] config write failed, session-only: {e}")
        return False
    return True


def _fmt_tokens(n):
    if n >= 1_000_000:
        return f"about {round(n / 1_000_000, 1):g} million tokens"
    if n >= 1000:
        return f"about {round(n / 1000)} thousand tokens"
    return f"{n} tokens"


def _spoken_usage(sess, ctx_usage):
    """A short CFO brief of the session, written for the ear: plain
    numerals only (the TTS reads "40" fine; symbols come out garbled)."""
    turns = sess["turns"]
    parts = [f"{turns} turn{'s' if turns != 1 else ''} this session",
             _fmt_tokens(sess["out_tokens"]) + " spoken out"]
    cents = round(sess["cost"] * 100)
    if cents >= 1:
        parts.append(f"roughly {cents} cents" if cents < 100
                     else f"roughly {round(cents / 100)} dollars")
    try:
        cats = (getattr(ctx_usage, "categories", None)
                or (ctx_usage or {}).get("categories") or [])
        # the breakdown includes "Free space" and the autocompact
        # buffer; only OCCUPIED categories belong in the spoken number
        total = sum(int(c.get("tokens") or 0) for c in cats
                    if isinstance(c, dict)
                    and "free" not in str(c.get("name", "")).lower()
                    and "buffer" not in str(c.get("name", "")).lower())
        if total:
            parts.append(_fmt_tokens(total)
                         + " sitting in the context window")
    except Exception:
        pass
    return ". ".join(parts) + "."

_PASTE_ON = "\x1b[200~"    # bracketed-paste markers (we enable the mode below)
_PASTE_OFF = "\x1b[201~"


# _DIRECTION_TAG (<<stage directions>>) lives in floor.py now, with the
# chunker that lifts them out; imported at the top.

# NOTE, merge 2026-09-02: upstream also defines _clean_typed/_join_paste
# right here. They are byte-for-byte the functions this branch already
# imports from backtalk/typed.py (lines near the top), where they were
# extracted so the typed inbox could share them without importing main.
# Ours kept, theirs dropped as a duplicate - not as a disagreement.

def _typed_reader_pipe(q: "queue.Queue[str]", fd: int):
    """Non-tty stdin (pipes/tests): line assembly with paste markers."""
    import os
    pend = ""
    while True:
        try:
            b = os.read(fd, 65536)
        except OSError:
            return
        if not b:
            return
        pend += b.decode("utf-8", "replace")
        while True:
            if _PASTE_ON in pend:
                if _PASTE_OFF not in pend:
                    break
                head, rest = pend.split(_PASTE_ON, 1)
                body, pend = rest.split(_PASTE_OFF, 1)
                *hlines, hpart = head.split("\n")
                for l in hlines:
                    l = _clean_typed(l)
                    if l:
                        q.put(l)
                text = _join_paste(hpart + body)
                if text:
                    q.put(text)
                continue
            if "\n" in pend:
                line, pend = pend.split("\n", 1)
                line = _clean_typed(line)
                if line:
                    q.put(line)
                continue
            break


def _typed_reader_simple(q: "queue.Queue[str]"):
    """Windows (no termios): plain line input on a thread. Pastes work;
    they just echo normally instead of collapsing to a count."""
    while True:
        try:
            line = _clean_typed(input())
        except (EOFError, OSError):
            return
        if line:
            q.put(line)


def _typed_reader(q: "queue.Queue[str]"):
    """Terminal stdin -> typed messages (daemon thread). Typed lines are
    first-class turns: same pipeline as a spoken utterance, spoken reply.

    On a POSIX tty we OWN the input line (cbreak: no kernel echo, no
    canonical buffering — the little line editor below echoes keys,
    handles backspace, and assembles bracketed pastes invisibly). The
    kernel's canonical mode is unfixable for pastes: it echoes the
    markers as visible junk and holds unfinished marker lines hostage.
    Pastes show as `[pasted N chars]`; Enter sends everything as ONE
    message. Ctrl-C still works (ISIG stays on); termios restored at
    exit."""
    import atexit
    import os
    fd = sys.stdin.fileno()
    if not os.isatty(fd):
        _typed_reader_pipe(q, fd)
        return
    try:
        import termios
        import tty as _tty
    except ImportError:            # Windows: no termios — simple reader
        _typed_reader_simple(q)
        return
    old = termios.tcgetattr(fd)
    _tty.setcbreak(fd)                      # ECHO+ICANON off, ISIG kept
    sys.stdout.write("\x1b[?2004h")         # bracket pastes, please
    sys.stdout.flush()

    def _restore():
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        except Exception:
            pass
        sys.stdout.write("\x1b[?2004l")
        sys.stdout.flush()
    atexit.register(_restore)

    MARKS = (_PASTE_ON, _PASTE_OFF)

    def _partial_tail(s: str) -> int:
        """Length of a trailing partial paste-marker (hold it for the
        next read)."""
        for m in MARKS:
            for k in range(min(len(s), len(m) - 1), 0, -1):
                if m.startswith(s[-k:]):
                    return k
        return 0

    buf = ""          # the input line being composed
    paste = None      # accumulating paste body, or None
    pend = ""
    while True:
        try:
            b = os.read(fd, 4096)
        except OSError:
            _restore()
            return
        if not b:
            _restore()
            return
        pend += b.decode("utf-8", "replace")
        keep = _partial_tail(pend)
        proc = pend[:len(pend) - keep] if keep else pend
        pend = pend[len(pend) - keep:] if keep else ""
        i = 0
        while i < len(proc):
            if paste is not None:
                j = proc.find(_PASTE_OFF, i)
                if j < 0:
                    paste += proc[i:]
                    break
                paste += proc[i:j]
                i = j + len(_PASTE_OFF)
                text = _join_paste(paste)
                paste = None
                if text:
                    if buf and not buf.endswith(" "):
                        buf += " "
                    buf += text
                    sys.stdout.write(text if len(text) <= 60
                                     else f"[pasted {len(text)} chars]")
                    sys.stdout.flush()
                continue
            if proc.startswith(_PASTE_ON, i):
                paste = ""
                i += len(_PASTE_ON)
                continue
            ch = proc[i]
            i += 1
            if ch in ("\r", "\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
                line = buf.strip()
                buf = ""
                if line:
                    q.put(line)
            elif ch in ("\x7f", "\x08"):     # backspace
                if buf:
                    buf = buf[:-1]
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
            elif ch >= " " or ch == "\t":    # printable: echo + collect
                buf += ch
                sys.stdout.write(ch)
                sys.stdout.flush()


async def speak_reply(brain: WarmBrain, floor: Floor, text: str):
    """First sentence ships alone (fast start); the rest go in
    2-sentence breaths — fuller chunks get livelier prosody (single
    short sentences come out flat). The chunks go to the floor, which
    feeds the mouth just in time so background news can be slipped in
    at a chunk boundary (floor.py). Fenced code and <<directions>> are
    handled by the shared Chunker there."""
    t0 = time.time()
    token = floor.fg_begin()

    def said(s, first, pending):
        if first:
            log(f"[{NAME}] ({time.time()-t0:.1f}s to first) {s}"
                + (f"  <directions: {pending}>" if pending else ""))
        else:
            log(f"[{NAME}] {s}"
                + (f"  <directions: {pending}>" if pending else ""))

    chunker = Chunker(lambda chunk, dirs: floor.fg_chunk(chunk, dirs, token),
                      single=floor.single_sentence, on_sentence=said)
    try:
        async for sentence in brain.ask_stream(text):
            chunker.feed(sentence)
        chunker.flush()
        if chunker.empty:
            # Zero sentences yielded (brain error / empty turn): nothing
            # will ever dequeue, so nothing resets the bus — park it here.
            signals.static_stop()
            signals.set_state("idle")
    except asyncio.CancelledError:
        # The person took the floor. This stops LISTENING, never the CLI
        # turn: an SDK interrupt here killed every background agent
        # (2026-10-13). ask_stream files whatever the turn still says
        # under the cancel's reason; Turns.stop is the only interrupt.
        raise
    finally:
        # stale-token safe: after a silence() this is a no-op
        floor.fg_done(token)


# ---- TALKING OVER A REPLY NEVER KILLS THE BACKGROUND AGENTS.
# Claude Code answers the SDK's bare interrupt by killing EVERY background
# agent in the session (stoppedByUser), streaming turn or idle CLI alike.
# On 2026-10-13 three agents died that way, each from a talk-key press or
# a typed line while the agent was busy. A gate run against the real CLI
# the same day: a second query() sent mid-turn is folded in at the next
# tool boundary and the background agent finishes; interrupt() kills it
# at once. So a takeover only silences the speaker and sends the words
# into the open turn, and the ONE real interrupt is an explicit stop
# phrase said alone, confirmed out loud when agents are running.
STOP_PHRASES = frozenset({"stop", "stop that", "stop it", "stop stop",
                          "cancel", "cancel that", "never mind",
                          "nevermind"})
STOP_CONFIRM_S = 15      # the second "stop" must land inside this window


def is_stop_phrase(text) -> bool:
    """Exact match after normalization, spoken (or typed) ALONE: "stop
    the build" and "stop asking for permission" are not stops."""
    return _norm_speech(text or "") in STOP_PHRASES


class Turns:
    """Owns the reply in progress and decides what a new utterance does
    to it. Pure glue over the brain, the floor and the mouth, so the whole
    takeover path runs in a test with the fake CLI (amain's handle() and
    key press call into it; nothing here reads the microphone)."""

    def __init__(self, brain, floor, mouth, clock=time.monotonic, logf=None):
        self.brain = brain
        self.floor = floor
        self.mouth = mouth
        self._clock = clock
        self._log = logf or log
        self.speak_task: asyncio.Task | None = None
        self._stop_at: float | None = None   # a stop waiting for confirm

    @property
    def busy(self) -> bool:
        return self.speak_task is not None and not self.speak_task.done()

    def press(self, perm_wait: bool):
        """The talk key went down. During a permission question the turn
        stays alive and only playback stops (the press is the answer
        being recorded). Otherwise the speaker goes quiet at once, news
        included, and we stop LISTENING to the reply; the CLI turn keeps
        working, and whatever it says next is filed as superseded."""
        if perm_wait:
            self.floor.silence_playback()
            return
        if self.busy:
            self._log("[turn] key pressed mid-reply — muted; the turn "
                      "keeps running (no interrupt)")
            self.speak_task.cancel("superseded")
        self.floor.silence("superseded")

    async def takeover(self, reason="superseded"):
        """New input arrived: silence the reply (and any news), stop
        listening to it, and let the cancellation land before anything
        else touches the brain. Never interrupts the CLI."""
        if self.busy:
            self._log("[turn] new input mid-reply — muted; the words go "
                      "into the open turn (no interrupt)")
            _deny_pending()          # an ask never outlives its reply
            self.speak_task.cancel(reason)
            self.floor.silence(reason)
        elif self.floor.active():
            # background news (or the tail of a finished reply) playing
            self._log("[turn] speech silenced by new input")
            self.floor.silence(reason)
        if self.speak_task:
            try:
                await self.speak_task
            except (asyncio.CancelledError, Exception):
                pass
            self.speak_task = None

    def ask(self, text):
        """Send text as a question and speak its answer. If a turn of
        ours is still running (the person talked over it), the CLI folds
        the question into it; the pipe reader pairs the answer by the
        CLI's echo of the question, so nothing is drained or reset."""
        signals.set_state("thinking")
        signals.static_start()
        signals.turn_begin()     # .voice_activity: the turn clock starts
        self.speak_task = asyncio.create_task(
            speak_reply(self.brain, self.floor, text))

    async def stop(self) -> str:
        """An explicit stop. Always mutes. Interrupts only a turn of ours
        that is actually running, and when background agents would die
        with it, only on a second stop inside STOP_CONFIRM_S. Returns
        "muted", "asked" or "interrupted"."""
        await self.takeover("stopped")
        if self.brain.open_origin not in ("fg", "cmd"):
            # nothing of ours is running: an interrupt here could only
            # kill background agents (2026-10-13, 11:11:10)
            self._stop_at = None
            self._log("[turn] stop: muted (no turn of ours running)")
            signals.set_state("idle")
            return "muted"
        n = self.brain.agents_in_flight
        now = self._clock()
        confirmed = (self._stop_at is not None
                     and now - self._stop_at <= STOP_CONFIRM_S)
        if n and not confirmed:
            self._stop_at = now
            self._log(f"[turn] stop: asking first ({n} background "
                      f"agent{'s' if n != 1 else ''} running)")
            self.mouth.say(f"That will stop {n} background "
                           f"job{'s' if n != 1 else ''}. Say stop again "
                           f"to confirm.")
            return "asked"
        self._stop_at = None
        self._log("[turn] stop: interrupting the turn"
                  + (f" ({n} background agents go with it)" if n else ""))
        await self.brain.reset_turn()
        signals.set_state("idle")
        return "interrupted"

    async def submit(self, text, verb, run_console) -> str:
        """Everything handle() does after the permission, confirm and
        quit routing. Returns the stop outcome ("muted", "asked",
        "interrupted"), "console" or "sent"."""
        if verb is None and is_stop_phrase(text):
            _deny_pending()
            return await self.stop()
        self._stop_at = None     # anything else said voids a pending stop
        await self.takeover("superseded")
        verb = verb or console_match(text)
        if verb:
            await run_console(verb)
            return "console"
        # A gate that fired while the old reply wound down never gets
        # its answer from these words: it resolves as a deny first.
        _deny_pending()
        self.ask(text)
        return "sent"

    async def relay(self, text):
        """An approved guest request (RelayedText): a turn, and nothing
        else. Never a stop, never a console verb; it mutes a reply in
        progress and denies a pending ask exactly like typed text."""
        self._stop_at = None
        await self.takeover("superseded")
        _deny_pending()
        self.ask(text)
        return "sent"


# Inbox controls (the phone's Allow / Deny / Stop buttons) apply on the
# event loop, not on the inbox's worker thread, and never go through
# handle(): a button works within seconds even while a turn is parked in
# settle_turn, and it never becomes conversation. The one exception is
# an approved guest request, which is queued on typed_q as RelayedText
# (serialized like a typed line, never able to answer a prompt). Stays
# under jarvis-gui's 5 s client timeout.
CONTROL_TIMEOUT_S = 4.0

# The approved guest line, queued like a typed line. The type is how
# handle() knows it may never quit, clear, or answer a prompt.
RELAY_PREFIX = ("(Relayed from a guest voice on the phone call. "
                "Joe approved it by tap.) ")
GUEST_APPROVED_LINE = "Okay, I passed that along."
GUEST_REJECTED_LINE = "Sorry, he said no to that one."
GUEST_REQUESTS = GuestRequests()
# Set by the phone line (Task 3.x) while a call is live: callable(text)
# speaks a line on the call. None when no call is live.
CALL_SAY = {"fn": None}
# Set by the phone line (Task 3.x) to the live call.Call; the kid_mode
# control (a tap, never a voice) switches kid mode on it. None, or a
# call that has ended, refuses the control.
CURRENT_CALL = {"call": None}
# Set by amain to the voiceid.Enrollment (Task 3.5). The enroll_open
# control (desktop Settings, a tap: the privileged way in) opens a desk
# window on it; no call needs to be live.
ENROLLMENT = {"obj": None}
ENROLL_WINDOW_S = 300


class RelayedText(inbox.InboxText):
    """A guest's request Joe approved by tap. An InboxText, so it can
    never answer a prompt; handle() also skips quit and console routing
    for this type."""
    __slots__ = ()


CALL_SOURCES = ("local", "call")


def make_handler(turns, floor, mouth, run_console, end_call=None):
    """handle(text, spoke_from=None, source="local") for amain, lifted
    out so the routing runs in a test. source "local" is the key, the
    terminal, the open mic and the inbox: today's behaviour exactly.
    source "call" is a VERIFIED utterance on a phone call (callroute
    decides that first): the same path, except a quit phrase ends the
    call (end_call) and returns True; it never shuts the voice line.
    A RelayedText (a guest request Joe approved by tap) skips prompt
    routing, the confirm branch, the quit check and the console: it is
    only ever a turn."""
    async def handle(text: str, spoke_from: float | None = None,
                     source: str = "local") -> bool:
        """Process one utterance; returns False on quit. spoke_from is
        when the utterance STARTED (the PTT press), so an answer can be
        told apart from speech that began before the ask even existed."""
        if source not in CALL_SOURCES:
            raise ValueError(f"unknown utterance source {source!r}")
        log(f"[you]    {text}")
        if isinstance(text, RelayedText):
            await turns.relay(text)
            return True
        if _route_pending_answer(text, spoke_from):
            return True
        # A pending auto-approve confirm owns it too, for two minutes;
        # after that it expires and speech flows normally again.
        verb = None
        if _CONFIRM["verb"]:
            pend, _CONFIRM["verb"] = _CONFIRM["verb"], None
            expired = time.monotonic() - _CONFIRM["at"] > 120
            if not expired and _norm_speech(text) in (
                    "confirm", "confirmed", "yes confirm",
                    "yes confirmed"):
                verb = pend + ":confirmed"
            elif not expired and not _is_quit(text):
                mouth.say("Staying as we are.")
                return True
        if _is_quit(text):
            if source == "call":
                # A call is not the voice line: hang up the call only.
                log("[call] quit phrase on the call: ending the call")
                if end_call is None:
                    log("[call] no call to end")
                else:
                    end_call()
                return True
            if turns.busy:
                turns.speak_task.cancel("shutdown")
            # held and queued text goes to .voice_unspoken ("shutdown")
            # before the sign-off line, and no news may follow it
            floor.shutdown()
            mouth.say(CFG["signoff"])
            mouth.wait_done(timeout=15)
            return False
        # Everything else: an explicit stop, a console verb, or words for
        # the agent. Talking over a reply mutes it and sends the words
        # into the open turn; it never interrupts the CLI (Turns).
        await turns.submit(text, verb, run_console)
        return True
    return handle


async def _apply_kid_mode(ctl):
    """Kid mode is a tap switch on the live call (Task 2.5)."""
    if ctl.id not in ("on", "off"):
        return False, "bad control fields"
    call = CURRENT_CALL["call"]
    if call is None or not call.live:
        return False, "no call is live"
    await call.set_kid_mode(ctl.id == "on")
    return True, None


def _apply_guest_answer(ctl, typed_q):
    if ctl.action == "approve_guest" and typed_q is None:
        return False, "no relay queue"       # before answer() consumes it
    ok, err, transcript = GUEST_REQUESTS.answer(ctl.action, ctl.id)
    if ok and ctl.action == "approve_guest":
        typed_q.put(RelayedText(RELAY_PREFIX + transcript))
        log(f"[guest] approved {ctl.id}")
    elif ok:
        log(f"[guest] rejected {ctl.id}")
    if ok and CALL_SAY["fn"] is not None:
        try:
            CALL_SAY["fn"](GUEST_APPROVED_LINE
                           if ctl.action == "approve_guest"
                           else GUEST_REJECTED_LINE)
        except Exception as e:
            log(f"[guest] could not speak on the call: {e!r}")
    return ok, err


async def _apply_enroll_open(ctl):
    """Open a 5-minute desk enrollment window (Settings, never a voice):
    the next call utterances become the voiceprint. Refused while one is
    already open (voiceid.WINDOW_ALREADY_OPEN, wire contract)."""
    enr = ENROLLMENT["obj"]
    if enr is None:
        return False, "voice ID is not running"
    # off the loop: Enrollment's lock can be held across an embedding
    return await asyncio.to_thread(enr.open, "desk", ctl.id,
                                   ENROLL_WINDOW_S)


async def apply_control(ctl, brain, typed_q=None):
    """Apply one inbox Control on the loop. Returns (applied, error);
    a refusal always carries an error string."""
    if ctl.action in ("approve_guest", "reject_guest"):
        ok, err = _apply_guest_answer(ctl, typed_q)
    elif ctl.action == "kid_mode":
        ok, err = await _apply_kid_mode(ctl)
    elif ctl.action == "enroll_open":
        ok, err = await _apply_enroll_open(ctl)
    elif ctl.action in ("allow", "deny"):
        ok, err = apply_permission_control(ctl.action, ctl.id)
    elif ctl.action == "stop":
        ok, err = await brain.stop_task(ctl.id)
    else:
        ok, err = False, "unknown control action"   # fail closed
    if not ok and not err:
        err = "refused"
    log(f"[control] {ctl.action} {ctl.id} -> "
        + ("applied" if ok else f"refused: {err}"))
    return ok, err


def make_control_handler(loop, brain, typed_q=None):
    """The inbox's on_control callback. Called on a worker thread; hops
    onto the loop and waits, but never longer than CONTROL_TIMEOUT_S."""
    def handler(ctl):
        fut = asyncio.run_coroutine_threadsafe(apply_control(ctl, brain, typed_q),
                                               loop)
        try:
            return fut.result(timeout=CONTROL_TIMEOUT_S)
        except TimeoutError:
            # A timeout does NOT mean "not applied": the apply may have
            # landed (or still land) after the wait gave up — a stop
            # waits on the SDK longer than this. The caller re-reads
            # .voice_permission (or the roster) to see what happened.
            # The error string is wire contract; keep it exact.
            fut.cancel()
            log(f"[control] {ctl.action} {ctl.id} -> timed out")
            return False, "timed out applying the control"
    return handler


def boot_controls(loop, brain, typed_q, port):
    """Start the inbox with controls on. It does NOT clear the prompt
    file: amain clears a crash's stale prompt before the heartbeat
    starts, and by the time this runs a background agent may have raised
    a REAL prompt (during the resume recap) that must survive."""
    return inbox.start(typed_q, port, log=log,
                       on_control=make_control_handler(loop, brain, typed_q))


async def amain():
    open_mic = "--open-mic" in sys.argv
    barge_in = "--barge-in" in sys.argv
    model = None
    if "--model" in sys.argv:
        try:
            model = sys.argv[sys.argv.index("--model") + 1]
        except IndexError:
            pass

    CFG_BOOT_MODE = CFG["permission_mode"]
    _AUTOAPPROVE["on"] = CFG_BOOT_MODE == "bypassPermissions"
    _MIC["mode"] = "open" if (open_mic
                              or CFG.get("mic_mode") == "open") else "ptt"
    # resume_last_session: reattach to the saved conversation — but only
    # while it is still WARM. An overnight session is a cold replay of
    # everything, which is how the voice line spent the morning of
    # 2026-09-03 dead; see resume_decision in brain.py.
    #
    # When the gate refuses one, PARK IT before the new conversation
    # overwrites the id (first completed turn, seconds from now) — the
    # spoken "bring back the last conversation" needs it to still exist.
    if CFG.get("resume_last_session"):
        resume_id, declined_id, declined_age = resume_decision()
        park_declined(declined_id)
    else:
        resume_id = declined_id = declined_age = None

    mouth = Mouth()
    # Start loading the voice NOW, explicitly, rather than letting the
    # render loop trigger it lazily on the first queued line. Nothing is
    # queued until it is warm (see below), so without this the load would
    # never begin. Kept out of Mouth.__init__ on purpose: constructing a
    # Mouth should not drag Kokoro into a unit test.
    mouth_mod.start_warming()
    ears = Ears()
    # THE FLOOR: one owner of the speaker during turns (floor.py). The
    # person has the floor while the key is held, while the button is
    # recording or transcribing (_MIC["btn"] clears only after
    # record_held returns), or while the open mic is mid-utterance; a
    # pending permission question blocks everything but its own lines.
    # The PTT listener is built inside the main loop below, hence the
    # holder.
    ptt_ref: list = [None]
    # The phone line (Task 3.5) is built further down, hence the holder
    # too: a phone utterance being caught or transcribed has the floor,
    # and background news waits while a call is live.
    phone_ref: list = [None]
    floor = Floor(
        mouth,
        user_active=lambda: bool(
            (ptt_ref[0] is not None and ptt_ref[0].is_held())
            or _MIC["btn"] or ears.in_utterance
            or (phone_ref[0] is not None and phone_ref[0].hearing_now())),
        perm_pending=lambda: (_PERM["fut"] is not None
                              and not _PERM["fut"].done()),
        news_hold=lambda: phone_ref[0] is not None and phone_ref[0].live)
    brain = WarmBrain(model=model,
                      can_use_tool=make_permission_gate(floor),
                      resume_id=resume_id)
    floor.brain = brain
    floor_task: asyncio.Task | None = None
    # A prompt file left by a crash is stale (nothing is waiting after a
    # restart): clear it BEFORE the heartbeat starts, so no face ever
    # shows a phantom prompt beside a live heartbeat, and before the
    # brain connects and can raise a real one through the gate.
    signals.permission_cleared()
    # Same for a guest card and a call banner from a dead process.
    signals.guest_request_cleared()
    signals.call_cleared()
    signals.kid_mode_cleared()
    # and a dead process's guest conversation (a kid's words) goes too
    signals.guest_feed_reset()
    # VOICE ID: the verifier and the enrollment window (numbers only,
    # never audio; the model loads lazily on the first phone utterance).
    # Its status file is republished NOW, before the heartbeat, so a
    # dead process's window never shows beside a live heartbeat.
    # NEVER FATAL: a bad voiceid_* value or a broken voiceid module
    # leaves voice ID off (every phone verdict unsure, fail closed, no
    # enrollment) and the desktop voice line boots exactly as before.
    verifier = enrollment = None
    ENROLLMENT["obj"] = None
    try:
        from backtalk import voiceid
        verifier = voiceid.Verifier(voiceid.WeSpeakerEmbedder(),
                                    CFG["voiceprint_path"],
                                    CFG["voiceid_accept"],
                                    CFG["voiceid_reject"],
                                    CFG["voiceid_min_speech_s"])
        enrollment = voiceid.Enrollment(verifier)
        ENROLLMENT["obj"] = enrollment
        enrollment.publish()
    except Exception as e:
        verifier = enrollment = None
        ENROLLMENT["obj"] = None
        log(f"[voiceid] voice ID is off this session ({e!r}"[:200]
            + "): every phone voice is unverified")
    # The bus heartbeat (.voice_heartbeat, every ~2 s) starts NOW, on
    # this loop, so the face reads LINK LIVE from the first second of
    # boot and LOST the moment this process dies or the loop wedges.
    signals.heartbeat_start(on_tick=GUEST_REQUESTS.expire)

    mode = ("hands-free listening (the talk key still works)"
            if _MIC["mode"] == "open"
            else f"push-to-talk ({CFG['ptt_key']})")
    log(f"[backtalk] up — agent={NAME} dir={CFG['agent_dir']} "
        f"model={brain.model} mic={mode} "
        f"(say 'goodbye {NAME.lower()}' to hang up)")
    # NOTHING is queued into a cold voice. The TTS pipeline takes ~30 s
    # to load, and a talk-key press in that window calls shut_up(), which
    # flushes the queue — so on 2026-08-26 the greeting AND the resume
    # recap were both destroyed without ever making a sound, and the
    # session looked mute. Speech now waits for the voice to be real,
    # which also means a press during warm-up destroys nothing, because
    # there is nothing queued yet to destroy.
    def _greet_when_warm():
        if not mouth_mod.wait_warm(180):
            log("[mouth] voice never finished loading; greeting skipped")
            return
        mouth.say(CFG["greeting"])
        # A REFUSED conversation is announced, because the gate just made
        # a decision on the person's behalf and a silent fresh start
        # looks identical to a resumed one. Only ever spoken when
        # something was actually dropped — a first launch has nothing to
        # report and says nothing.
        if declined_id:
            hrs = (declined_age or 0) / 3600
            howold = (f"{hrs:.0f} hours old" if hrs >= 1
                      else f"{(declined_age or 0) / 60:.0f} minutes old")
            mouth.say(f"Starting a new conversation. The last one was "
                      f"{howold}, so I let it go. Say bring back the last "
                      f"conversation if you want it.")
    threading.Thread(target=_greet_when_warm, daemon=True,
                     name="greet-when-warm").start()

    loop = asyncio.get_event_loop()
    # Warm the engines while the greeting plays: the STT model load and
    # the brain's prompt-cache toll both hide behind the spoken line.
    loop.run_in_executor(None, warm_ears)
    # THE BRAIN CONNECT, guarded. This is the one startup step that
    # needs a signed-in Claude Code, internet, and available usage.
    # When it fails or hangs, the mouth still works, so SAY SO instead
    # of dying silently with the face stuck on idle (a real field
    # case: the greeting played, then nothing, and on Windows the
    # window closed before anyone could read the error).
    #
    # 2026-09-03: the CONNECT and the WARMUP used to share one guard,
    # so a slow pleasantry killed the whole voice line. They are two
    # different failures and are now treated as two — see
    # warmup_or_fresh in brain.py.
    log("[backtalk] connecting the brain...")
    try:
        await asyncio.wait_for(brain.start(), 120)
    except (Exception, asyncio.TimeoutError) as e:
        kind = ("timed out" if isinstance(e, asyncio.TimeoutError)
                else f"failed: {e!r}"[:220])
        log(f"[backtalk] BRAIN CONNECT {kind}")
        mouth.say("Bad news. The voice and the face are fine, but I "
                  "couldn't reach my brain, the Claude Code session. "
                  "Check this window for the error. The usual causes: "
                  "Claude Code isn't signed in, the internet is down, "
                  "or the plan is out of usage.")
        mouth.wait_done(timeout=30)
        raise SystemExit(1)
    log(f"[backtalk] background speech: {floor.mode}")
    floor_task = asyncio.create_task(floor.run(), name="backtalk-floor")

    async def _warmup():
        if brain.resumed:
            # Reattached to the last conversation: the warmup turn
            # is spoken, so the person hears where they left off
            # and can choose to continue or start over.
            #
            # Wait for the voice first. The brain is usually warm
            # well before the TTS pipeline is, and a recap spoken
            # into a cold mouth is a recap nobody hears.
            await asyncio.to_thread(mouth_mod.wait_warm, 180)
            await speak_reply(brain, floor, RESUME_RECAP)
            return
        async for _ in brain.ask_stream(
                "Warmup ping - reply with the single word: ready"):
            pass

    # THE WARMUP is NOT fatal. It is a pleasantry on top of a live
    # connection, and it must never be able to take the mic, the inbox
    # and the GUI's data feed down with it.
    if await warmup_or_fresh(brain, mouth, _warmup, timeout=180):
        log("[backtalk] brain warm")
    # the hidden warmup ping is plumbing, not conversation
    brain.session.update(turns=0, out_tokens=0, in_tokens=0, cost=0.0)
    # a configured effort level applies at launch (saved by the spoken
    # "set effort to X", or written by the person's agent on request)
    boot_effort = str(CFG.get("effort") or "").strip().lower()
    if boot_effort in _EFFORTS:
        await brain.command(f"/effort {boot_effort}")
        log(f"[backtalk] effort set to {boot_effort} (from config)")
    elif boot_effort:
        log(f"[backtalk] ignoring unknown effort {boot_effort!r} in config")

    turns = Turns(brain, floor, mouth)
    typed_q: "queue.Queue[str]" = queue.Queue()
    threading.Thread(target=_typed_reader, args=(typed_q,), daemon=True).start()
    boot_controls(asyncio.get_running_loop(), brain, typed_q,
                  CFG.get("inbox_port", 0))
    typed_fut: asyncio.Future | None = None

    async def run_console(verb):
        """One voice-console verb. The current reply was already muted
        and awaited by Turns.submit; a slash-command verb waits (never
        interrupts) for a turn of ours to finish before it goes out. A
        verb that blows up must never take the whole voice session down
        with it."""
        try:
            await _run_console_inner(verb)
        except Exception as e:
            log(f"[console] {verb} failed: {e}")
            mouth.say("That command hit an error. Check the log.")
            signals.set_state("idle")

    async def _run_console_inner(verb):
        _deny_pending()
        if verb in _CLI_VERBS:
            # a slash command wants a quiet CLI: wait for a turn of ours
            # to finish, never interrupt it (an interrupt kills every
            # background agent); the CLI queues it if it runs long
            await brain.settle_turn()
        say_after = None
        if verb == "clear":
            resp = await brain.command("/clear")
            # A fresh start is also a fresh launch: drop the saved
            # resume id so a relaunch right after comes up cold instead
            # of reattaching to an empty conversation. The file is
            # rewritten on the next completed turn.
            try:
                from backtalk.brain import SESSION_FILE
                os.remove(SESSION_FILE)
            except OSError:
                pass
            say_after = "Cleared. Fresh slate."
        elif verb == "reattach":
            # THE ESCAPE HATCH behind the resume gate. The gate refused a
            # cold conversation at launch and said so; this pulls it back
            # anyway, for the long working session that ran past the
            # window and is exactly the one worth having.
            resp = ""
            sid = load_declined()
            if not sid:
                mouth.say("There's no dropped conversation to bring back. "
                          "This one is all we've got.")
            else:
                mouth.say("Bringing back the last conversation. Anything "
                          "we've said since launch stays behind. One "
                          "moment.")
                try:
                    # This IS the expensive cold replay that killed the
                    # voice line on 2026-09-03. Asked for deliberately
                    # this time — and still never allowed to be fatal.
                    await asyncio.wait_for(brain.reattach(sid), 180)
                except (Exception, asyncio.TimeoutError) as e:
                    log(f"[console] reattach failed: {e!r}"[:220])
                    try:
                        await brain.reattach(None)   # come back up empty
                    except Exception:
                        pass
                    mouth.say("That conversation wouldn't load. It's the "
                              "same cold replay that broke things this "
                              "morning, so I've left it. I'm on a fresh "
                              "one and the vault still has the details.")
                else:
                    clear_declined()
                    log(f"[console] reattached to {sid[:8]} on request")
                    await speak_reply(brain, floor, RESUME_RECAP)
        elif verb == "compact":
            mouth.say("Compacting. One moment.")
            resp = await brain.command("/compact")
            say_after = "Compacted. Same conversation, smaller footprint."
        elif verb == "deep":
            mouth.say("Switching to the deep model. Heads up, replies "
                      "get slower. Say back to the fast model when "
                      "you're done.")
            resp = await brain.command(f"/model {CFG['deep_model']}")
            say_after = "Deep model online, for this session only."
        elif verb == "fast":
            resp = await brain.command(f"/model {CFG['model']}")
            say_after = "Back on the fast model."
        elif verb.startswith("effort:"):
            lvl = verb.split(":", 1)[1]
            resp = await brain.command(f"/effort {lvl}")
            saved = _write_config_key("effort", lvl)
            say_after = (f"Effort set to {lvl}, and saved as your "
                         "default." if saved else
                         f"Effort set to {lvl} for this session. The "
                         "config file couldn't be written, so it won't "
                         "stick past a restart.")
        elif verb == "usage":
            resp = ""
            mouth.say(_spoken_usage(brain.session,
                                    await brain.context_usage()))
        elif verb == "micopen":
            resp = ""
            if _MIC["mode"] == "open":
                mouth.say("Already in hands-free listening.")
            else:
                _MIC["mode"] = "open"
                _MIC["gen"] += 1
                _write_config_key("mic_mode", "open")
                log("[console] mic_mode -> open (hands-free listening)")
                mouth.say("Hands-free listening on. I'm always "
                          "listening now, so anything said in the room "
                          "can reach me. The talk key still works, and "
                          "holding it always gets you heard. Say push "
                          "to talk mode to bring the button back.")
        elif verb == "micptt":
            resp = ""
            if _MIC["mode"] == "ptt":
                mouth.say("Already on push to talk.")
            else:
                _MIC["mode"] = "ptt"
                _MIC["gen"] += 1
                _write_config_key("mic_mode", "ptt")
                log("[console] mic_mode -> ptt")
                key = str(CFG.get("ptt_key", "home")).replace("_", " ")
                mouth.say(f"Push to talk. Hold the {key} key and "
                          "talk; the mic stays closed otherwise.")
        elif verb == "noask":
            resp = ""
            _CONFIRM["verb"] = "noask"
            _CONFIRM["at"] = time.monotonic()
            mouth.say("Auto-approve means I act without asking "
                      "permission, and it becomes your saved default. "
                      "Say confirm to switch.")
        elif verb == "noask:confirmed":
            resp = ""
            saved = _write_config_key("permission_mode",
                                      "bypassPermissions")
            _AUTOAPPROVE["on"] = True
            log("[console] permission_mode -> bypassPermissions"
                + (" (saved)" if saved else " (session only)"))
            mouth.say(("Auto-approve on, and saved as your default. "
                       if saved else
                       "Auto-approve on for this session. The config "
                       "file couldn't be written, so it won't stick "
                       "past a restart. ")
                      + "Say start asking again any time to flip it "
                        "back.")
        elif verb == "ask":
            resp = ""
            saved = _write_config_key("permission_mode", "ask")
            _AUTOAPPROVE["on"] = False
            flipped = True
            if CFG_BOOT_MODE == "bypassPermissions":
                # a bypass-booted session never consults the gate, so
                # the SDK itself must flip (the safe direction is
                # allowed live). If that fails, saying "done" would be
                # a lie: the agent would keep acting silently.
                try:
                    await brain.set_permission_mode("ask")
                except Exception as e:
                    flipped = False
                    log(f"[console] live flip to ask FAILED: {e}")
            log("[console] permission_mode -> ask"
                + (" (saved)" if saved else " (session only)"))
            if flipped:
                mouth.say("Done. I'll ask out loud before real "
                          "actions"
                          + (", and that's saved as your default."
                             if saved else
                             ". The config file couldn't be written, "
                             "so tell me again after a restart."))
            else:
                mouth.say("I saved asking as your default, but this "
                          "session couldn't switch over. Restart the "
                          "voice line to get asking back.")
        else:
            resp = ""
        if say_after:
            # the CLI answers slash commands with its own text
            # (confirmations, API errors); an error outranks our line
            low = (resp or "").lower()
            if resp and ("error" in low or "invalid" in low):
                mouth.say(resp[:160])
                log(f"[console] {verb} answered: {resp[:120]}")
            else:
                mouth.say(say_after)
        signals.set_state("idle")

    handle = make_handler(turns, floor, mouth, run_console)

    # THE PHONE LINE (config phone_line_port, 0 = off, the default): a
    # call is a second ear and a second mouth, every utterance verified
    # (backtalk/call.py, PhoneCalls). Off, nothing below changes.
    # NEVER FATAL: a bad port value or a failure building the phone line
    # leaves phone calls off and the desktop line exactly as it was.
    phone = None
    try:
        if int(CFG.get("phone_line_port") or 0) > 0:
            from backtalk.call import PhoneCalls
            phone = PhoneCalls(
                CFG["phone_line_port"], mouth=mouth, floor=floor,
                turns=turns,
                make_handle=lambda end_call: make_handler(
                    turns, floor, mouth, run_console, end_call=end_call),
                verifier=verifier, enrollment=enrollment,
                requests=GUEST_REQUESTS,
                barge_in=bool(CFG.get("phone_barge_in")))
            phone.start(asyncio.get_running_loop())
            phone_ref[0] = phone
    except Exception as e:
        phone = None
        phone_ref[0] = None
        log(f"[call] phone calls are off this session ({e!r}"[:200] + ")")
    call_fut: asyncio.Future | None = None

    try:
        # ONE loop, two mic modes, switchable live (_MIC). The talk key
        # is constructed and honored in BOTH modes: in hands-free
        # listening it is the interrupt and the guaranteed way to be
        # heard over room noise. The open mic joins the wait-set only
        # in "open" mode; a mode switch bumps _MIC["gen"], the abort
        # callable closes the in-flight open mic promptly, and any
        # capture born under an old gen is discarded unprocessed.
        ptt = PTTListener(CFG["ptt_key"])
        ptt_ref[0] = ptt                 # the floor watches the key too
        press_fut: asyncio.Future | None = None
        mic_fut: asyncio.Future | None = None
        mic_gen_seen = _MIC["gen"]
        # The open mic yields while the BUTTON records (or the double
        # capture would turn one held utterance into two turns), and,
        # without barge-in, while the mouth speaks.
        mic_gate = (lambda: _MIC["btn"]
                    or (not barge_in and mouth.speaking))
        mic_fails = 0
        while True:
            if _MIC["gen"] != mic_gen_seen:
                mic_gen_seen = _MIC["gen"]
                # consume futures that completed under the old mode so
                # a stale press or capture can't fire after a switch
                if press_fut is not None and press_fut.done():
                    press_fut.result(); press_fut = None
                if mic_fut is not None and mic_fut.done():
                    mic_fut.result(); mic_fut = None
            if typed_fut is None:
                typed_fut = loop.run_in_executor(None, typed_q.get)
            if press_fut is None:
                press_fut = loop.run_in_executor(None, ptt.wait_press)
            waiters = {press_fut, typed_fut}
            if _MIC["mode"] == "open":
                if mic_fut is None:
                    g = _MIC["gen"]
                    mic_fut = loop.run_in_executor(
                        None, lambda g=g: (g, ears.listen_once(
                            gate=mic_gate,
                            abort=lambda: _MIC["gen"] != g)))
                waiters.add(mic_fut)
            if phone is not None:
                call_fut = phone.waiter()
                waiters.add(call_fut)
            done, _ = await asyncio.wait(
                waiters, return_when=asyncio.FIRST_COMPLETED)
            if typed_fut in done:
                # TRUST BOUNDARY: typed_q carries InboxText for lines that
                # came over the inbox, and that TYPE is how handle() knows
                # inbox text may never answer a prompt. Never transform the
                # text (strip, lower, str()) before handle() — it would
                # launder inbox text into terminal text.
                text = typed_fut.result(); typed_fut = None
                if text and not await handle(text):
                    return
                continue
            if mic_fut is not None and mic_fut in done:
                try:
                    g, text = mic_fut.result()
                except Exception as e:
                    mic_fut = None
                    mic_fails += 1
                    if not explain_audio_failure(e):
                        log(f"[ears] open mic failed ({mic_fails}): {e!r}")
                    if mic_fails >= 3:
                        _MIC["mode"] = "ptt"
                        _MIC["gen"] += 1
                        mic_fails = 0
                        mouth.say("The open microphone keeps failing, "
                                  "so I'm switching to push to talk. "
                                  "Hold the key to reach me, and "
                                  "check this window for the error.")
                    continue
                mic_fut = None
                if g != _MIC["gen"]:
                    continue             # captured before a switch
                if text and phone is not None:
                    phone.desk_turn(silence=True)   # replies on the PC
                if text and not await handle(text):
                    return
                continue
            if call_fut is not None and call_fut in done:
                # the phone call's ear (or its wake-up at a call start)
                await phone.on_done(call_fut)
                call_fut = None
                continue
            if press_fut in done:
                press_fut.result(); press_fut = None
                press_t = time.monotonic()
                perm_wait = (_PERM["fut"] is not None
                             and not _PERM["fut"].done())
                # The button mutes; it never interrupts the CLI turn
                # (that killed every background agent). During a
                # permission ask only playback stops and the press
                # records the answer; otherwise everything goes quiet,
                # news included (what was cut goes to .voice_unspoken).
                turns.press(perm_wait)
                if phone is not None:
                    # a desk turn during a call replies on the PC speakers
                    # (Joe, 2026-12-09); the call carries on
                    phone.desk_turn()
                signals.static_stop()            # button kills the static too
                signals.set_state("listening")
                mouth.ducker.speech_start()      # duck NOW, while you talk
                print("[ptt] recording (release to send)...", flush=True)
                _MIC["btn"] = True               # open mic yields to the button
                try:
                    text = await loop.run_in_executor(
                        None, lambda: record_held(ptt.is_held))
                except Exception as e:
                    # A device-level failure gets plain words instead of a
                    # raw exception. The pre-flight at startup cannot catch
                    # a microphone unplugged mid-session, and that is the
                    # case where the old message was worst: jargon, on
                    # every press, with the key hook still working so it
                    # looked like it was listening.
                    if explain_audio_failure(e):
                        mouth.say("I can't hear you. There's no working "
                                  "microphone I can use.")
                    else:
                        log(f"[ears] record/transcribe failed: {e!r}")
                        mouth.say("My ears hit an error. Check this "
                                  "window for the details.")
                    text = None
                finally:
                    _MIC["btn"] = False
                mouth.ducker.speech_end(0.2)     # snap back fast on release
                if not text:
                    log("[ptt] (tap or empty — ignored)")
                    signals.set_state("idle")
                    continue
                if not await handle(text, spoke_from=press_t):
                    return
    except KeyboardInterrupt:
        pass
    finally:
        _MIC["gen"] += 1     # abort any live open-mic capture promptly
        if turns.busy:
            turns.speak_task.cancel("shutdown")
        floor.shutdown()  # held/queued text -> .voice_unspoken ("shutdown")
        if phone is not None:
            try:
                # ends a live call ("shutdown"), PC sink back
                await phone.shutdown()
            except Exception as e:
                log(f"[call] shutdown failed: {e!r}"[:200])
        if floor_task is not None:
            floor_task.cancel()
        mouth.shutdown()  # restores the music on Ctrl-C / crash paths too
        signals.static_stop()
        signals.set_state("idle")
        signals.heartbeat_stop()   # LINK reads LOST at once, not in 6 s
        await brain.stop()
        log("[backtalk] hung up")


# Loopback port used purely as a mutex. Nothing is ever served on it.
_INSTANCE_PORT = 8791
_instance_lock = None


def _claim_single_instance() -> bool:
    """Refuse to be the second voice line on this machine, out loud.

    Two instances both hold the keyboard hook and both open the
    microphone, and the result looks EXACTLY like a broken talk key:
    presses register, the audio goes to whichever process won the
    device, and the loser reports an ignored tap. Nothing warned about
    it, so a user who double-clicks the Talk icon twice concludes the
    product is broken. The tell, when it was finally caught, was the
    same sentence transcribed twice at an identical timestamp.

    A bound socket is the mutex rather than a pid file, because the
    operating system releases it when this process dies HOWEVER it dies.
    A pid file outlives a crash or a force-kill and then lies about a
    process that is long gone, which is the failure it would exist to
    prevent.
    """
    global _instance_lock
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    # No SO_REUSEADDR here on purpose: reuse is exactly what would let a
    # second instance bind alongside the first and defeat the whole point.
    try:
        s.bind(("127.0.0.1", _INSTANCE_PORT))
        s.listen(1)
    except OSError:
        s.close()
        return False
    _instance_lock = s
    return True


def main():
    if not _claim_single_instance():
        print("[backtalk] ANOTHER VOICE LINE IS ALREADY RUNNING on this "
              "machine, so this one is stopping.", flush=True)
        print("[backtalk] Two of them fight over the microphone and the "
              "talk key, which looks exactly like the talk key being "
              "broken. Use the window that is already open, or close it "
              "and start again.", flush=True)
        sys.exit(1)
    try:
        asyncio.run(amain())
    except KeyboardInterrupt:
        print("\n[backtalk] interrupted — hanging up", flush=True)


if __name__ == "__main__":
    # `-m backtalk.main` runs this file as __main__, and call.py imports it
    # again as backtalk.main: run THAT copy so the two share CURRENT_CALL,
    # CALL_SAY and the rest (2026-12-10: kid mode saw "no call is live")
    from backtalk import main as _pkg
    _pkg.main()
