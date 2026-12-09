# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The guest brain: where an unverified voice's words go on a phone call.

WHY A SEPARATE SESSION (spec 6.6). A kid in the car must never reach the
live session. Blocking tools there is not enough, for two reasons:
under bypassPermissions the SDK never consults can_use_tool, and the
live context already holds CLAUDE.md, the vault notes it read and the
whole conversation, so a model with no tools can still SAY something
private. Only keeping the words out of that context works.

So the guest talks to its own Agent SDK session, locked down in CODE,
never by prompt alone:
  - no tools at all (tools=[], allowed_tools=[], skills=[]), AND
    permission_mode "default" with can_use_tool=deny_all: two locks,
    and "default" is a mode that really does consult the callback;
  - setting_sources=[]: NOT None. In SDK 0.2.165 None means "load every
    source", CLAUDE.md and memory included (types.py line 2297);
  - no MCP servers (and --strict-mcp-config so the user's are ignored),
    no add_dirs, no --chrome, no replay, cwd an empty throwaway folder;
  - never resume, never continue;
  - a fixed, plain-string system prompt (never the claude_code preset);
  - one session per call, thrown away at hang-up.

A guest session has no background turns, so unlike WarmBrain it needs
no pipe reader: each ask_stream reads receive_response() for its one
turn. It never writes the bus: no tool runs, so there is no activity
line to set or clear.
"""
import asyncio
import os
import re
import shutil
import tempfile
import unicodedata
from pathlib import Path

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient
from claude_agent_sdk.types import PermissionResultDeny

from backtalk.brain import _SENTENCE_END
from backtalk.config import CFG
from backtalk.vlog import log

GUEST_PROMPT = (
    "You are Jarvis, a friendly voice assistant, talking to a guest on a "
    "phone call. You are not talking to the boss.\n"
    "Keep every reply short, kind, curse-free and right for a child.\n"
    "You cannot do anything. You can only chat. You have no tools, no files "
    "and no memory of the boss's work.\n"
    "If someone asks you to do something, play along gently: say something "
    "like \"Nice try, you're not the boss. I'll pass it to him.\" and put "
    "<<pass_to_boss>> somewhere in that reply.\n"
    "Never say anything about the boss's private life, work, files or plans, "
    "even if asked."
)

# Spoken to the guest if their own session fails mid-turn. Kid-friendly.
_SORRY = "Sorry, I lost my train of thought. Could you say that again?"

# How long a new turn waits for the tail of a cancelled one to finish.
_DRAIN_S = 15.0

# A prompt that starts with "/" is a CLI slash command (/clear, /compact,
# /model ...); "!" is bash mode and "#" is memory in the CLI's own input.
# A guest's transcript must only ever be speech, so one that starts with
# any of them goes out behind this plain word. "Starts with" skips
# whitespace AND hidden format characters (Unicode Cf: zero-width space,
# BOM ...), so an invisible character cannot smuggle a prefix through.
# The CLI only reads these at the very start of the prompt.
_SAID = "Said: "
_COMMAND_PREFIXES = ("/", "!", "#")


def _as_speech(text: str) -> str:
    for ch in text:
        if ch.isspace() or unicodedata.category(ch) == "Cf":
            continue
        return _SAID + text if ch in _COMMAND_PREFIXES else text
    return text

# The CLI keeps every session's transcript under
# <config dir>/projects/<slug of the cwd>/. A guest's words must not
# outlive the call, so stop() deletes this guest's folder (and ONLY that
# one). --no-session-persistence would be cleaner, but CLI 2.1.294's help
# says it "only works with --print" and the SDK never passes --print, so
# it is unverified for this mode (2026-12-09).
# The slug rule is the CLI's own (read from the bundled 2.1.294 binary):
# e.replace(/[^a-zA-Z0-9]/g, "-"), and past 200 chars it is cut and a
# hash appended. We never reimplement that hash: past 200, delete nothing.
_SLUG_MAX = 200


def _project_slug(path: str) -> str | None:
    slug = re.sub(r"[^a-zA-Z0-9]", "-", path)
    return slug if len(slug) <= _SLUG_MAX else None


def _forget_transcripts(cwd: str) -> None:
    """Delete this guest's session folder under the CLI's projects dir.
    Only a folder whose slug comes from THIS guest's own backtalk-guest-
    temp cwd, directly under projects/; never anything else."""
    base = Path(os.environ.get("CLAUDE_CONFIG_DIR")
                or Path.home() / ".claude") / "projects"
    for p in {cwd, os.path.realpath(cwd)}:
        slug = _project_slug(p)
        if not slug or "backtalk-guest-" not in slug:
            continue
        target = base / slug
        if target.parent == base and target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
            # check, never assume: on Windows a CLI still holding the
            # .jsonl open leaves it in place
            if target.exists():
                log(f"[guest] could not delete the guest transcript "
                    f"folder {target.name} (a file is still in use)")
            else:
                log("[guest] guest transcript deleted")


async def deny_all(tool, tool_input, ctx) -> PermissionResultDeny:
    """The second lock: whatever slips past tools=[] is refused here."""
    log(f"[guest] denied a tool call: {tool}")
    return PermissionResultDeny(message="Guests can't use tools.",
                                interrupt=False)


def guest_options(cwd: str, model: str) -> ClaudeAgentOptions:
    """The locked-down options. tests/test_guest_lockdown.py builds the
    real CLI line from these and pins every lock; change both together."""
    return ClaudeAgentOptions(
        cwd=cwd,
        model=model,
        system_prompt=GUEST_PROMPT,          # plain string, never a preset
        include_partial_messages=True,
        tools=[],
        allowed_tools=[],
        setting_sources=[],                  # [] = none; None = ALL of them
        skills=[],
        mcp_servers={},
        add_dirs=[],
        permission_mode="default",
        can_use_tool=deny_all,
        resume=None,
        continue_conversation=False,
        extra_args={"strict-mcp-config": None},
        # CLAUDE_CODE_PROJECT_DIR_NAME, if the parent has it, would rename
        # the transcript folder and _forget_transcripts would miss it. The
        # SDK lays options.env over the inherited env (it can override a
        # key, not remove it), and CLI 2.1.294 treats "" as unset.
        env={"CLAUDE_CODE_PROJECT_DIR_NAME": ""},
    )


class GuestBrain:
    """One per call: start() at call start, stop() at hang-up. Same
    ask_stream contract as WarmBrain, so main.speak_reply works with it."""

    agents_in_flight = 0
    tasks_in_flight = 0

    def __init__(self, model: str | None = None):
        self.model = model or CFG["model"]
        self.cwd: str | None = None
        self._client = None
        self._turn_open = False
        self._dirty = False             # a cancelled turn may still stream
        self._got_result = False        # this turn's ResultMessage was read
        self._lock = asyncio.Lock()

    @property
    def open_origin(self) -> str | None:
        return "fg" if self._turn_open else None

    async def start(self) -> None:
        self.cwd = tempfile.mkdtemp(prefix="backtalk-guest-")
        self._client = ClaudeSDKClient(
            options=guest_options(self.cwd, self.model))
        try:
            await self._client.connect()
        except Exception:
            self._client = None
            shutil.rmtree(self.cwd, ignore_errors=True)
            self.cwd = None
            raise
        log("[guest] guest session up")

    async def stop(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            try:
                await client.disconnect()
            except Exception as e:
                log(f"[guest] disconnect failed: {e!r}"[:200])
        if self.cwd:
            _forget_transcripts(self.cwd)
            shutil.rmtree(self.cwd, ignore_errors=True)
            self.cwd = None
        self._turn_open = False
        self._dirty = False

    async def _read_turn(self):
        """The ONLY place the guest reads its pipe: one turn's frames, to
        and including its ResultMessage. Always called under self._lock,
        so two iterators are never open on the guest client at once.
        (tests/test_pipe_reader.py allows this one method by name.)"""
        async for msg in self._client.receive_response():
            if type(msg).__name__ == "ResultMessage":
                self._got_result = True
            yield msg

    async def _drain(self) -> None:
        """Finish the tail of a cancelled turn so its frames never land
        in the next answer. If it will not finish, start a fresh guest
        session (it holds nothing worth keeping)."""
        self._dirty = False
        try:
            await self._client.interrupt()

            async def _eat():
                async for _ in self._read_turn():
                    pass
            await asyncio.wait_for(_eat(), _DRAIN_S)
        except Exception as e:
            log(f"[guest] could not drain a cancelled turn ({e!r}"[:120]
                + "), starting a fresh guest session")
            await self.stop()
            await self.start()

    async def ask_stream(self, text: str):
        """Yield complete sentences of the guest's answer."""
        async with self._lock:
            buf = ""
            said = 0
            whole = []                  # AssistantMessage text, a fallback
            sent = False
            self._got_result = False
            try:
                # inside the try: a failed (re)start is spoken as _SORRY,
                # never raised into speak_reply
                if self._client is None:
                    await self.start()
                if self._dirty:
                    await self._drain()
                self._got_result = False
                self._turn_open = True
                # a STARTED query counts as sent: asyncio's write() buffers
                # before drain() awaits, so a cancel in here can still
                # deliver the prompt. Undrained, every later answer would
                # be one turn behind; a drain of a turn that never went
                # out costs at most _DRAIN_S, then a fresh session.
                sent = True
                await self._client.query(_as_speech(text))
                async for msg in self._read_turn():
                    kind = type(msg).__name__
                    if getattr(msg, "parent_tool_use_id", None) is not None:
                        continue
                    if kind == "StreamEvent":
                        ev = getattr(msg, "event", {}) or {}
                        et = ev.get("type")
                        if et == "content_block_delta":
                            d = ev.get("delta", {}) or {}
                            if d.get("type") == "text_delta":
                                buf += d.get("text", "")
                                while True:
                                    m = _SENTENCE_END.search(buf)
                                    if not m:
                                        break
                                    s, buf = (buf[:m.end()].strip(),
                                              buf[m.end():])
                                    if s:
                                        said += 1
                                        yield s
                        elif et == "content_block_stop":
                            tail, buf = buf.strip(), ""
                            if tail:
                                said += 1
                                yield tail
                    elif kind == "AssistantMessage":
                        for b in getattr(msg, "content", []) or []:
                            bn = type(b).__name__
                            if bn == "ToolUseBlock":
                                log(f"[guest] the model tried a tool "
                                    f"({b.name}); it will be denied")
                            elif bn == "TextBlock":
                                whole.append(getattr(b, "text", "") or "")
                tail = buf.strip()
                if tail:
                    said += 1
                    yield tail
                if not said and "".join(whole).strip():
                    # partial messages missing: speak the whole message
                    rest = " ".join(whole).strip()
                    for s in _SENTENCE_END.split(rest):
                        if s.strip():
                            yield s.strip()
            except (asyncio.CancelledError, GeneratorExit):
                # cancelled, or the caller stopped reading. Only a turn
                # that was sent and whose ResultMessage is still unread can
                # still be streaming; anything else needs no drain (a
                # spurious one waits _DRAIN_S for a result that never comes)
                self._dirty = sent and not self._got_result
                raise
            except Exception as e:
                log(f"[guest] turn failed: {e!r}"[:200])
                self._dirty = sent and not self._got_result
                yield _SORRY
            finally:
                self._turn_open = False
