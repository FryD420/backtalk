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
import shutil
import tempfile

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
            shutil.rmtree(self.cwd, ignore_errors=True)
            self.cwd = None
        self._turn_open = False

    async def _read_turn(self):
        """The ONLY place the guest reads its pipe: one turn's frames, to
        and including its ResultMessage. Always called under self._lock,
        so two iterators are never open on the guest client at once.
        (tests/test_pipe_reader.py allows this one method by name.)"""
        async for msg in self._client.receive_response():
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
            if self._client is None:
                await self.start()
            if self._dirty:
                await self._drain()
            self._turn_open = True
            buf = ""
            said = 0
            whole = []                  # AssistantMessage text, a fallback
            try:
                await self._client.query(text)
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
                # cancelled, or the caller stopped reading: the CLI turn
                # may still be streaming; the next ask drains it first
                self._dirty = True
                raise
            except Exception as e:
                log(f"[guest] turn failed: {e!r}"[:200])
                self._dirty = True
                yield _SORRY
            finally:
                self._turn_open = False
