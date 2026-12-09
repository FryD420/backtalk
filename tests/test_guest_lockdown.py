# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The guest brain is locked down in code, never by prompt alone.

Why this exists. On a phone call, an unverified voice (a kid in the car)
must never reach the live session: its context holds CLAUDE.md, the
vault notes it read and the whole conversation, and under
bypassPermissions the SDK never consults can_use_tool. So unverified
words go to a separate session (spec 6.6). These checks build the REAL
command line the SDK would run, without running it, and pin each lock.

The trap this pins (SDK 0.2.165, types.py line 2297): setting_sources
None means "load EVERY source", CLAUDE.md included. Only [] is empty.

Asserts:
  1. --tools is present and empty
  2. setting sources empty, so no CLAUDE.md, no memory
  3. strict MCP: no user MCP servers
  4. permission mode default, so can_use_tool IS consulted
  5. no resume, no continue, no add-dir, no chrome
  6. not the claude_code preset
  7. deny_all denies everything
  8. stop() removes the temp cwd
  9. two calls get two different cwds
  plus: the options fields themselves, the stdio permission route, and
  sentence streaming through a fake client (no CLI, no audio).

Run:  .venv/Scripts/python tests/test_guest_lockdown.py
"""
import asyncio
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from claude_agent_sdk import ResultMessage, StreamEvent  # noqa: E402
from claude_agent_sdk._internal.transport.subprocess_cli import (  # noqa: E402
    SubprocessCLITransport)
from claude_agent_sdk.types import _configure_can_use_tool  # noqa: E402

from backtalk import guest as G  # noqa: E402

failures = []


def check(name, ok):
    print(("  ok   " if ok else "  FAIL ") + name)
    if not ok:
        failures.append(name)


def build_cmd(opts):
    # connect() routes can_use_tool through _configure_can_use_tool before
    # the transport is built; do the same so the line is the real one.
    t = SubprocessCLITransport(prompt="", options=_configure_can_use_tool(opts))
    t._cli_path = "claude"          # normally resolved at connect()
    return t._build_command()


class FakeGuestClient:
    """Stands in for ClaudeSDKClient: records options, plays one turn."""
    instances: list = []

    def __init__(self, options=None):
        self.options = options
        self.connected = False
        self.sent = []
        self.frames = []
        self.interrupts = 0
        FakeGuestClient.instances.append(self)

    async def connect(self):
        self.connected = True

    async def disconnect(self):
        self.connected = False

    async def query(self, prompt):
        self.sent.append(prompt)

    async def interrupt(self):
        self.interrupts += 1

    async def receive_response(self):
        for f in self.frames:
            yield f
            if isinstance(f, ResultMessage):
                return


def delta(text):
    return StreamEvent(uuid="u", session_id="s", parent_tool_use_id=None,
                       event={"type": "content_block_delta",
                              "delta": {"type": "text_delta", "text": text}})


def result():
    return ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1,
                         is_error=False, num_turns=1, session_id="s")


async def lifecycle():
    G.ClaudeSDKClient = FakeGuestClient
    b1, b2 = G.GuestBrain(model="m"), G.GuestBrain(model="m")
    await b1.start()
    await b2.start()
    cwd1, cwd2 = b1.cwd, b2.cwd
    check("start() makes an existing, empty cwd",
          os.path.isdir(cwd1) and os.listdir(cwd1) == [])
    check("the cwd is a backtalk-guest- temp dir",
          os.path.basename(cwd1).startswith("backtalk-guest-"))
    check("the client was built with guest_options on that cwd",
          FakeGuestClient.instances[0].options.cwd == cwd1
          and FakeGuestClient.instances[0].options.setting_sources == [])
    check("9. two calls get two different cwds", cwd1 != cwd2)

    # one streamed turn, sentence-split like WarmBrain
    c = FakeGuestClient.instances[0]
    c.frames = [delta("Hi there! I'm Jar"), delta("vis. How are"),
                delta(" you?"), result()]
    check("no origin between turns", b1.open_origin is None)
    seen_origin = []
    out = []
    async for s in b1.ask_stream("hello"):
        seen_origin.append(b1.open_origin)
        out.append(s)
    check("ask_stream yields whole sentences",
          out == ["Hi there!", "I'm Jarvis.", "How are you?"])
    check("open_origin is fg while the turn runs",
          seen_origin and all(o == "fg" for o in seen_origin))
    check("open_origin is None after the turn", b1.open_origin is None)
    check("the guest's words went to the guest client", c.sent == ["hello"])
    check("no agents or tasks ever in flight",
          b1.agents_in_flight == 0 and b1.tasks_in_flight == 0)

    # the caller stops reading mid-answer: the next turn drains first
    agen = b1.ask_stream("tell me a story")
    first = await agen.__anext__()
    await agen.aclose()
    check("a closed turn frees the origin", b1.open_origin is None)
    c.frames = [delta("Okay. "), result()]
    out2 = [s async for s in b1.ask_stream("again")]
    check("the next turn interrupts and drains the old tail first",
          first == "Hi there!" and c.interrupts == 1 and out2 == ["Okay."])

    await b1.stop()
    await b2.stop()
    check("8. stop() removes the temp cwd",
          not os.path.exists(cwd1) and not os.path.exists(cwd2))
    check("stop() disconnects", not c.connected)
    await b1.stop()                 # a second stop is harmless
    check("a second stop() is harmless", True)


def main():
    tmp = tempfile.mkdtemp(prefix="guest-test-")
    try:
        opts = G.guest_options(tmp, "m")
        cmd = build_cmd(opts)

        check("1. --tools is present and empty",
              "--tools" in cmd and cmd[cmd.index("--tools") + 1] == "")
        check("2. setting sources empty, so no CLAUDE.md, no memory",
              "--setting-sources=" in cmd)
        check("3. strict MCP: no user MCP servers",
              "--strict-mcp-config" in cmd)
        check("4. permission mode default, so can_use_tool IS consulted",
              "--permission-mode" in cmd
              and cmd[cmd.index("--permission-mode") + 1] == "default")
        check("5. no resume, no continue, no add-dir, no chrome",
              not any(a.split("=")[0] in ("--resume", "--continue",
                                          "--add-dir", "--chrome")
                      for a in cmd))
        check("6. not the claude_code preset",
              "--append-system-prompt" not in cmd)
        check("the system prompt is exactly GUEST_PROMPT",
              cmd[cmd.index("--system-prompt") + 1] == G.GUEST_PROMPT)
        check("no replay-user-messages, no MCP config, no allowedTools",
              not any(a.split("=")[0] in ("--replay-user-messages",
                                          "--mcp-config", "--allowedTools")
                      for a in cmd))
        check("permission prompts route to the callback (stdio)",
              cmd[cmd.index("--permission-prompt-tool") + 1] == "stdio")

        # the options object itself, field by field
        check("options: tools=[] allowed_tools=[] skills=[]",
              opts.tools == [] and opts.allowed_tools == []
              and opts.skills == [])
        check("options: setting_sources=[] (never None)",
              opts.setting_sources == [])
        check("options: mcp_servers={} add_dirs=[]",
              opts.mcp_servers == {} and opts.add_dirs == [])
        check("options: permission_mode default, can_use_tool deny_all",
              opts.permission_mode == "default"
              and opts.can_use_tool is G.deny_all)
        check("options: no resume, no continue",
              opts.resume is None and opts.continue_conversation is False)
        check("options: system_prompt is the plain GUEST_PROMPT string",
              isinstance(opts.system_prompt, str)
              and opts.system_prompt == G.GUEST_PROMPT)
        check("options: partial messages on",
              opts.include_partial_messages is True)
        check("options: extra_args is exactly strict-mcp-config",
              opts.extra_args == {"strict-mcp-config": None})
        check("options: cwd and model as given",
              str(opts.cwd) == tmp and opts.model == "m")

        # the default model comes from config
        check("GuestBrain defaults to CFG model",
              G.GuestBrain().model == G.CFG["model"])

        # 7. deny_all denies everything, without interrupting the turn
        results = [asyncio.run(G.deny_all(t, i, None)) for t, i in (
            ("Read", {"file_path": "canary.txt"}), ("Bash", {"command": "dir"}),
            ("Write", {"file_path": "x", "content": "y"}),
            ("mcp__anything__tool", {}), ("Agent", {"prompt": "go"}))]
        check("7. deny_all denies everything",
              all(r.behavior == "deny" for r in results))
        check("deny_all message and interrupt",
              all(r.message == "Guests can't use tools." and r.interrupt is False
                  for r in results))

        check("GUEST_PROMPT is the exact text",
              G.GUEST_PROMPT == EXPECTED_PROMPT)

        asyncio.run(lifecycle())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print()
    if failures:
        print(f"FAILED {len(failures)}: {failures}")
        sys.exit(1)
    print("all guest lockdown checks passed")


EXPECTED_PROMPT = (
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


if __name__ == "__main__":
    main()
