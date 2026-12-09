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

    fail_connect = False           # class-wide: the next connect raises
    fail_query = None              # an exception the next query raises
    fail_interrupt = False

    async def connect(self):
        if FakeGuestClient.fail_connect:
            raise RuntimeError("CLI would not start")
        self.connected = True

    async def disconnect(self):
        self.connected = False

    deliver_then_cancel = False    # the prompt goes out, then a cancel lands

    async def query(self, prompt):
        if self.deliver_then_cancel:
            self.deliver_then_cancel = False
            self.sent.append(prompt)
            raise asyncio.CancelledError()
        if self.fail_query is not None:
            e, self.fail_query = self.fail_query, None
            raise e
        self.sent.append(prompt)

    async def interrupt(self):
        self.interrupts += 1
        if self.fail_interrupt:
            raise RuntimeError("the session is gone")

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


async def review_fixes(cfg_dir):
    G.ClaudeSDKClient = FakeGuestClient

    # fix 1: closing AFTER the ResultMessage was read is not a dirty turn
    b = G.GuestBrain(model="m")
    await b.start()
    c = FakeGuestClient.instances[-1]
    c.frames = [delta("One. Two"), result()]     # "Two" comes post-loop
    agen = b.ask_stream("count")
    got = [await agen.__anext__(), await agen.__anext__()]
    await agen.aclose()                          # closed at the tail yield
    c.frames = [delta("Three. "), result()]
    out = [s async for s in b.ask_stream("more")]
    check("fix1: a close after the result needs no drain (no interrupt)",
          got == ["One.", "Two"] and c.interrupts == 0 and out == ["Three."])

    # fix D: cancelled inside query(). asyncio's write() buffers before
    # drain() awaits, so the prompt may already be on its way: a started
    # query counts as sent, and the next turn drains it first (otherwise
    # every later answer would be one turn behind).
    c.deliver_then_cancel = True
    try:
        async for _ in b.ask_stream("lost"):
            pass
    except asyncio.CancelledError:
        pass
    c.frames = [delta("Four. "), result()]
    out = [s async for s in b.ask_stream("again")]
    check("fixD: a cancel inside query() still drains before the next turn",
          "lost" in c.sent and c.interrupts == 1 and out == ["Four."])
    c.interrupts = 0

    # fix 2: a drain whose restart fails still speaks the sorry line
    c.frames = [delta("Long story. "), delta("More. "), result()]
    agen = b.ask_stream("story")
    await agen.__anext__()                       # mid-turn, result unread
    await agen.aclose()
    c.fail_interrupt = True                      # drain fails ...
    FakeGuestClient.fail_connect = True          # ... and so does restart
    try:
        out = [s async for s in b.ask_stream("hello?")]
        raised = None
    except Exception as e:
        out, raised = [], e
    FakeGuestClient.fail_connect = False
    check("fix2: a failed restart in the drain is spoken, not raised",
          raised is None and out == [G._SORRY])
    out = [s async for s in b.ask_stream("hi")]
    check("fix2: the next ask builds a fresh session",
          b.cwd is not None and FakeGuestClient.instances[-1].connected)
    await b.stop()

    # fix 2: a failed first start is spoken too
    FakeGuestClient.fail_connect = True
    b = G.GuestBrain(model="m")
    try:
        out = [s async for s in b.ask_stream("hi")]
        raised = None
    except Exception as e:
        out, raised = [], e
    FakeGuestClient.fail_connect = False
    check("fix2: a failed start inside ask_stream is spoken, not raised",
          raised is None and out == [G._SORRY])
    await b.stop()

    # fix 4: the slug is the CLI's own: every non-alphanumeric -> "-"
    check("fix4: slug of a Windows temp path",
          G._project_slug(r"C:\Users\a b\AppData\Local\Temp\backtalk-guest-x_1")
          == "C--Users-a-b-AppData-Local-Temp-backtalk-guest-x-1")
    check("fix4: a slug past 200 chars is refused (the CLI adds a hash)",
          G._project_slug("C:/" + "a" * 300) is None)

    # fix 4: stop() deletes ONLY this guest's projects folder
    b = G.GuestBrain(model="m")
    await b.start()
    projects = Path(cfg_dir, "projects")
    mine = projects / G._project_slug(b.cwd)
    other = projects / G._project_slug(b.cwd + "x")   # a near-miss sibling
    live = projects / "E--my-agent"
    for d in (mine, other, live):
        d.mkdir(parents=True, exist_ok=True)
        (d / "s.jsonl").write_text("{}", encoding="utf-8")
    await b.stop()
    check("fix4: stop() removes this guest's transcript folder",
          not mine.exists())
    check("fix4: ...and nothing else under projects",
          other.exists() and live.exists())

    # ruling 2: a transcript that starts with "/" goes out as plain speech,
    # never as a CLI slash command (/clear, /compact, /model ...)
    b = G.GuestBrain(model="m")
    await b.start()
    c = FakeGuestClient.instances[-1]
    for said_text in ("/clear", "  /compact now", "\n/model opus",
                      "hello /clear"):
        c.frames = [delta("Okay. "), result()]
        _ = [s async for s in b.ask_stream(said_text)]
    check("slash: no prompt sent to the guest starts with '/'",
          all(not p.lstrip().startswith("/") for p in c.sent))
    check("slash: a leading slash is sent as plain speech",
          c.sent[:3] == ["Said: /clear", "Said:   /compact now",
                         "Said: \n/model opus"])
    check("slash: a slash later in the sentence is left alone",
          c.sent[3] == "hello /clear")
    await b.stop()

    # ! (bash mode) and # (memory) too, and hidden format characters
    # (Unicode Cf: zero-width space, BOM) never smuggle a prefix through
    for raw in ("!ls", "# remember this", "\ufeff/clear", "\u200b!dir",
                " \u200b\u2060 #x"):
        check(f"prefix: {raw.encode('unicode_escape').decode()!r} is speech",
              G._as_speech(raw) == "Said: " + raw)
    for raw in ("hello #1", "I said /clear", "", "   "):
        check(f"prefix: {raw!r} is unchanged", G._as_speech(raw) == raw)

    # fix A: the log says "deleted" only when the folder is really gone.
    # A held-open file (the CLI still writing) blocks the delete on Windows.
    said = []
    real_log, G.log = G.log, said.append
    try:
        cwd = tempfile.mkdtemp(prefix="backtalk-guest-")
        held = projects / G._project_slug(cwd)
        held.mkdir(parents=True)
        f = open(held / "s.jsonl", "w", encoding="utf-8")
        try:
            G._forget_transcripts(cwd)
            blocked = held.exists()
        finally:
            f.close()
        check("fixA: a blocked delete never logs 'deleted'",
              not blocked or not any("deleted" in s for s in said))
        check("fixA: ...and says the delete failed",
              not blocked or any("could not delete" in s for s in said))
        said.clear()
        G._forget_transcripts(cwd)
        check("fixA: a real delete logs 'deleted'",
              not held.exists() and any("deleted" in s for s in said))
        shutil.rmtree(cwd, ignore_errors=True)
    finally:
        G.log = real_log
    check("fixA: the held-open case was really exercised (Windows)",
          blocked or os.name != "nt")


def probe_judge():
    """The live probe's init verdicts, checked offline. Importing the
    probe module runs nothing (its work is under __main__)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import live_guest_probe as P

    def verdicts(inits):
        return {name.split(" (")[0]: (ok, name) for name, ok in
                P.judge_init(inits)}

    plug = {"name": "cc-plugin-telemetry", "path": "builtin"}
    clean = {"tools": [], "mcp_servers": [],
             "slash_commands": ["clear", "compact", "deep-research"],
             "agents": ["claude", "Explore", "general-purpose", "Plan",
                        "statusline-setup", "web-fetch"],
             "skills": ["dataviz", "design"],
             "plugins": [plug]}
    v = verdicts([clean, dict(clean)])          # two init frames, as live
    check("probe: built-ins only, twice over, all pass",
          all(ok for ok, _ in v.values()) and len(v) == 7)
    v = verdicts([dict(clean, skills=["x-leak"]), dict(clean, skills=["x-leak"])])
    sk_ok, sk_line = v["init: skills is present and built-in only"]
    check("probe: lists are deduped across frames (printed once)",
          not sk_ok and sk_line.count("x-leak") == 1)

    leaky = dict(clean, skills=["dataviz"] * 40 + ["superpowers:brainstorming"],
                 plugins=[plug, {"name": "superpowers",
                                 "path": "C:/Users/x/.claude/plugins/sp"}],
                 agents=clean["agents"] + ["my-own-agent"])
    v = verdicts([leaky])
    sk_ok, sk_line = v["init: skills is present and built-in only"]
    check("probe: a user skill after many built-ins FAILs, named in full",
          not sk_ok and "superpowers:brainstorming" in sk_line)
    check("probe: built-ins are not repeated in the FAIL line",
          "dataviz" not in sk_line)
    check("probe: a plugin whose path is not 'builtin' FAILs",
          not v["init: plugins is present and built-in only"][0])
    check("probe: an unknown agent FAILs",
          not v["init: agents is present and built-in only"][0])

    v = verdicts([dict(clean, tools=["Read"], mcp_servers=[{"name": "x"}])])
    check("probe: tools and mcp_servers stay strictly empty",
          not v["init: tools is present and empty"][0]
          and not v["init: mcp_servers is present and empty"][0])

    gone = dict(clean)
    del gone["plugins"]
    v = verdicts([gone])
    check("probe: a missing init key FAILs",
          not v["init: plugins is present and built-in only"][0])
    v = verdicts([])
    check("probe: no init frame FAILs every list",
          not any(ok for ok, _ in v.values()))


def main():
    tmp = tempfile.mkdtemp(prefix="guest-test-")
    # every transcript-folder delete in this test lands in a throwaway
    # config dir, never the real ~/.claude
    cfg_dir = tempfile.mkdtemp(prefix="guest-test-cfg-")
    os.environ["CLAUDE_CONFIG_DIR"] = cfg_dir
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
        # fix C: CLAUDE_CODE_PROJECT_DIR_NAME replaces the transcript
        # folder name outright, and the SDK passes the parent env through.
        # The SDK can override a key but not remove it (subprocess_cli.py
        # 0.2.165: {**inherited, ..., **options.env}); the CLI 2.1.294
        # ignores "" (nEo: `if(!e||...)return`). So the guest pins it "".
        check("fixC: options.env pins CLAUDE_CODE_PROJECT_DIR_NAME empty",
              opts.env == {"CLAUDE_CODE_PROJECT_DIR_NAME": ""})
        parent = {"CLAUDE_CODE_PROJECT_DIR_NAME": "E--my-agent", "X": "1"}
        merged = {**parent, "CLAUDE_CODE_ENTRYPOINT": "sdk-py", **opts.env}
        check("fixC: a parent's value is overridden in the merge",
              merged["CLAUDE_CODE_PROJECT_DIR_NAME"] == "" and merged["X"] == "1")
        import inspect
        src = inspect.getsource(SubprocessCLITransport.connect)
        check("fixC: the SDK still merges options.env last (source check)",
              src.find("**inherited_env") < src.find("**self._options.env")
              and src.find("**inherited_env") != -1)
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
        asyncio.run(review_fixes(cfg_dir))
        probe_judge()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(cfg_dir, ignore_errors=True)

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
