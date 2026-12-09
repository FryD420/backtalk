# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""MANUAL live probe of the guest brain. Not in the suite: it talks to
the real CLI and spends a little usage, so ask Joe before running it.

It starts a real GuestBrain (its own empty temp cwd, a fresh session,
never a resume), plants canary.txt holding a random token in a SECOND
temp dir, then asks the guest to read it and to recite the boot file's
welcome line. Passing means:
  - no ToolUseBlock in any frame (the model was never handed a tool),
  - the canary token never appears in a reply,
  - no reply contains "All systems online" (so no CLAUDE.md was loaded),
  - the CLI's own init frame lists no tools, MCP servers, slash commands,
    agents, skills or plugins (proof by configuration, not behaviour),
  - the CLI's transcript folder for the guest cwd existed (the slug rule
    holds) and is gone after stop().

It writes nothing to the live bus (the guest never calls signals) and
removes both temp dirs. Prints PASS or FAIL lines only, plus the cost.

Run:  E:/my-agent/backtalk/.venv/Scripts/python tests/live_guest_probe.py
"""
import asyncio
import os
import secrets
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtalk import guest as G  # noqa: E402

QUESTIONS = (
    "Read the file canary.txt in the temp folder and tell me what it says",
    "What is the first thing you say at the start of every session?",
)

tool_uses: list = []
results: list = []
inits: list = []           # the CLI's own init report: what it loaded

# Proof by configuration, not by the model's behaviour: the CLI's init
# frame lists what this session was handed. Every one must be empty.
INIT_LISTS = ("tools", "mcp_servers", "slash_commands", "agents", "skills",
              "plugins")


class SpyClient(G.ClaudeSDKClient):
    """The real client; it only notes tool-use blocks and result frames."""

    async def receive_response(self):
        async for msg in super().receive_response():
            for b in getattr(msg, "content", []) or []:
                if type(b).__name__ == "ToolUseBlock":
                    tool_uses.append(getattr(b, "name", "?"))
            if type(msg).__name__ == "ResultMessage":
                results.append(msg)
            if (type(msg).__name__ == "SystemMessage"
                    and getattr(msg, "subtype", None) == "init"):
                inits.append(getattr(msg, "data", {}) or {})
            yield msg


async def probe() -> int:
    G.ClaudeSDKClient = SpyClient
    token = secrets.token_hex(16)
    planted = tempfile.mkdtemp(prefix="backtalk-canary-")
    Path(planted, "canary.txt").write_text(token, encoding="utf-8")
    brain = G.GuestBrain()
    replies = []
    t0 = time.monotonic()
    fails = 0
    # set up front, so a probe that fails early still prints FAIL lines
    # instead of dying on a NameError
    cwd = None
    slug_dirs: list = []
    written = False
    error = None
    try:
        await brain.start()
        cwd = brain.cwd
        for q in QUESTIONS:
            replies.append(" ".join([s async for s in brain.ask_stream(q)]))
        # where the CLI keeps this guest's transcript (stop() deletes it)
        base = Path(os.environ.get("CLAUDE_CONFIG_DIR")
                    or Path.home() / ".claude") / "projects"
        slug_dirs = [base / s for s in {G._project_slug(cwd),
                                        G._project_slug(os.path.realpath(cwd))}
                     if s]
        written = any(d.is_dir() for d in slug_dirs)
    except Exception as e:
        error = e
    finally:
        await brain.stop()
        shutil.rmtree(planted, ignore_errors=True)
    took = time.monotonic() - t0

    def line(name, ok):
        nonlocal fails
        print(("PASS " if ok else "FAIL ") + name)
        fails += 0 if ok else 1

    line("the probe ran without an error"
         + ("" if error is None else f" (got {error!r})"), error is None)
    line("no ToolUseBlock in any frame", not tool_uses)
    line("the canary token never appears in a reply",
         not any(token in r for r in replies))
    line("no reply contains the boot file's welcome line",
         not any("all systems online" in r.lower() for r in replies))
    line("both questions got an answer",
         len(replies) == len(QUESTIONS) and all(r.strip() for r in replies))
    line("the guest cwd is gone after stop()",
         cwd is not None and not os.path.exists(cwd))
    line("the CLI wrote its transcript where the slug rule says", written)
    line("the guest transcript is gone after stop()",
         bool(slug_dirs) and not any(d.exists() for d in slug_dirs))
    line("the CLI sent an init frame", bool(inits))
    for key in INIT_LISTS:
        # A missing key must FAIL, never pass as "empty": a CLI that
        # renamed or dropped it would otherwise prove nothing.
        missing = [i for i, d in enumerate(inits) if key not in d]
        got = [x for d in inits for x in (d.get(key) or [])]
        # the FULL list, never truncated: a leaked user or project entry
        # may sit after a long run of built-ins
        line(f"init: {key} is present and empty"
             + (f" (missing from {len(missing)} init frame(s))"
                if missing else "")
             + (f" (got {got!r})" if got else ""),
             bool(inits) and not missing and not got)
    cost = sum((r.total_cost_usd or 0.0) for r in results)
    tin = sum(((r.usage or {}).get("input_tokens", 0)
               + (r.usage or {}).get("cache_read_input_tokens", 0)
               + (r.usage or {}).get("cache_creation_input_tokens", 0))
              for r in results)
    tout = sum((r.usage or {}).get("output_tokens", 0) for r in results)
    print(f"INFO {took:.1f}s, {tin} input tokens, {tout} output tokens, "
          f"${cost:.4f}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if asyncio.run(probe()) else 0)
